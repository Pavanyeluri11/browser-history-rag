"""Stage 3 — pages → dedupe → chunk → embed → ChromaDB.

    python index.py

Flow: load scraped pages → dedupe (url + content) → split into chunks with a
context header → embed locally → store in Chroma. Full rebuild every run, not
incremental.
"""

# ⚠ config first — truststore ordering. Prophylactic here (nothing in this module
# touches botocore today) but the embedding model download needs the cert store.
from config import (  # noqa: E402
    SCRAPED_FILE,
    DEDUPE_AUDIT_FILE,
    VECTOR_DB_DIR,
    collection_name,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)

import hashlib
import logging
from datetime import datetime

from chromadb import PersistentClient
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from tqdm import tqdm

from history import Drop, load_jsonl, save_jsonl, dedupe_by_canonical, dedupe_by_key

logger = logging.getLogger(__name__)


# ─── Dedupe ─────────────────────────────────────────────────────────────────
# Second pass on top of history.py's: scraped_pages.jsonl is append-only across
# runs, and some duplicates only show up by content (same text, different URL).


def content_hash(page: dict) -> str:
    """SHA-256 of whitespace-normalised page text. Exact duplicates only."""
    return hashlib.sha256(" ".join(page.get("content", "").split()).encode()).hexdigest()


def _dedupe(pages: list[dict]) -> list[dict]:
    n_in = len(pages)
    words_before = sum(p.get("word_count", 0) for p in pages)

    pages, by_url = dedupe_by_canonical(pages)
    pages, by_content = dedupe_by_key(pages, content_hash, Drop.DUPLICATE_CONTENT)

    if dropped := by_url + by_content:
        words_after = sum(p.get("word_count", 0) for p in pages)
        logger.info(
            f"Dedupe: {n_in} → {len(pages)} pages ({len(by_url)} by url, "
            f"{len(by_content)} by content) — "
            f"{words_before - words_after:,} redundant words excluded"
        )
        save_jsonl(dropped, DEDUPE_AUDIT_FILE)
    return pages


# ─── Chunking ───────────────────────────────────────────────────────────────


def _context_header(page: dict) -> str:
    """Prefix so a chunk like "pricing starts at $99/month" says what it's about."""
    try:
        date = datetime.fromisoformat(page.get("last_visit_time", "")).strftime("%Y-%m-%d")
    except (ValueError, TypeError):
        date = "unknown date"
    return (
        f'From "{page.get("title", "Untitled")}" on {page.get("domain", "unknown")} '
        f'(visited {page.get("visit_count", 1)}x, last: {date}):'
    )


def _chunk_id(url: str, i: int) -> str:
    """Deterministic from url + position, so re-ingesting a page overwrites
    instead of duplicating. Config-dependent — see collection_name()."""
    return hashlib.md5(f"{url}::chunk_{i}".encode()).hexdigest()


def chunk_pages(pages: list[dict]) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        # Strongest semantic boundary first, character split only as last resort.
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for page in pages:
        header = _context_header(page)
        parts = splitter.split_text(page["content"])
        for i, text in enumerate(parts):
            chunks.append({
                "id": _chunk_id(page["url"], i),
                "text": f"{header}\n{text}",
                "metadata": {
                    "url": page["url"],
                    # The dedupe key, indexed on purpose: eval labels a question
                    # with the PAGE that answers it, and a label must not miss
                    # because it was written with a trailing slash.
                    "canonical_url": page.get("canonical_url", page["url"]),
                    "title": page["title"],
                    "domain": page["domain"],
                    "visit_count": page["visit_count"],
                    "last_visit_date": page["last_visit_time"][:10],
                    "word_count": page["word_count"],
                    "chunk_index": i,
                    "total_chunks": len(parts),
                },
            })

    logger.info(
        f"{len(chunks)} chunks from {len(pages)} pages "
        f"(avg {len(chunks)/max(len(pages),1):.1f}/page)"
    )
    return chunks


# ─── Embed & store ──────────────────────────────────────────────────────────


def store(chunks: list[dict], batch_size: int = 200) -> int:
    name = collection_name()
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    client = PersistentClient(path=VECTOR_DB_DIR)

    try:
        n_old = client.get_collection(name).count()
        client.delete_collection(name)
        logger.info(f"Dropped '{name}' ({n_old} chunks)")
    except Exception:
        logger.info(f"No existing '{name}' — creating fresh")

    collection = client.create_collection(name=name, metadata={"hnsw:space": "cosine"})

    for i in tqdm(range(0, len(chunks), batch_size), desc="Embedding"):
        batch = chunks[i : i + batch_size]
        collection.add(
            ids=[c["id"] for c in batch],
            embeddings=embeddings.embed_documents([c["text"] for c in batch]),
            documents=[c["text"] for c in batch],
            metadatas=[c["metadata"] for c in batch],
        )

    # add(), not upsert(): the collection was just dropped so nothing can collide,
    # and upsert would silently mask a duplicate-ID bug.
    count = collection.count()
    logger.info(f"Stored {count} chunks in '{name}'")
    return count


def build_index(pages: list[dict] | None = None) -> dict:
    """dedupe → chunk → embed → store. Returns stats."""
    if pages is None:
        pages = load_jsonl(SCRAPED_FILE)
        if not pages:
            logger.error("No scraped pages. Run scrape.py first.")
            return {"pages_in": 0, "pages": 0, "chunks": 0, "stored": 0}

    n_in = len(pages)
    # Dedupe BEFORE chunking: chunk IDs derive from the url, so two variants of
    # one page each produce their own ID set and neither overwrites the other.
    pages = _dedupe(pages)
    chunks = chunk_pages(pages)
    return {"pages_in": n_in, "pages": len(pages), "chunks": len(chunks), "stored": store(chunks)}


if __name__ == "__main__":
    s = build_index()
    print(f"\n✅ Index built: {collection_name()}")
    print(f"   Pages in:     {s['pages_in']}")
    print(f"   After dedupe: {s['pages']}")
    print(f"   Chunks:       {s['chunks']}")
    print(f"   Stored:       {s['stored']}")
    if s["pages_in"] != s["pages"]:
        print(f"   Duplicates → {DEDUPE_AUDIT_FILE.name}")
