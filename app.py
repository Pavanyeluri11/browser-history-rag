"""Gradio chat UI. Read-only — it queries the index, never writes to it.

    python app.py            http://localhost:7860
    python app.py --share    public tunnel

Sources are rendered under every answer. An answer you cannot trace back to a
page is indistinguishable from a hallucination, and this corpus is the user's own
browsing history — they can verify a citation instantly, which is the whole point.
"""

# ⚠ config first — truststore must patch ssl before rag.py pulls in an LLM SDK.
from config import VECTOR_DB_DIR, collection_name  # noqa: E402

import logging
from uuid import uuid4

import gradio as gr
from chromadb import PersistentClient

from rag import answer_question, group_by_page

logger = logging.getLogger(__name__)


def index_status() -> str:
    try:
        collection = PersistentClient(path=VECTOR_DB_DIR).get_or_create_collection(
            collection_name()
        )
        if not (count := collection.count()):
            return "⚠️ Nothing indexed. Run `python history.py && python scrape.py && python index.py`."
        # Domains come from a 100-row peek, so this is "~", not a count. Reading
        # every metadata row to render a status line isn't worth the latency.
        sample = collection.get(limit=min(count, 100), include=["metadatas"])
        domains = {m["domain"] for m in sample["metadatas"] if m.get("domain")}
        return f"📚 {count:,} chunks indexed · ~{len(domains)} domains · `{collection_name()}`"
    except Exception as e:
        return f"⚠️ Could not read the index: {e}"


def format_sources(chunks: list[dict]) -> str:
    """One entry per PAGE, not per chunk — a page contributing 4 chunks is still
    one thing the user read, and listing it four times reads like four sources.

    Numbering comes from `rag.group_by_page`, the same function that numbers the
    context the model cites from. Two independent dedupe loops would drift, and a
    citation that silently points at the wrong page is worse than a dead one.
    """
    if not chunks:
        return "*No sources.*"

    lines = ["### 📎 Sources\n"]
    for i, page in enumerate(group_by_page(chunks), 1):
        meta = page["metadata"]
        title = meta.get("title") or "Untitled"
        lines.append(
            f"**[{i}]** [{title[:70]}]({meta.get('url', '')})  \n"
            f"&nbsp;&nbsp;&nbsp;&nbsp;`{meta.get('domain', '')}` · "
            f"visited {meta.get('visit_count', 0)}x · {meta.get('last_visit_date', '')}\n"
        )
    return "\n".join(lines)


def chat(message: str, history: list[dict], session: dict) -> str:
    """Gradio type="messages" hands us [{"role", "content"}] — the exact shape
    rag.py takes, so there is no format conversion to get wrong.

    `session` is a per-browser-session dict from `gr.State`, used only to give
    Langfuse a stable conversation id. Reset whenever `history` is empty, so
    clearing the chat starts a new session rather than appending to the old one.
    """
    if not history:
        session["id"] = uuid4().hex

    # Strip the citation block back out before replaying history to the model:
    # it is presentation, and re-feeding it wastes context on markdown. The
    # separator is included in the marker so the dangling `---` goes too.
    prior = [
        {**m, "content": m["content"].split("\n\n---\n### 📎 Sources")[0].strip()}
        for m in history
    ]

    try:
        answer, chunks = answer_question(message, history=prior, session_id=session.get("id"))
        return f"{answer}\n\n---\n{format_sources(chunks)}"
    except Exception as e:
        logger.error(f"Answer failed: {e}", exc_info=True)
        return (
            f"❌ Something went wrong: {e}\n\n"
            f"Check your LLM_PROVIDER credentials and that `{collection_name()}` has chunks in it."
        )


def create_app() -> gr.Blocks:
    with gr.Blocks(theme=gr.themes.Soft(), title="Browser History RAG") as app:
        gr.Markdown(
            "# 🔍 Browser History RAG\n"
            "Ask about pages you have actually read. Answers are grounded in the "
            "text of those pages, with citations."
        )
        status = gr.Markdown(index_status())

        # Gradio deep-copies a State's initial value per session, so mutating this
        # dict inside `chat` is per-user and does not leak between browser tabs.
        session = gr.State({})

        gr.ChatInterface(
            fn=chat,
            type="messages",
            additional_inputs=[session],
            chatbot=gr.Chatbot(height=500, type="messages", show_label=False),
            examples=[
                "What did I read about RAG recently?",
                "What was that online course about?",
                "Anything from github.com last week?",
                "What topics have I been researching?",
            ],
        )
        gr.Button("🔄 Refresh index stats").click(index_status, outputs=status)

    return app


if __name__ == "__main__":
    import sys

    create_app().launch(share="--share" in sys.argv, inbrowser=True)
