# Browser History RAG

Ask questions about pages you have actually read. The answers come from the text of
those pages and cite the URL they came from.

```
browser history (SQLite) → filter → scrape → chunk → embed → ChromaDB + BM25 → hybrid retrieve → cross-encoder rerank → answer
```

Everything runs locally except the chat model. With the default Ollama provider,
nothing leaves your machine at all.

## Business objective

**The problem.** People who learn on the web read far more than they can keep
track of. Weeks later they remember the idea but not where they read it. The
tools they already have don't solve this:

- Browser history search only matches page titles and URLs, not what the page said.
- Bookmarks and read-later apps only help if you saved the page at the time, before
  you knew you would need it.
- A web search finds what is popular, not the page you actually read.

So useful knowledge gets lost, and time goes into finding it again or redoing the
research.

**The objective.** Turn the browsing history you already have into a private,
searchable knowledge base, so you can ask in plain language about something you
read and get an answer drawn from that page, with a link back to it.

**Who it is for.** Engineers, researchers, students and anyone else who does a lot
of their learning in a browser and wants to find it again.

**What success looks like:**

| Goal | How the project meets it |
|---|---|
| No extra effort | Works from existing browser history. Nothing to bookmark, tag or save. |
| Answers you can trust | Every answer cites the pages it came from, so you can check it in one click. |
| Honest when it doesn't know | A question about something you never read is refused instead of answered with a guess. |
| Private | Data stays on your machine. With a local model, nothing is sent anywhere. |
| Cheap to run | Embeddings are local and free. Any LLM provider works, including a free local one. |
| Measurable | A built-in evaluation suite measures retrieval and answer quality, so changes can be judged on numbers, not impressions. |

**Out of scope.** It doesn't index pages behind a login, it doesn't replace web
search for new information, and it isn't a multi-user or hosted service.

## Quick start

```bash
git clone <this repo> && cd Browser_History_Rag
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                # then set HISTORY_BROWSER etc.

# Default LLM provider is Ollama (local, free):
ollama pull llama3.1:8b

python history.py     # browser history → filter → data/history_export.jsonl
python scrape.py      # URLs → page text → data/scraped_pages.jsonl  (~1 req/sec)
python index.py       # dedupe → chunk → embed → vector_db/
python app.py         # chat UI at http://localhost:7860
```

One question without the UI:

```bash
python rag.py "what did I read about vector databases last week?"
```

Re-run the three offline steps whenever you want to pick up new history.
`history.py` and `scrape.py` can be resumed: `scrape.py` skips every URL it has already
tried, so an interrupted run picks up where it stopped. `index.py` rebuilds the
collection from scratch each time.

## Configuration

All settings are environment variables, read from `.env`. See
[.env.example](.env.example) for the full list and [config.py](config.py) for the
defaults.

### Browser

| Variable | Meaning |
|---|---|
| `HISTORY_BROWSER` | `chrome` (default), `edge`, `brave`, `arc`, `vivaldi`, `chromium`, `firefox` |
| `BROWSER_PROFILE` | Chromium: profile folder (`Default`, `Profile 1`). Firefox: part of the profile folder name. Leave it empty to use the default profile (Firefox: the one used most recently). |
| `HISTORY_DB_PATH` | Full path to a `History` or `places.sqlite` file. Overrides the two settings above. |
| `HISTORY_DAYS` | How far back to read (default 30) |
| `INTERNAL_DOMAIN_SUFFIXES` | Comma-separated domains to always exclude, e.g. `.yourcompany.com` |

Paths are found automatically on macOS, Windows and Linux. The browser can stay open,
because the database is copied before it is read.

### LLM provider

| `LLM_PROVIDER` | Needs | Extra package |
|---|---|---|
| `ollama` (default) | [Ollama](https://ollama.com) running locally | included |
| `openai` | `OPENAI_API_KEY` | `pip install langchain-openai` |
| `anthropic` | `ANTHROPIC_API_KEY` | `pip install langchain-anthropic` |
| `bedrock` | AWS credentials with Bedrock model access, `AWS_REGION` | `pip install langchain-aws` |

The pipeline uses three model roles:

- `LLM_MODEL_ID` writes the final answer.
- `REWRITE_MODEL_ID` rewrites the question into a search query. It defaults to the
  judge model, because a rewrite must follow "do not carry over the previous topic",
  and small models often don't.
- `JUDGE_MODEL_ID` grades answers and generates eval questions.

Leave them blank to use the provider defaults set in `config.py`.

Embeddings and reranking always run locally (`all-MiniLM-L6-v2` for embeddings,
`cross-encoder/ms-marco-MiniLM-L-6-v2` for reranking) and cost nothing.

### Retrieval

Search is **hybrid**: every query runs against both the vector index (semantic,
catches paraphrases) and a BM25 lexical index (catches exact terms — identifiers,
product names, acronyms — that an embedding can blur past). The two rankings are
merged by **Reciprocal Rank Fusion (RRF)**, which combines them by rank rather than
by raw score, since cosine distance and a BM25 score aren't on comparable scales.
RRF is used twice: once inside each `retrieve_chunks()` call to fuse vector + BM25,
and again to fuse the two queries (your words + the LLM's rewrite).

The merged candidates are then reranked by a local **cross-encoder** (`sentence-
transformers`, default `cross-encoder/ms-marco-MiniLM-L-6-v2`) — a small model that
reads the query and a chunk together to judge relevance, rather than only comparing
two separately-computed vectors. This runs for free, with no LLM call and no
dependency on `LLM_PROVIDER`.

| Variable | Meaning |
|---|---|
| `RETRIEVAL_K` | How many chunks each retrieval pass pulls (default 20) |
| `RERANK_TOP_K` | How many chunks the cross-encoder keeps for the answer (default 8) |
| `RRF_K` | Reciprocal Rank Fusion constant (default 60, the standard value — rarely needs changing) |
| `CROSS_ENCODER_MODEL` | Local reranking model (default `cross-encoder/ms-marco-MiniLM-L-6-v2`) |
| `MAX_MATCH_DISTANCE` | See below |

`MAX_MATCH_DISTANCE` (default 0.60) is the cosine distance above which the closest
chunk counts as "nothing found". A question about something you never read is then
refused before any LLM call. This gates on the **vector** distance only — a hybrid
pool can contain BM25-only chunks with no distance at all, and those don't count
toward "nothing found". The right value depends on your index. Ask a few questions
that should match and a few that shouldn't, check the distances in the log or in a
trace, and set the value in the gap between them.

`HISTORY_TURNS` counts **messages**, not exchanges, and must stay even.

## What the filter drops

A large share of raw history is search pages, logins, dashboards and app screens.
`history.py` drops them with four rules and writes every drop and its reason to
`data/excluded_urls.jsonl`:

1. **Blocked sites**: search engines, social media, webmail, SSO and login pages
   (`BLOCKED_URL_SUBSTRINGS` in `config.py`).
2. **Internal domains**: anything ending in a suffix from `INTERNAL_DOMAIN_SUFFIXES`.
3. **App URLs**: paths such as `/settings` and `/commit/`, ID-only path segments, and
   single-page-app routes after `#/`.
4. **Template titles**: a title shared by 5 or more distinct URLs.

URLs are canonicalised (tracking parameters, `www.` and trailing slashes removed) and
deduplicated before the rules run.

```bash
python history.py dry-run             # report what the filter would do, write nothing
python history.py sample-dropped 30   # labelling worksheet of random drops
python history.py filter-recall       # how many good pages the filter threw away
```

## Evaluate

```bash
python evaluate.py inventory      # data/page_inventory.md: a catalogue of your pages
python evaluate.py generate 100   # synthetic tests, max 2 chunks per page
python evaluate.py paraphrase     # rewrite them the way a person would ask
python evaluate.py hard 90        # vague-recall, multi-chunk and multi-page tests
python evaluate.py compare        # retrieval metrics for every set, no LLM calls
python evaluate.py run            # full scoring incl. LLM judge
python evaluate.py run --paraphrased | --hard | --golden
```

Four tiers of test data, from least to most trustworthy:

| file | wording | question shape | label |
|---|---|---|---|
| `tests.jsonl` | copied from the chunk | one chunk | generated from the chunk |
| `paraphrased_tests.jsonl` | rewritten independently | one chunk | weaker |
| `hard_tests.jsonl` | rewritten independently | vague / multi-source | machine-made |
| `golden_tests.jsonl` | yours | yours | checked by you |

Don't average scores across tiers. `compare` prints each tier on its own row, next to
a random baseline.

`golden_tests.jsonl` is the only set that measures the system rather than the
generator. Write it yourself from `page_inventory.md`, one JSON object per line:

```json
{"question": "that post about chunk overlap, what did it recommend?", "relevant_urls": ["https://example.com/chunking"], "reference_answer": "...", "category": "technical"}
```

Include a few questions your history cannot answer (leave `relevant_urls` empty).

To tune generated questions to your own phrasing, put 5–10 questions you would really
type into `data/voice_samples.txt`, one per line, and re-run `paraphrase` and `hard`.

## Tracing (optional)

Set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` (and `pip install langfuse`) to
send one trace per question to [Langfuse](https://langfuse.com). If either key is
missing, tracing stays off and nothing else changes.

```
answer-question            span
├── classify-intent        span        regex → temporal / domain / topical filters
├── rewrite-query          generation
├── retrieve-context       span
│   ├── retrieve-original  retriever   hybrid: vector distance + BM25 + RRF score
│   └── retrieve-rewritten retriever
├── guard-relevance        guardrail   best VECTOR distance vs threshold
├── rerank-chunks          span        local cross-encoder, no model call
└── generate-answer        generation
```

Credential-like strings are redacted before anything is sent (`tracing.py:mask`).
Page text is **not** redacted, so with tracing on, the content of pages you browsed
goes to Langfuse.

## Privacy

Your history, the scraped pages and the vector index are written only to `data/` and
`vector_db/`. Both are in `.gitignore`. Page text is sent to the LLM provider as
context when you ask a question. Use `ollama` to keep everything local.

## Modules

| File | Role |
|---|---|
| `config.py` | every setting. **Must be the first import** (see the comment at the top) |
| `llm.py` | chat model for the chosen provider |
| `history.py` | browser SQLite → filter → canonicalise → dedupe, plus JSONL helpers |
| `scrape.py` | fetch pages and extract article text, with categorised failures |
| `index.py` | dedupe → chunk → embed → ChromaDB, plus a BM25 lexical index |
| `rag.py` | classify → rewrite → hybrid retrieve ×2 (vector + BM25, RRF-fused) → relevance gate → cross-encoder rerank → answer |
| `tracing.py` | Langfuse tracing. Does nothing when the keys are absent |
| `app.py` | Gradio chat UI |
| `evaluate.py` | test data, retrieval and answer metrics, page inventory |

The offline steps (`history`, `scrape`, `index`) write to disk and never call the chat
model. The online steps (`rag`, `app`) call the model and never write to disk.
