"""Central configuration. Every value can be overridden from the environment or .env."""

import os
import sys
import logging
from pathlib import Path

from dotenv import load_dotenv

# ─── SSL / corporate proxy ──────────────────────────────────────────────────
# ⚠ ORDERING IS LOAD-BEARING. inject_into_ssl() patches ssl.SSLContext globally;
# botocore captures SSLContext at IMPORT time. Inject after botocore imports and
# every boto3 client creation recurses forever, surfacing as a pydantic
# "maximum recursion depth exceeded" that points nowhere near the cause.
# So `import config` must be the FIRST import in any module touching an LLM SDK.
# The check below turns that silent recursion into a one-line diagnosis.
_LATE_INJECTION_RISK = "botocore" in sys.modules

try:
    import truststore

    truststore.inject_into_ssl()
    if _LATE_INJECTION_RISK:
        # Warn, don't raise — a non-AWS caller is legitimately unaffected.
        logging.getLogger(__name__).warning(
            "botocore was imported BEFORE truststore.inject_into_ssl(). boto3 "
            "clients may fail with 'maximum recursion depth exceeded'. FIX: "
            "make `import config` the first import in the calling module."
        )
except ImportError:
    pass  # Not behind a corporate proxy.

load_dotenv(override=True)

logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO")),
    format="%(asctime)s │ %(levelname)-8s │ %(name)s │ %(message)s",
    datefmt="%H:%M:%S",
)

# ─── Paths ──────────────────────────────────────────────────────────────────

PROJECT_DIR = Path(__file__).parent
DATA_DIR = PROJECT_DIR / "data"
VECTOR_DB_DIR = str(PROJECT_DIR / "vector_db")
DATA_DIR.mkdir(parents=True, exist_ok=True)

HISTORY_FILE = DATA_DIR / "history_export.jsonl"     # stage 1 output
SCRAPED_FILE = DATA_DIR / "scraped_pages.jsonl"      # stage 2 output, APPEND-ONLY
SCRAPE_FAILURES_FILE = DATA_DIR / "scrape_failures.jsonl"

EXCLUDED_URLS_FILE = DATA_DIR / "excluded_urls.jsonl"  # every drop + its reason
DEDUPE_AUDIT_FILE = DATA_DIR / "dedupe_audit.jsonl"    # which page absorbed which
FILTER_AUDIT_FILE = DATA_DIR / "filter_audit.jsonl"    # hand-labelled drop sample

TESTS_FILE = DATA_DIR / "tests.jsonl"                # LLM-generated (circular)
PARAPHRASED_TESTS_FILE = DATA_DIR / "paraphrased_tests.jsonl"  # ^ rewritten human-voice
HARD_TESTS_FILE = DATA_DIR / "hard_tests.jsonl"       # oblique recall + multi-chunk
GOLDEN_TESTS_FILE = DATA_DIR / "golden_tests.jsonl"   # human-written
VOICE_SAMPLES_FILE = DATA_DIR / "voice_samples.txt"   # optional: your own phrasing
EVAL_RESULTS_FILE = DATA_DIR / "eval_results.jsonl"   # append: one row per run
PAGE_INVENTORY_FILE = DATA_DIR / "page_inventory.md"

# ─── Browser history ────────────────────────────────────────────────────────

# chrome | edge | brave | arc | vivaldi | chromium | firefox
BROWSER = os.getenv("HISTORY_BROWSER", "chrome").strip().lower()
# Chromium: the profile folder name ("Default", "Profile 1", ...).
# Firefox: a substring of the profile folder name; empty = the most recently used.
BROWSER_PROFILE = os.getenv("BROWSER_PROFILE", "")
# Explicit path to the History / places.sqlite file. Overrides BROWSER + PROFILE.
HISTORY_DB_PATH = os.getenv("HISTORY_DB_PATH", "")
HISTORY_DAYS = int(os.getenv("HISTORY_DAYS", "30"))

# ─── URL filter: 4 rules ────────────────────────────────────────────────────

# Rule 1 — substring match on a CLOSED set of known-bad sites. 56% of all drops.
BLOCKED_URL_SUBSTRINGS = (
    "google.com/search", "bing.com/search", "duckduckgo.com/?q", "yahoo.com/search",
    "login.", "signin.", "auth.", "accounts.google.com", "microsoftonline.com",
    "okta.com", "sso.",
    "linkedin.com", "twitter.com", "x.com", "facebook.com", "instagram.com",
    "reddit.com/r/",
    "youtube.com", "netflix.com", "spotify.com",
    "mail.google.com", "outlook.live.com", "outlook.office", "teams.microsoft.com",
    "slack.com",
    "localhost", "127.0.0.1", "0.0.0.0", "chrome://", "edge://", "about:",
    "service-now.com", "atlassian.net", "jira.", "myworkday.com", "workday.com",
    "forms.office.com"
)

# Rule 2 — an OPEN set needs property matching, not enumeration. Use it for your
# employer's or school's estate, e.g. INTERNAL_DOMAIN_SUFFIXES=.example-corp.com,.okta-emea.com
# Suffix, not substring: substring ".corp.com" would also match notcorp.com.example.org.
INTERNAL_DOMAIN_SUFFIXES = tuple(
    s.strip() for s in os.getenv("INTERNAL_DOMAIN_SUFFIXES", "").split(",") if s.strip()
)

# Rule 3 — application views, not prose. Three signals, one rule.
# /pull/ and /issues/ are deliberately absent: those threads contain real
# discussion. /commit/ and /blob/ are diffs, which embed badly.
APP_PATH_FRAGMENTS = (
    "/commit/", "/commits/", "/blob/", "/tree/", "/compare/", "/raw/", "/actions/",
    "/settings", "/admin", "/api/", "/dashboard", "/preferences", "/notifications",
    "/logout", "/download", "/sessions/", "/saml/", "/invitations", "/pulls", "/issues?",
)
# \d{5,} not \d{4,}: 4 digits would match the year in /2026/08/30/some-post.
ID_PATH_PATTERNS = (
    r"^\d{5,}$",
    r"^[0-9a-f]{16,}$",
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
)

# Rule 4 — a title shared by N+ DISTINCT urls comes from a page template.
TEMPLATE_TITLE_THRESHOLD = int(os.getenv("TEMPLATE_TITLE_THRESHOLD", "5"))

# ─── URL canonicalisation ───────────────────────────────────────────────────
# Denylist, not allowlist: failing to strip a tracking param costs one duplicate
# page; stripping a MEANINGFUL param silently merges two distinct pages and
# loses one. Only params we can NAME go here.

TRACKING_PARAM_PREFIXES = ("utm_", "_hs", "mc_", "ran", "gad_")

TRACKING_QUERY_PARAMS = frozenset({
    # Ad-click IDs — appended by the ad platform, never by the site
    "fbclid", "gclid", "gclsrc", "dclid", "msclkid", "twclid", "igshid",
    "gbraid", "wbraid", "rdt_cid", "ttclid", "li_fat_id",
    # Affiliate / coupon codes
    "couponcode", "affcode", "irclickid", "irgwc", "lsnpubid", "partnerid",
    # Referrer breadcrumbs — Medium's ?source=post_page, HN/PH's ?ref=
    "ref", "ref_", "ref_src", "referrer", "referralcode", "source", "src",
    # Share widgets
    "share", "sharesource", "si", "spm", "scid", "trk", "trkinfo",
    # Email campaigns
    "vero_id", "ck_subscriber_id", "elqtrackid",
})

# ─── Scraping ───────────────────────────────────────────────────────────────

SCRAPE_TIMEOUT = int(os.getenv("SCRAPE_TIMEOUT", "15"))
SCRAPE_DELAY = float(os.getenv("SCRAPE_DELAY", "1.0"))
MIN_CONTENT_LENGTH = 500  # ~90 words; below this a page is a stub or a redirect

# ─── Chunking & embeddings ──────────────────────────────────────────────────

# 800 chars ≈ 200 tokens. all-MiniLM-L6-v2 truncates at 256 — go higher and the
# tail of every chunk becomes invisible to search. Raise only with the model.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")


def collection_name() -> str:
    """e.g. browser_history_allMiniLML6v2_c800_o150

    The config that produced the vectors is IN THE NAME, so changing CHUNK_SIZE
    points at a different (empty) collection instead of silently doing nothing.
    Writer and readers both call this, so they cannot drift. Chroma names allow
    only alphanumerics/_/- hence the stripping.
    """
    model = EMBEDDING_MODEL.split("/")[-1].replace("-", "").replace(".", "")
    return f"browser_history_{model}_c{CHUNK_SIZE}_o{CHUNK_OVERLAP}"


# ─── Models ─────────────────────────────────────────────────────────────────
# LLM_PROVIDER picks the backend; llm.py is the only module that reads it.
#   ollama     local and free — `ollama pull <model>` first
#   openai     OPENAI_API_KEY
#   anthropic  ANTHROPIC_API_KEY
#   bedrock    AWS credentials (`aws configure`) with Bedrock model access
#
# Two roles. LLM_MODEL_ID writes answers and reranks. JUDGE_MODEL_ID grades answers
# and generates eval questions; ideally a stronger model, and a different family
# from the generator, since LLM judges favour their own family.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()

_DEFAULT_MODELS = {
    "ollama": ("llama3.1:8b", "llama3.1:8b"),
    "openai": ("gpt-4.1-mini", "gpt-4.1"),
    "anthropic": ("claude-opus-5-5", "claude-opus-5-5"),
    # Bedrock IDs carry an inference-profile prefix (us., eu., apac., global.) that
    # is per-model and per-region; check the Bedrock console for yours.
    "bedrock": ("us.amazon.nova-micro-v1:0", "global.anthropic.claude-haiku-4-5-20251001-v1:0"),
}
if LLM_PROVIDER not in _DEFAULT_MODELS:
    raise SystemExit(f"LLM_PROVIDER must be one of {', '.join(_DEFAULT_MODELS)}, got {LLM_PROVIDER!r}")

LLM_MODEL_ID = os.getenv("LLM_MODEL_ID") or _DEFAULT_MODELS[LLM_PROVIDER][0]
JUDGE_MODEL_ID = os.getenv("JUDGE_MODEL_ID") or _DEFAULT_MODELS[LLM_PROVIDER][1]
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# Query rewriting is on the hot path but needs a capability small models often
# lack: obeying a NEGATIVE constraint ("do not inherit the previous topic"). Small
# models tend to fuse the old topic into the new question, and the rewrite leg then
# retrieves the wrong page. Defaults to the judge model; set it to LLM_MODEL_ID to
# trade accuracy for cost, since dual retrieval masks most of the damage.
REWRITE_MODEL_ID = os.getenv("REWRITE_MODEL_ID") or JUDGE_MODEL_ID

# ─── Retrieval ──────────────────────────────────────────────────────────────

RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "20"))  # cast wide, rerank is the filter
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "8"))  # what the cross-encoder keeps

# Reciprocal Rank Fusion constant: score[chunk] += 1 / (RRF_K + rank). Used to merge
# the vector and BM25 rankings for one query, and again to merge the two queries
# (original + rewritten). 60 is the standard value from the original RRF paper and
# is not sensitive — it only controls how much a #1 ranking outweighs a #2.
RRF_K = int(os.getenv("RRF_K", "60"))

# Local, free, query-aware precision filter on top of hybrid retrieval. Unlike an
# embedding, a cross-encoder reads the query and the chunk TOGETHER, so it can
# judge relevance rather than only vector proximity — same job an LLM reranker did,
# without a model call, a cost, or a dependency on LLM_PROVIDER.
CROSS_ENCODER_MODEL = os.getenv("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# Cosine distance above which the BEST VECTOR match counts as "nothing found".
#
# Without this the "no results" branch in rag.py is dead code: kNN always returns k
# neighbours, however far away they are, so an out-of-corpus question still arrives
# at the LLM with 8 confident-looking excerpts. On a sample index, best-match
# distance was ~0.2-0.37 for in-corpus questions and ~0.68-0.8 for out-of-corpus
# ones. 0.60 sits in the empty band between them.
#
# Gates on the best VECTOR distance only — not on BM25 or RRF scores, which have no
# comparable bounded scale to set a cutoff on, and not per chunk: pruning every
# chunk over the threshold would drop the weaker sections that multi-chunk
# questions need. This decides "is anything here at all", a different question
# from ranking, and a hybrid pool can contain BM25-only chunks with no distance at
# all — those are excluded from the "best" computation, not treated as 0.
#
# Index-specific. Re-measure on your own index, and after changing EMBEDDING_MODEL.
MAX_MATCH_DISTANCE = float(os.getenv("MAX_MATCH_DISTANCE", "0.60"))

# Conversation window, in MESSAGES not exchanges — Gradio's type="messages" gives
# one entry per message, so 6 = 3 user + 3 assistant. Must stay EVEN: several
# providers (Bedrock Converse among them) require strict user/assistant
# alternation starting at `user`, and an even-sized tail of a complete-pairs list
# always starts with `user`. An odd value would put an assistant message first.
#
# ONE constant for both the rewrite and the answer, deliberately. When the
# rewrite window was smaller the model could discuss a page it could no longer
# retrieve for. LangChain's deprecated sliding window defaulted to 5 messages;
# LlamaIndex budgets by tokens (30k, 70% to history). 6 is the cheap end of that
# range and the corpus questions are rarely more than a few turns deep.
HISTORY_TURNS = int(os.getenv("HISTORY_TURNS", "6"))

# ─── Tracing (Langfuse) ─────────────────────────────────────────────────────
# Tracing is OPT-IN and absence is a normal state, not a misconfiguration: the
# three offline stages and evaluate.py have to run on a machine with no Langfuse
# account. So the only switch is whether both keys are present — there is no
# separate enable flag to get out of sync with the credentials.
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY", "")
TRACING_ENABLED = bool(LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY)

# The docs' .env example uses LANGFUSE_BASE_URL while the SDK reads LANGFUSE_HOST.
# Accept either and write both back, so a user who copied the documented variable
# name does not end up silently pointed at the default region.
LANGFUSE_HOST = (
    os.getenv("LANGFUSE_BASE_URL") or os.getenv("LANGFUSE_HOST") or "https://cloud.langfuse.com"
)
os.environ.setdefault("LANGFUSE_HOST", LANGFUSE_HOST)
os.environ.setdefault("LANGFUSE_BASE_URL", LANGFUSE_HOST)

# Without this, local experiments land in the same dashboards as everything else
# and every aggregate is polluted by throwaway runs.
LANGFUSE_ENVIRONMENT = os.getenv("LANGFUSE_TRACING_ENVIRONMENT", "development")

# Tags the traces with the pipeline config that produced them, so a metric shift
# can be attributed to an approach rather than guessed at. Mirrors the collection
# name, which already encodes chunking + embedding model.
LANGFUSE_RELEASE = os.getenv("LANGFUSE_RELEASE") or collection_name()
