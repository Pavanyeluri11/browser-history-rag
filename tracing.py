"""Langfuse tracing. Optional by construction — with no keys set, every helper in
this module is a no-op and the pipeline behaves exactly as it did before.

Why a wrapper rather than calling the SDK inline:

- `evaluate.py` and the three offline stages must run without a Langfuse account.
  An absent key is a normal state here, not a misconfiguration, so the degradation
  has to be silent rather than an exception at import time.
- One place decides trace names, observation types and what gets masked. Those are
  an interface, not an implementation detail: Langfuse evaluators, dashboards and
  saved views all target observations BY NAME, so a rename silently breaks them.
  Keeping the names in one file makes that contract visible.

⚠ Two import-order rules, both load-bearing:

1. `import config` first, as everywhere else in this project — it calls
   `truststore.inject_into_ssl()`, and Langfuse pulls in httpx/OpenTelemetry.
2. Langfuse must be imported AFTER `load_dotenv()` has run (config does it), or the
   client initialises with no credentials and drops every trace silently. This is
   the documented "Langfuse import before env vars loaded" mistake.
"""

from config import (  # noqa: E402
    TRACING_ENABLED,
    LANGFUSE_HOST,
    LANGFUSE_ENVIRONMENT,
    LANGFUSE_RELEASE,
)

import atexit
import logging
import re
from contextlib import contextmanager
from typing import Any, Iterator

logger = logging.getLogger(__name__)

# ─── Masking ────────────────────────────────────────────────────────────────

# The corpus IS the user's own browsing history, so full page text and URLs leave
# the machine when tracing is on. That is the point — you cannot debug a retrieval
# you cannot see — but credentials that happen to sit in a scraped page or a URL
# query string are a different matter, and they are the one thing that must never
# be shipped to a third party. Pattern-based, so it also catches keys the scraper
# picked up from a page the user was reading about APIs.
_SECRETS = re.compile(
    r"""(?xi)
    (sk-[A-Za-z0-9_-]{16,})            # OpenAI / Langfuse secret keys
  | (pk-lf-[A-Za-z0-9-]{8,})           # Langfuse public keys
  | (AKIA[0-9A-Z]{16})                 # AWS access key ids
  | (aws_secret_access_key\s*=\s*\S+)  # AWS secrets in config-file form
  | (Bearer\s+[A-Za-z0-9._-]{20,})     # bearer tokens
  | ((?:api[_-]?key|token|password)\s*[=:]\s*['\"]?[A-Za-z0-9._-]{12,})
""",
)


def mask(data: Any) -> Any:
    """Redact credential-shaped substrings anywhere in a trace payload.

    Applied by the Langfuse client to every input/output it sends, so it has to
    handle the nested dicts and lists that chunk payloads arrive as.
    """
    if isinstance(data, str):
        return _SECRETS.sub("[REDACTED]", data)
    if isinstance(data, dict):
        return {k: mask(v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [mask(v) for v in data]
    return data


# ─── Span filtering ─────────────────────────────────────────────────────────

# LangChain emits an observation per runnable, so `with_structured_output` adds an
# output-parser step that carries no information the generation above it does not
# already have. Best practice is to strip tree noise: every extra observation is
# something a reader has to skip past, and it counts toward billable units.
#
# An explicit deny-list, not a pattern: a genuinely new step in the pipeline should
# show up in the trace rather than be silently swallowed by a wildcard.
_NOISE_SPANS = {
    "_RepairingPydanticToolsParser",
    "PydanticToolsParser",
    "JsonOutputParser",
    "StrOutputParser",
}


def _keep_span(span: Any) -> bool:
    """Drop framework-internal observations. Leaf nodes only — dropping a parent
    would orphan its children and break the tree the audit depends on.
    """
    return getattr(span, "name", "") not in _NOISE_SPANS


# ─── Client ─────────────────────────────────────────────────────────────────

_client = None

if TRACING_ENABLED:
    try:
        from langfuse import Langfuse, get_client, propagate_attributes
        from langfuse.langchain import CallbackHandler

        # Constructed explicitly rather than by env alone so `environment` and
        # `release` are always set. Without `environment`, local experiments land in
        # the same dashboards as anything else and every aggregate is polluted.
        Langfuse(
            host=LANGFUSE_HOST,
            environment=LANGFUSE_ENVIRONMENT,
            release=LANGFUSE_RELEASE,
            mask=mask,
            should_export_span=_keep_span,
        )
        _client = get_client()
        # The OTel exporter batches, so a short-lived process (rag.py, evaluate.py)
        # exits before anything is sent. Registered once here rather than asking
        # every entry point to remember — a forgotten flush loses the whole run and
        # looks exactly like tracing being broken.
        atexit.register(_client.flush)
        logger.info(f"Langfuse tracing ON → {LANGFUSE_HOST} (env={LANGFUSE_ENVIRONMENT})")
    except Exception as e:
        # Never let observability break the thing being observed.
        logger.warning(f"Langfuse tracing disabled — client init failed: {e}")
        _client = None
else:
    logger.debug("Langfuse tracing OFF (no LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY)")


def enabled() -> bool:
    return _client is not None


# ─── No-op stand-ins ────────────────────────────────────────────────────────


class _NoSpan:
    """Accepts and discards everything, so call sites need no `if enabled()`."""

    def update(self, **_: Any) -> "_NoSpan":
        return self

    def update_trace(self, **_: Any) -> "_NoSpan":
        return self


_NO_SPAN = _NoSpan()


# ─── Public helpers ─────────────────────────────────────────────────────────


def callbacks() -> list[Any]:
    """LangChain `config={"callbacks": ...}` value. Empty list when tracing is off.

    A fresh handler per call, deliberately: it picks up whichever trace context is
    current, which is what nests the three LLM calls under the turn's root span.
    """
    return [CallbackHandler()] if _client else []


@contextmanager
def turn(
    question: str,
    *,
    name: str = "answer-question",
    session_id: str | None = None,
    user_id: str | None = None,
    tags: list[str] | None = None,
    metadata: dict | None = None,
) -> Iterator[Any]:
    """Root observation for ONE question — the unit Langfuse calls a trace.

    One trace per turn, one session per conversation, per Langfuse's guidance: you
    never know when a conversation ends, and per-turn traces stay small enough to
    read. `session_id` is what stitches them back together in the Sessions view.

    Input is set to the user's question alone, not the function arguments. Trace
    input/output is derived from the root observation and is what the tracing table
    and any evaluator reads, so it has to be the thing a reviewer wants at a glance.

    `name` is overridable so `evaluate.py` can root an eval case here too: a scored
    question is one unit of work with the same shape, and tagging it separately is
    what keeps eval runs out of the chat dashboards.
    """
    if not _client:
        yield _NO_SPAN
        return

    with _client.start_as_current_observation(as_type="span", name=name) as root:
        root.update(input={"question": question}, metadata=metadata or {})
        # propagate_attributes applies these to this observation AND every child,
        # which is the v4 observations-first model — attributes live on observations
        # rather than only on the trace, so filtering needs no join.
        with propagate_attributes(
            trace_name=name,
            session_id=session_id,
            user_id=user_id,
            tags=tags,
        ):
            yield root


@contextmanager
def step(
    name: str,
    *,
    as_type: str = "span",
    input: Any = None,
    metadata: dict | None = None,
) -> Iterator[Any]:
    """A nested step. `name` is verb-first and MUST stay stable — see module docstring.

    `as_type` matters: a `retriever` observation is not a generic span to Langfuse,
    it drives retrieval-specific views and the agent graph. Types used here:
    `span` (plain logic), `retriever` (vector search), `guardrail` (the refusal gate).
    Generations come from the LangChain handler, which types them automatically and
    attaches model name and token usage — never hand-roll those.
    """
    if not _client:
        yield _NO_SPAN
        return

    with _client.start_as_current_observation(as_type=as_type, name=name) as obs:
        if input is not None:
            obs.update(input=input)
        if metadata:
            obs.update(metadata=metadata)
        yield obs


def flush() -> None:
    """Send anything buffered. Required in scripts — the exporter is async, so a
    process that exits promptly (rag.py, evaluate.py) otherwise loses its traces.
    """
    if _client:
        _client.flush()
