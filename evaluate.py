"""Evaluation — test data, metrics, and the page inventory.

    python evaluate.py inventory        build data/page_inventory.md (for authoring)
    python evaluate.py generate 100     synthetic tests, stratified across pages
    python evaluate.py paraphrase       rewrite them in a human voice + leak report
    python evaluate.py hard 60          oblique-recall + multi-chunk tests
    python evaluate.py compare          retrieval on every set, side by side ($0)
    python evaluate.py rescore          recompute leak after a metric change ($0)
    python evaluate.py run              score data/tests.jsonl
    python evaluate.py run --paraphrased
    python evaluate.py run --hard
    python evaluate.py run --golden     score data/golden_tests.jsonl

Results append to data/eval_results.jsonl tagged with the collection name, so a
number can always be traced to the index and config that produced it.

FOUR TIERS OF TEST DATA, IN ASCENDING TRUSTWORTHINESS:

    tests.jsonl             generated FROM the chunk it is scored against, so it
                            inherits that chunk's vocabulary and the retriever
                            finds it almost by definition. Measures coverage.
    paraphrased_tests.jsonl the same questions rewritten by a model that never saw
                            the chunk. Breaks LEXICAL circularity only — every
                            question still has an answer in the corpus and its
                            label is still machine-made.
    hard_tests.jsonl        different question SHAPES, not different wording:
                            oblique recall ("that article i read about X") with
                            the nearest distractor pages built into generation,
                            plus questions that need several chunks or pages.
                            Breaks the one-chunk-shaped assumption. Still no
                            out-of-corpus cases, still machine-labelled.
    golden_tests.jsonl      written by a human from memory, including questions
                            the corpus CANNOT answer. The only set that measures
                            the system rather than the generator.

Never average across tiers, and never across question_type within a tier.
"""

# ⚠ config MUST precede any LLM SDK import — truststore ordering, see config.py.
from config import (  # noqa: E402
    VECTOR_DB_DIR,
    collection_name,
    SCRAPED_FILE,
    TESTS_FILE,
    PARAPHRASED_TESTS_FILE,
    HARD_TESTS_FILE,
    GOLDEN_TESTS_FILE,
    VOICE_SAMPLES_FILE,
    EVAL_RESULTS_FILE,
    DEDUPE_AUDIT_FILE,
    PAGE_INVENTORY_FILE,
    LLM_MODEL_ID,
    JUDGE_MODEL_ID,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EMBEDDING_MODEL,
)

import re
import json
import random
import logging
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone

import numpy as np
from chromadb import PersistentClient
from pydantic import BaseModel, Field, model_validator
from tenacity import retry, wait_exponential, stop_after_attempt

from history import load_jsonl, save_jsonl, append_jsonl, canonicalize_url
from rag import answer_question, retrieve_chunks
import tracing
from llm import chat_model, text

logger = logging.getLogger(__name__)

wait = wait_exponential(multiplier=1, min=10, max=240)

_chat = chat_model(LLM_MODEL_ID)
_judge = chat_model(JUDGE_MODEL_ID)


# ─── Test schema ────────────────────────────────────────────────────────────


class TestQuestion(BaseModel):
    """One test case. Pydantic, not a dict, so a typo'd key fails loudly."""

    question: str
    relevant_urls: list[str] = Field(default_factory=list, description="Pages that answer it")
    keywords: list[str] = Field(default_factory=list, description="Terms expected in context")
    reference_answer: str = ""
    category: str = "general"

    # The SHAPE of the question, not its subject. Never averaged across values:
    # a multi-page question is a harder retrieval problem than a single-chunk one,
    # so one mean over both is a mean over two different tests.
    #   single       one chunk answers it, phrased like that chunk
    #   vague        one page answers it, referred to obliquely and from memory
    #   multi_chunk  several sections of ONE page are needed
    #   multi_page   several PAGES are needed
    question_type: str = "single"

    # Ground truth at chunk granularity: the chunks a COMPLETE answer needs.
    # Distinct in role from `source_chunk_id` below, which is mere provenance —
    # conflating "where the question came from" with "what answering it requires"
    # is why single-target metrics could not score a multi-chunk question.
    source_chunk_ids: list[str] = Field(default_factory=list)

    # Paraphrase provenance. Kept in the record, not discarded, because a
    # surprising score on the paraphrased set is only diagnosable by diffing the
    # two phrasings — otherwise "retrieval got worse" and "I broke the question"
    # are indistinguishable.
    question_original: str = ""
    source_chunk_id: str = ""
    leak: float | None = None  # fraction of question phrases reused from the source

    @model_validator(mode="before")
    @classmethod
    def _normalise_labels(cls, data):
        """Accept every label spelling any tier has ever written.

        Synthetic tests carry `source_url` and a singular `source_chunk_id`;
        golden and hard tests carry `relevant_urls` and `source_chunk_ids`. One
        schema reading all of them keeps the files scoreable by the same code
        without silently averaging them into one number.
        """
        if not isinstance(data, dict):
            return data
        patch = {}
        if not data.get("relevant_urls") and (url := data.get("source_url")):
            patch["relevant_urls"] = [url]
        if not data.get("source_chunk_ids") and (cid := data.get("source_chunk_id")):
            patch["source_chunk_ids"] = [cid]
        return {**data, **patch} if patch else data


def _source_ids(row: dict) -> list[str]:
    """Source chunk ids from a RAW jsonl row, either spelling. Used by the passes
    that rewrite files in place and so never build a TestQuestion."""
    return row.get("source_chunk_ids") or ([row["source_chunk_id"]] if row.get("source_chunk_id") else [])


def load_tests(path: Path) -> list[TestQuestion]:
    tests = []
    for i, item in enumerate(load_jsonl(path)):
        try:
            tests.append(TestQuestion(**item))
        except Exception as e:
            logger.warning(f"Skipping invalid test #{i} in {path.name}: {e}")
    return tests


def _label_resolver():
    """Map a labelled URL to the canonical URL that is actually in the index.

    Two hops. Canonicalisation handles a label written with a trailing slash.
    The dedupe audit handles a label pointing at a page that was collapsed into
    another — 2 of the 20 synthetic tests name a page that lost a content-hash
    dedupe, and without this they would score 0 for a labelling artefact rather
    than a retrieval failure.
    """
    absorbed = {
        canonicalize_url(d["url"]): canonicalize_url(d["duplicate_of"])
        for d in load_jsonl(DEDUPE_AUDIT_FILE)
    }

    def resolve(url: str) -> str:
        c = canonicalize_url(url)
        return absorbed.get(c, c)

    return resolve


# ─── Lexical leak ───────────────────────────────────────────────────────────
# The thing that made Recall@10 = 1.0000 on the synthetic set. A question written
# from a chunk reuses that chunk's words, so embedding search finds it trivially.
# Measure it, so the paraphrase pass has a target instead of a vibe.

# Deliberately tiny and inline. A real stopword list (nltk/sklearn) is a
# dependency and a download for a set that only needs to cover function words;
# anything domain-specific must NOT be here, since domain words are the leak.
_STOPWORDS = frozenset("""
a an and are as at be been but by can did do does for from had has have how i
if in into is it its me my of on or our that the their them then there these
this to was were what when where which who why will with would you your about
""".split())


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]{3,}", text.lower()) if w not in _STOPWORDS}


def _bigrams(text: str) -> set[tuple[str, str]]:
    """Adjacent content-word pairs, stopwords removed first so "steps to set up"
    and "steps for setting up" both yield (steps, set)/(steps, setting).
    """
    words = [w for w in re.findall(r"[a-z0-9]{3,}", text.lower()) if w not in _STOPWORDS]
    return set(zip(words, words[1:]))


def leak_score(question: str, source_text: str) -> float:
    """Fraction of the question's PHRASES (content-word bigrams) reused from source.

    Bigrams, not words, and against the source CHUNK, not the page. Both choices
    were corrections after the first version reported almost no change from a
    paraphrase pass that visibly worked:

    1. Unigrams over a 10,000-word page saturate. Almost any common word appears
       somewhere in a long document, so the metric largely measured page length.
    2. Word overlap cannot separate avoidable leak from irreducible anchor. You
       cannot ask about Kubernetes autoscaling without naming it — that shared
       vocabulary is what makes the question ANSWERABLE, not what makes it
       circular. Reusing the phrase "horizontal pod autoscaler thresholds" is the
       leak; "kubernetes" and "scaling" appearing separately is not.

    So: distinctive phrase reuse is the thing that makes embedding retrieval
    trivial, and a bigram is the smallest unit that captures it.

    Still a proxy. It cannot see a synonym swap the embedding model treats as
    identical, which is why the retrieval delta remains the arbiter.
    """
    q = _bigrams(question)
    if not q:
        return 0.0
    return len(q & _bigrams(source_text)) / len(q)


def word_leak(question: str, source_text: str) -> float:
    """Unigram version. Kept as a secondary signal only — see leak_score."""
    q = _content_words(question)
    if not q:
        return 0.0
    return len(q & _content_words(source_text)) / len(q)


def _chunk_texts(ids: list[str]) -> dict[str, str]:
    """Fetch source chunk text by id. The chunk, not the page, is the unit the
    question was written from, so it is the only fair comparison for leak.

    Deduplicates: Chroma raises DuplicateIDError on a repeated id, and hard tests
    legitimately share chunks across rows (one page can appear in two multi_page
    pairs). Deduping here rather than at each call site because a lookup keyed by
    id cannot care how many times it was asked for.
    """
    if not (ids := list(dict.fromkeys(i for i in ids if i))):
        return {}
    collection = PersistentClient(path=VECTOR_DB_DIR).get_or_create_collection(collection_name())
    got = collection.get(ids=ids, include=["documents"])
    return dict(zip(got["ids"], got["documents"]))


# ─── Retrieval metrics ──────────────────────────────────────────────────────


class RetrievalScore(BaseModel):
    recall_at_k: float  # fraction of labelled PAGES retrieved
    mrr: float          # 1 / rank of the first labelled page's first chunk
    keyword_coverage: float
    labelled: bool      # False → the test has no ground-truth page
    best_rank: int | None = None  # rank of the labelled page's first chunk

    # Fraction of the REQUIRED CHUNKS that were retrieved. The metric that makes
    # multi-chunk questions scoreable: page recall says 1.0 the moment any one of
    # a page's chunks is returned, which is exactly the failure a synthesis
    # question is designed to expose.
    chunk_coverage: float = 0.0
    n_required_chunks: int = 0

    def hit_at(self, k: int) -> bool:
        """Recall@k for any k ≤ the k actually retrieved, from one query.

        Kept as a derived value rather than re-querying per k: the ranking is the
        same, so three retrievals would return three copies of one answer.
        """
        return self.best_rank is not None and self.best_rank <= k


def score_retrieval(test: TestQuestion, resolve, k: int = 10) -> RetrievalScore:
    """Page-level and chunk-level retrieval metrics against the labels.

    Chunks are ranked; the primary ground truth is a PAGE. So collapse the ranked
    chunk list to the rank at which each page first appears, then score against
    that. `recall_at_k` averages over the labelled page SET, so a multi_page
    question scoring 0.5 means one of its two pages was missed.

    `chunk_coverage` is a deliberate LOWER BOUND, not an exact measure. Chunks
    overlap by CHUNK_OVERLAP characters, so a required fact may well be present in
    a neighbouring chunk that was retrieved instead of the labelled one, and this
    counts that as a miss. Preferred anyway: a pessimistic metric that cannot be
    gamed beats an optimistic one that needs an LLM to decide "close enough".

    NO nDCG: with mostly one relevant document per question it is a monotone
    function of the same rank MRR already reports. Revisit if tests ever carry
    GRADED relevance rather than a flat set.

    Keyword coverage is kept as a secondary signal only. It is not a retrieval
    metric — a chunk can contain every keyword and answer nothing.
    """
    chunks = retrieve_chunks(test.question, k=k)
    targets = {resolve(u) for u in test.relevant_urls if u}

    rank_of_page: dict[str, int] = {}
    for rank, chunk in enumerate(chunks, 1):
        page = chunk["metadata"].get("canonical_url") or chunk["metadata"].get("url", "")
        rank_of_page.setdefault(page, rank)

    best = None
    if targets:
        hits = [rank_of_page[p] for p in targets if p in rank_of_page]
        recall = len(hits) / len(targets)
        best = min(hits) if hits else None
        mrr = 1.0 / best if best else 0.0
    else:
        recall = mrr = 0.0

    required = {c for c in test.source_chunk_ids if c}
    retrieved_ids = {c["id"] for c in chunks if c.get("id")}
    chunk_cov = len(required & retrieved_ids) / len(required) if required else 0.0

    blob = " ".join(c["text"].lower() for c in chunks)
    coverage = (
        sum(1 for kw in test.keywords if kw.lower() in blob) / len(test.keywords)
        if test.keywords
        else 0.0
    )

    return RetrievalScore(
        recall_at_k=round(recall, 4),
        mrr=round(mrr, 4),
        keyword_coverage=round(coverage, 4),
        labelled=bool(targets),
        best_rank=best,
        chunk_coverage=round(chunk_cov, 4),
        n_required_chunks=len(required),
    )


def random_baseline(tests: list[TestQuestion], resolve, k: int = 10) -> float:
    """Expected Recall@k if we returned k chunks drawn uniformly at random.

    Without this, "Recall@10 = 0.94" is uninterpretable — it could mean the
    retriever is excellent or that the corpus is too small for k=10 to be a test.
    Computed analytically rather than sampled: 1 - P(no chunk of the target page
    is drawn) = 1 - C(N-c, k)/C(N, k), which for k << N is ≈ 1 - (1 - c/N)^k.

    A page with many chunks is easy to hit by luck, which is exactly why the
    per-page chunk skew matters to the eval and not just to retrieval.
    """
    collection = PersistentClient(path=VECTOR_DB_DIR).get_or_create_collection(collection_name())
    metas = collection.get(include=["metadatas"])["metadatas"]
    n_chunks = len(metas)
    per_page = Counter(m["canonical_url"] for m in metas)

    probs = []
    for t in tests:
        c = sum(per_page.get(resolve(u), 0) for u in t.relevant_urls if u)
        if c:
            probs.append(1 - (1 - c / n_chunks) ** k)
    return sum(probs) / len(probs) if probs else 0.0


# ─── Answer metrics (LLM-as-judge) ──────────────────────────────────────────


class AnswerScore(BaseModel):
    accuracy: float = Field(description="1-5 vs the reference answer")
    completeness: float = Field(description="1-5 does it answer the whole question")
    relevance: float = Field(description="1-5 on-topic, no filler")
    # RAGAS/DeepEval "faithfulness": supported_claims / total_claims, 0-1
    # CONTINUOUS — not a 1-5 Likert. From a separate judge call that never sees the
    # reference answer. -1.0 = not scored, excluded from the mean (0.0 is a real
    # score here, so it cannot double as the sentinel).
    groundedness: float = Field(default=-1.0, description="0-1 supported claims / total")
    n_claims: int = 0
    unsupported: list[str] = Field(
        default_factory=list, description="claims absent from the context"
    )
    feedback: str = ""
    parsed: bool = True  # False → judge output unusable; EXCLUDED from averages


# Every point on the scale is defined. Leaving 2 and 4 unstated makes the judge
# invent their meaning, which is where inter-run variance on Likert judges comes
# from. G-Eval's answer to the same problem is probability-weighted summing over
# score tokens (score = Σ p(sᵢ)·sᵢ); most chat APIs expose no logprobs, so the
# only lever left is a fully-specified rubric.
_RUBRIC = """You are evaluating a retrieval-augmented answer.

Question: {question}
Reference answer: {reference}
Generated answer: {generated}

Score 1-5 on each dimension:

ACCURACY
  1 contradicts the reference, or invents facts
  2 one claim overlaps the reference, the rest is wrong
  3 broadly right, at least one material error
  4 correct, with a minor imprecision or omission of detail
  5 every factual claim agrees with the reference
COMPLETENESS
  1 does not address the question
  2 addresses one part of a multi-part question
  3 answers about half of what was asked
  4 answers the question, thin on one requested aspect
  5 fully answers every part of the question
RELEVANCE
  1 off-topic
  2 mostly digression with some relevant content
  3 on-topic but padded with unrequested material
  4 on-topic, slightly verbose
  5 concise and entirely on-topic

Respond with ONLY a JSON object:
{{"accuracy": <1-5>, "completeness": <1-5>, "relevance": <1-5>, "feedback": "<one sentence>"}}"""


# Deliberately has no `reference` slot. Accuracy asks "is this true", groundedness
# asks "did this come from the retrieved text" — an answer can be accurate because
# the model knew the fact from pretraining (ungrounded, and a lie about its own
# sourcing) or faithful to the wrong page (grounded, inaccurate). Showing this
# prompt the reference answer collapses the second question into the first, so the
# reference is withheld rather than forbidden: a judge cannot ignore what it reads.
#
# The judge counts, it does not score. Asking for total and unsupported claim
# counts and computing the ratio in Python is the RAGAS/DeepEval formula and takes
# the arithmetic away from the model, which is the part it is worst at.
_GROUNDEDNESS_RUBRIC = """You are checking whether an answer is supported by the \
source text it was generated from. You are NOT checking whether it is correct.

SOURCE TEXT:
{context}

ANSWER:
{generated}

Steps:
1. Decompose the ANSWER into individual factual claims. A claim is one verifiable
   statement. Ignore hedges, questions and citation markers like [1].
2. For each claim, decide whether the SOURCE TEXT states or directly implies it.
   Use ONLY the SOURCE TEXT — not your own knowledge, not plausibility.
3. Report the total number of claims, and quote verbatim every claim that the
   SOURCE TEXT does not support.

If the ANSWER makes no factual claims (e.g. it says it could not find the
information), report n_claims 0 and an empty list.

Respond with ONLY a JSON object:
{{"n_claims": <integer>, "unsupported": ["<claim>", ...]}}"""


def _strip_fence(text: str) -> str:
    return re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip(), flags=re.S)


@retry(wait=wait, stop=stop_after_attempt(3))
def score_groundedness(
    generated: str, chunks: list[dict] | None
) -> tuple[float, int, list[str]]:
    """RAGAS/DeepEval faithfulness: supported claims / total claims, 0-1.

    Returns (score, n_claims, unsupported_claims). Score -1.0 means NOT SCORED —
    either the judge response was unusable, or the answer made no factual claims
    (0/0 is undefined, not perfect). Both are excluded from the mean; 0.0 is a
    real, terrible score and cannot double as the sentinel.

    Continuous by construction rather than a 1-5 Likert, because the quantity has
    a natural denominator. G-Eval reaches continuity on Likert scales with
    probability-weighted summing over score tokens; most chat APIs expose no
    logprobs, so counting is the available route — and it is the one the RAG eval
    libraries use.
    """
    # Numbered to match the [1]/[2] markers generate_answer cites with, so an
    # unsupported claim can be traced to the chunk it should have come from.
    context = (
        "\n\n".join(
            f"[{i}] {c['metadata'].get('title', 'Untitled')}\n{c['text']}"
            for i, c in enumerate(chunks, 1)
        )
        if chunks
        else "(nothing was retrieved — the source text was empty)"
    )

    raw = _judge.invoke(
        _GROUNDEDNESS_RUBRIC.format(context=context, generated=generated),
        config={"callbacks": tracing.callbacks(), "run_name": "judge-groundedness"},
    )
    raw = text(raw)
    try:
        parsed = json.loads(_strip_fence(raw))
        n_claims = int(parsed["n_claims"])
        unsupported = list(parsed.get("unsupported", []))
    except (json.JSONDecodeError, TypeError, ValueError, KeyError):
        logger.warning(f"Groundedness output unparseable: {raw[:120]}")
        return -1.0, 0, []

    if n_claims <= 0:
        return -1.0, 0, unsupported
    # Clamped: a judge that lists more unsupported claims than it counted in total
    # has contradicted itself, and a negative rate is worse than a floored one.
    supported = max(0, n_claims - len(unsupported))
    return round(supported / n_claims, 4), n_claims, unsupported


@retry(wait=wait, stop=stop_after_attempt(3))
def score_answer(test: TestQuestion, generated: str) -> AnswerScore:
    """Judged by JUDGE_MODEL_ID — a different model family from the generator.

    If one model writes the question, writes the answer, AND grades it, the
    scores partly measure how much that model likes itself — LLM judges favour
    their own family. Use a different model (ideally family) for JUDGE_MODEL_ID.

    Groundedness is NOT scored here — see score_groundedness for why it needs its
    own call.

    An unparseable judge response returns parsed=False and is EXCLUDED from the
    averages. It used to default to 3.0/3.0/3.0, which is worse than no score:
    a broken judge silently rendered as "mediocre" and moved the mean toward it.
    """
    raw = _judge.invoke(
        _RUBRIC.format(
            question=test.question,
            reference=test.reference_answer or "(none provided)",
            generated=generated,
        ),
        config={"callbacks": tracing.callbacks(), "run_name": "judge-answer-quality"},
    )
    raw = text(raw)

    try:
        return AnswerScore(**json.loads(_strip_fence(raw)))
    except (json.JSONDecodeError, TypeError, ValueError):
        nums = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", _strip_fence(raw))]
        scores = [n for n in nums if 1 <= n <= 5]
        if len(scores) >= 3:
            # groundedness is left at its 0.0 default — it comes from a separate
            # call, so there is nothing to recover from this response.
            return AnswerScore(
                accuracy=scores[0], completeness=scores[1], relevance=scores[2],
                feedback="(parsed from unstructured response)",
            )
        logger.warning(f"Judge output unparseable: {raw[:120]}")
        return AnswerScore(
            accuracy=0, completeness=0, relevance=0, groundedness=0,
            feedback="(unparseable)", parsed=False,
        )


# ─── Run ────────────────────────────────────────────────────────────────────


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def run_evaluation(path: Path = TESTS_FILE) -> dict:
    tests = load_tests(path)
    if not tests:
        raise SystemExit(f"No tests in {path.name}. Run `evaluate.py generate` first.")

    resolve = _label_resolver()
    logger.info(f"Evaluating {len(tests)} tests from {path.name}")

    rows, unparseable = [], 0
    for i, test in enumerate(tests, 1):
        logger.info(f"  {i}/{len(tests)}: {test.question[:60]}")
        ret = score_retrieval(test, resolve)
        # Rooted here, not inside answer_question, so the answer AND both judge
        # calls land in ONE trace. Judged separately they become orphan traces and
        # you cannot see which answer a score belongs to. Tagged `eval` because
        # environment alone does not separate a scored question from a real one.
        with tracing.turn(
            test.question,
            name="score-test",
            tags=["eval", f"set:{path.stem}", f"shape:{test.question_type or 'none'}"],
            metadata={"reference_answer": test.reference_answer, "category": test.category},
        ) as case:
            # The chunks are kept, not discarded: they are the evidence groundedness
            # is scored against. This is the ONLY place the eval sees what the
            # generator actually read.
            answer, chunks = answer_question(test.question)
            ans = score_answer(test, answer)
            # Second judge call, deliberately: it must not see the reference answer.
            ans.groundedness, ans.n_claims, ans.unsupported = score_groundedness(
                answer, chunks
            )
            case.update(
                output={
                    "answer": answer,
                    "accuracy": ans.accuracy,
                    "completeness": ans.completeness,
                    "relevance": ans.relevance,
                    "groundedness": ans.groundedness,
                },
                metadata={
                    "recall_at_k": ret.recall_at_k,
                    "mrr": ret.mrr,
                    "chunk_coverage": ret.chunk_coverage,
                    "unsupported_claims": ans.unsupported,
                },
            )
        unparseable += not ans.parsed
        rows.append({
            "question": test.question,
            "category": test.category,
            "question_type": test.question_type,
            "retrieval": ret.model_dump(),
            "answer": ans.model_dump(),
            "generated": answer[:300],
        })

    labelled = [r for r in rows if r["retrieval"]["labelled"]]
    judged = [r for r in rows if r["answer"]["parsed"]]
    chunk_labelled = [r for r in rows if r["retrieval"]["n_required_chunks"]]
    # Its own denominator, like chunk_labelled. -1.0 = not scored (unusable judge
    # response, or an answer with no factual claims to check).
    grounded = [r for r in rows if r["answer"]["groundedness"] >= 0]

    summary = {
        "run_at": datetime.now(tz=timezone.utc).isoformat(),
        "test_file": path.name,
        "collection": collection_name(),
        "config": {
            "embedding_model": EMBEDDING_MODEL,
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "generator": LLM_MODEL_ID,
            "judge": JUDGE_MODEL_ID,
        },
        "n_tests": len(rows),
        "n_labelled": len(labelled),
        "n_judge_failures": unparseable,
        "recall_at_10": _mean([r["retrieval"]["recall_at_k"] for r in labelled]),
        "mrr": _mean([r["retrieval"]["mrr"] for r in labelled]),
        "chunk_coverage": _mean([r["retrieval"]["chunk_coverage"] for r in chunk_labelled]),
        "n_chunk_labelled": len(chunk_labelled),
        "keyword_coverage": _mean([r["retrieval"]["keyword_coverage"] for r in rows]),
        "accuracy": _mean([r["answer"]["accuracy"] for r in judged]),
        "completeness": _mean([r["answer"]["completeness"] for r in judged]),
        "relevance": _mean([r["answer"]["relevance"] for r in judged]),
        "groundedness": _mean([r["answer"]["groundedness"] for r in grounded]),
        "n_grounded": len(grounded),
        # Count, not rate: "3 answers made claims the context does not support" is
        # actionable in a way that a mean over a list length is not.
        "n_with_unsupported": sum(1 for r in grounded if r["answer"]["unsupported"]),
        # Per-shape breakdown, so a mixed file is never reported as one number.
        "by_type": {
            qtype: {
                "n": len(g),
                "recall": _mean([r["retrieval"]["recall_at_k"] for r in g]),
                "mrr": _mean([r["retrieval"]["mrr"] for r in g]),
                "completeness": _mean(
                    [r["answer"]["completeness"] for r in g if r["answer"]["parsed"]]
                ),
                "groundedness": _mean(
                    [r["answer"]["groundedness"] for r in g if r["answer"]["groundedness"] >= 0]
                ),
            }
            for qtype in sorted({r["question_type"] for r in rows})
            if (g := [r for r in rows if r["question_type"] == qtype])
        },
    }

    # Append, never overwrite: the point of persisting is comparing across runs.
    append_jsonl({**summary, "per_test": rows}, EVAL_RESULTS_FILE)
    return summary


def print_results(s: dict) -> None:
    print(f"\n{'='*62}\n  EVAL — {s['test_file']} · {s['n_tests']} tests\n{'='*62}")
    print(f"  index: {s['collection']}")
    print(f"\n  Retrieval (page-level, n={s['n_labelled']} labelled)")
    print(f"    Recall@10         {s['recall_at_10']:.4f}")
    print(f"    MRR               {s['mrr']:.4f}")
    if s.get("n_chunk_labelled"):
        print(f"    Chunk coverage    {s['chunk_coverage']:.4f}   "
              f"(n={s['n_chunk_labelled']}, lower bound — chunks overlap)")
    print(f"    Keyword coverage  {s['keyword_coverage']:.4f}   (secondary signal)")
    print(f"\n  Answer quality 1-5 (judge: {s['config']['judge'].split('.')[-1][:28]})")
    print(f"    Accuracy          {s['accuracy']:.2f}   (vs reference answer)")
    print(f"    Completeness      {s['completeness']:.2f}")
    print(f"    Relevance         {s['relevance']:.2f}")
    if s.get("n_grounded"):
        print(f"\n  Faithfulness 0-1 (vs RETRIEVED CHUNKS — the hallucination check)")
        print(f"    Groundedness      {s['groundedness']:.4f}   "
              f"(n={s['n_grounded']}, supported claims / total claims)")
        if s.get("n_with_unsupported"):
            print(f"      ⚠ {s['n_with_unsupported']}/{s['n_grounded']} answers contain "
                  f"claims absent from their context — grep \"unsupported\" in "
                  f"{EVAL_RESULTS_FILE.name}")

    if len(s.get("by_type", {})) > 1:
        print(f"\n  By question shape (never average these together)")
        print(f"    {'shape':<14}{'n':>4}{'recall':>9}{'MRR':>8}{'complete':>10}{'faith':>8}")
        for qtype, m in s["by_type"].items():
            print(f"    {qtype:<14}{m['n']:>4}{m['recall']:>9.3f}"
                  f"{m['mrr']:>8.3f}{m['completeness']:>10.2f}"
                  f"{m.get('groundedness', 0.0):>8.3f}")

    if s["n_labelled"] < s["n_tests"]:
        print(f"\n  ⚠ {s['n_tests'] - s['n_labelled']} tests have no page label — "
              f"excluded from retrieval metrics")
    if s["n_judge_failures"]:
        print(f"  ⚠ {s['n_judge_failures']} judge responses unparseable — "
              f"excluded from answer metrics")
    if s["test_file"] == TESTS_FILE.name:
        print(f"\n  ⚠ Synthetic tests are CIRCULAR — each question was generated from"
              f"\n    the chunk it is scored against. Treat these as coverage, not"
              f"\n    quality. Run `evaluate.py paraphrase` for a harder set.")
    elif s["test_file"] == PARAPHRASED_TESTS_FILE.name:
        print(f"\n  ⚠ Paraphrased tests break VOCABULARY overlap only. Every question"
              f"\n    still has an answer in the corpus and its label is machine-made."
              f"\n    Harder than synthetic, still not a golden set.")
    elif s["test_file"] == HARD_TESTS_FILE.name:
        print(f"\n  ⚠ Hard tests were written BY the judge model, so the answer scores"
              f"\n    above carry self-preference bias. The retrieval numbers use no"
              f"\n    LLM and are clean. Still zero out-of-corpus cases.")
    print(f"\n  → {EVAL_RESULTS_FILE.name}\n")


# ─── Synthetic test generation ──────────────────────────────────────────────


def _sample_chunks(collection, n: int, max_per_page: int = 2, seed: int = 42) -> dict:
    """Sample n chunks, stratified by page.

    NOT uniform over chunks. Indexes are usually skewed — one long course page
    can be a quarter of all chunks — so uniform sampling would draw much of the
    test set from that single document, and the eval would mostly measure how
    well we retrieve one page.
    Capping per page makes the test set measure BREADTH of the corpus.

    Fetching ids-only first is required: Chroma's get(limit=N) returns the first N
    rows in internal order, not a random N, so a limit would draw every question
    from the earliest-ingested pages.
    """
    everything = collection.get(include=["metadatas"])
    by_page: dict[str, list[str]] = {}
    for cid, meta in zip(everything["ids"], everything["metadatas"]):
        by_page.setdefault(meta["canonical_url"], []).append(cid)

    rng = random.Random(seed)  # seeded: regenerating must not reshuffle the corpus
    pool: list[str] = []
    for cids in by_page.values():
        pool.extend(rng.sample(cids, min(max_per_page, len(cids))))
    rng.shuffle(pool)

    if len(pool) < n:
        logger.warning(
            f"Only {len(pool)} chunks available at {max_per_page}/page across "
            f"{len(by_page)} pages; asked for {n}. Raise max_per_page for more."
        )
    return collection.get(ids=pool[:n], include=["documents", "metadatas"])


@retry(wait=wait, stop=stop_after_attempt(3))
def _generate_one(text: str, meta: dict) -> dict | None:
    prompt = f"""You are creating evaluation data for a search system. Given a chunk
of text from a web page, create ONE test question that this chunk could answer.

Web page: "{meta.get('title', 'Unknown')}" from {meta.get('domain', 'unknown')}

Chunk:
{text[:1500]}

Output ONLY a JSON object:
- "question": a natural question someone might ask (1-2 sentences)
- "keywords": 3-6 specific terms from the chunk
- "reference_answer": a concise 2-3 sentence answer based on the chunk
- "source_url": "{meta.get('canonical_url') or meta.get('url', '')}"
- "category": one of technical, tutorial, news, career, general"""

    try:
        return TestQuestion(**json.loads(_strip_fence(text(_chat.invoke(prompt))))).model_dump()
    except (json.JSONDecodeError, TypeError, ValueError) as e:
        logger.warning(f"Unparseable generated test: {e}")
        return None


def generate_tests(n: int = 100, max_per_page: int = 2) -> list[dict]:
    """Sample chunks stratified by page and write one question per chunk.

    Oversamples 1.5x to absorb parse failures without a second round-trip.
    """
    collection = PersistentClient(path=VECTOR_DB_DIR).get_or_create_collection(collection_name())
    if not collection.count():
        raise SystemExit("Index is empty. Run index.py first.")

    data = _sample_chunks(collection, int(n * 1.5), max_per_page)

    tests = []
    for cid, text, meta in zip(data["ids"], data["documents"], data["metadatas"]):
        if len(tests) >= n:
            break
        if not (test := _generate_one(text, meta)):
            continue
        test["source_chunk_id"] = cid
        # Baseline leak against the chunk it was written from, measured now so the
        # paraphrase pass has a before/after on the same yardstick.
        test["leak"] = round(leak_score(test["question"], text), 4)
        tests.append(test)
        if len(tests) % 10 == 0 or len(tests) == 1:
            logger.info(f"  {len(tests)}/{n} generated")

    save_jsonl(tests, TESTS_FILE)
    logger.info(
        f"Mean phrase leak: {sum(t['leak'] for t in tests)/max(len(tests),1):.3f} "
        f"across {len({t['relevant_urls'][0] for t in tests if t['relevant_urls']})} pages"
    )
    return tests


# ─── Paraphrase into a human voice ──────────────────────────────────────────
# Breaks LEXICAL circularity, not informational circularity. Every question still
# has an answer in the corpus and still knows which details exist, because
# something with the chunk open wrote the first draft. This is a third tier
# between synthetic and golden — never call the output a golden set.


_PARAPHRASE_RULES = """Rewrite each question the way a real person would ask it \
days or weeks after reading the page, from memory, typing quickly into a search box.

DO:
- Drop the formal framing. "What are the key components of X?" → "how does X actually work"
- Use everyday words where a person would. Keep only jargon someone would genuinely remember.
- Allow vagueness and hedging: "that thing about...", "i think it was...", "something like"
- Keep it SHORT. People type 5-12 words, not full sentences.
- Vary the register across the batch — some terse, some rambling, some lowercase.

DO NOT:
- Change WHAT is being asked. The same page must still answer it.
- Make it so vague it could refer to any article. It must still point at one specific thing.
- Add any fact that is not in the original question.
- Reuse the original's distinctive noun phrases verbatim — that is the whole point.
"""


@retry(wait=wait, stop=stop_after_attempt(3))
def _paraphrase_batch(questions: dict[int, str], voice: str) -> dict[int, str]:
    """Rewrite a batch in one call, keyed by index.

    Batched for a QUALITY reason, not just cost: asked one at a time the model
    produces the same register every time, and 100 identically-styled questions
    are their own artefact. Seeing nine siblings pushes it to vary.

    The model is given ONLY the questions — never the chunk or the page title.
    Deliberately information-starved: anything it can see, it can re-inject, and
    re-injecting source vocabulary is exactly what this pass exists to remove.
    """
    listing = "\n".join(f"{i}. {q}" for i, q in questions.items())
    prompt = f"""{_PARAPHRASE_RULES}{voice}
Questions:
{listing}

Output ONLY a JSON object mapping each number to its rewritten question:
{{"{list(questions)[0]}": "...", ...}}
Every number from the input must appear exactly once."""

    raw = json.loads(_strip_fence(text(_judge.invoke(prompt))))
    return {int(k): v.strip() for k, v in raw.items() if isinstance(v, str) and v.strip()}


def _voice_prompt() -> str:
    """Optional few-shot calibration from the user's own phrasing.

    Without samples the model writes a generic "casual searcher". That is a guess
    at a voice, and a guess is what makes a test set feel synthetic even after
    paraphrasing — so make the real thing loadable rather than pretending.
    """
    if not VOICE_SAMPLES_FILE.exists():
        return "\n"
    samples = [
        ln.strip()
        for ln in VOICE_SAMPLES_FILE.read_text().splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")  # `#` = editable notes
    ]
    if not samples:
        return "\n"
    logger.info(f"Calibrating voice on {len(samples)} samples from {VOICE_SAMPLES_FILE.name}")
    joined = "\n".join(f"- {s}" for s in samples)
    return (
        f"\nMatch the voice of these REAL questions written by the user. Copy their "
        f"register, length, capitalisation and punctuation habits — not their topics:\n"
        f"{joined}\n"
    )


def paraphrase_tests(batch_size: int = 8) -> list[dict]:
    """tests.jsonl → paraphrased_tests.jsonl, with a before/after leak report."""
    tests = load_tests(TESTS_FILE)
    if not tests:
        raise SystemExit(f"No tests in {TESTS_FILE.name}. Run `evaluate.py generate` first.")

    voice = _voice_prompt()
    rewritten: dict[int, str] = {}
    for start in range(0, len(tests), batch_size):
        batch = {i: t.question for i, t in enumerate(tests[start : start + batch_size], start)}
        try:
            got = _paraphrase_batch(batch, voice)
        except Exception as e:
            logger.error(f"Batch at {start} failed ({e}); keeping originals")
            got = {}
        if missing := set(batch) - set(got):
            # Keep the original rather than dropping the test: a smaller set is a
            # worse loss than a few unparaphrased questions, and `leak` shows which.
            logger.warning(f"{len(missing)} questions not returned; keeping originals")
        rewritten.update(got)
        logger.info(f"  {min(start + batch_size, len(tests))}/{len(tests)} paraphrased")

    chunks = _chunk_texts([t.source_chunk_id for t in tests])

    out = []
    for i, test in enumerate(tests):
        original = test.question
        new = rewritten.get(i, original)
        source = chunks.get(test.source_chunk_id, "")
        out.append({
            **test.model_dump(),
            "question": new,
            "question_original": original,
            # Keywords are NOT regenerated: they describe what the source chunk
            # says, which the paraphrase did not change. Rewriting them would
            # quietly turn keyword coverage into a different metric.
            "leak": round(leak_score(new, source), 4) if source else None,
            "leak_original": round(leak_score(original, source), 4) if source else None,
            "word_leak": round(word_leak(new, source), 4) if source else None,
        })

    save_jsonl(out, PARAPHRASED_TESTS_FILE)

    scored = [t for t in out if t["leak"] is not None]
    if scored:
        before = sum(t["leak_original"] for t in scored) / len(scored)
        after = sum(t["leak"] for t in scored) / len(scored)
        unchanged = sum(1 for t in out if t["question"] == t["question_original"])
        zeroed = sum(1 for t in scored if t["leak"] == 0.0)
        print(f"\n{'='*58}\n  PARAPHRASE — phrase leak vs the source chunk\n{'='*58}")
        print(f"  before  {before:.3f}   (fraction of question bigrams reused from the chunk)")
        print(f"  after   {after:.3f}   ({after - before:+.3f})")
        print(f"  questions sharing NO phrase with their chunk: {zeroed}/{len(scored)}")
        print(f"  unchanged questions: {unchanged}/{len(out)}")
        print(f"\n  → {PARAPHRASED_TESTS_FILE.name}")
        print(f"  Next: python evaluate.py compare   (retrieval only, no LLM calls)\n")
    return out


def rescore_leak() -> None:
    """Recompute leak on both test files in place, without any LLM calls.

    Exists because the leak definition changed once already and will again. A
    metric revision must not require regenerating the data it measures —
    otherwise the cost of fixing a bad metric is paid in new questions, and you
    end up defending the metric to avoid the bill.
    """
    for path in (TESTS_FILE, PARAPHRASED_TESTS_FILE, HARD_TESTS_FILE):
        rows = load_jsonl(path)
        if not rows:
            continue
        chunks = _chunk_texts([cid for r in rows for cid in _source_ids(r)])
        for r in rows:
            # Multi-source rows are scored against ALL their chunks joined: the
            # question was written from the whole set, so any one of them is the
            # wrong denominator.
            src = " ".join(chunks.get(cid, "") for cid in _source_ids(r)).strip()
            if not src:
                continue
            r["leak"] = round(leak_score(r["question"], src), 4)
            r["word_leak"] = round(word_leak(r["question"], src), 4)
            if r.get("question_original"):
                r["leak_original"] = round(leak_score(r["question_original"], src), 4)
        save_jsonl(rows, path)
        scored = [r for r in rows if r.get("leak") is not None]
        print(
            f"  {path.name:<26} n={len(scored):<4} "
            f"phrase leak {sum(r['leak'] for r in scored)/max(len(scored),1):.3f}  "
            f"word leak {sum(r.get('word_leak') or 0 for r in scored)/max(len(scored),1):.3f}"
        )


# ─── Hard tests: oblique recall and multi-chunk synthesis ───────────────────
# The two question shapes the synthetic and paraphrased sets structurally CANNOT
# produce, because both are built one-chunk-at-a-time from text the generator can
# see. Rewording a chunk-shaped question leaves it chunk-shaped.
#
#   vague        "the chunking strategies article i read — what were they?"
#                Refers to a page the way MEMORY does: by rough subject, no exact
#                entity phrasing. This is how the system is actually used.
#   multi_chunk  needs three separated sections of ONE page. Page recall reads
#                1.0 as soon as any one chunk comes back, so this is the only
#                shape that can expose a confident half-answer.
#   multi_page   needs TWO pages, usually a comparison.
#
# Three decisions carry most of the value:
#
# 1. DISTRACTORS ARE AN INPUT, NOT A HOPE. A vague question is a valid test only
#    if ONE page answers it, and in a 90-page corpus mostly about one subject that
#    is not automatic — "the article about chunking" may have five right answers.
#    So the generator is SHOWN the most similar other pages and required to
#    exclude them. Building the discrimination in beats generating blind and
#    filtering after.
# 2. NO RETRIEVAL FILTER. Questions are never screened by "did our retriever find
#    the labelled page". That would keep only the questions the current retriever
#    already answers, and the eval would start measuring itself.
# 3. THE LABEL IS WHAT AN ANSWER REQUIRES — every needed chunk in
#    `source_chunk_ids`, so `chunk_coverage` can catch what page recall cannot.
#
# Generated by JUDGE_MODEL_ID, not the cheap chat model: every prompt here turns
# on obeying a NEGATIVE constraint ("describe, do not name"), which small models
# often do not. The cost is that generator == judge, so the ANSWER-quality scores on this
# file carry self-preference bias. The retrieval metrics — the reason the file
# exists — use no LLM at all and are unaffected. `generated_by` is recorded in
# every row so the contamination is never invisible.

MULTI_CHUNK_N = 3          # sections per multi_chunk question
MULTI_MIN_CHUNKS = 5       # 2n-1: the shortest page that can supply n non-adjacent chunks
MAX_IDENTIFYING_DF = 2     # a title word in ≤2 pages names the PAGE, not the subject
# A pair must be similar enough to share a subject and DIFFERENT enough that both
# are really needed. Too low and the generator invents a connection; too high and
# the pages are near-duplicates dedupe missed, so either one answers the question
# alone — the same defect as chunk adjacency, at the other end of the scale.
PAIR_SIM_FLOOR = 0.45
PAIR_SIM_CEILING = 0.90

_JSON_TAIL = """Output ONLY a JSON object:
{"question": "...", "keywords": ["3-6 terms you expect to appear in the CORRECT page"], \
"reference_answer": "2-3 sentences that actually answer it", \
"category": "one of technical, tutorial, news, career, general"}"""


def _corpus() -> dict[str, dict]:
    """The whole index in memory, grouped by page, with embeddings.

    2,000 × 384 float32 is ~3 MB, so loading once and doing the similarity work
    with numpy is cheaper and simpler than one Chroma query per page. Embeddings
    are READ from the index rather than recomputed: the stored vector is the one
    retrieval will actually compare against, so any drift would make the distractor
    sets describe a different index than the one under test.
    """
    collection = PersistentClient(path=VECTOR_DB_DIR).get_or_create_collection(collection_name())
    if not collection.count():
        raise SystemExit("Index is empty. Run index.py first.")

    got = collection.get(include=["documents", "metadatas", "embeddings"])
    pages: dict[str, dict] = {}
    for cid, doc, meta, emb in zip(
        got["ids"], got["documents"], got["metadatas"], got["embeddings"]
    ):
        page = pages.setdefault(
            meta["canonical_url"],
            {
                "canonical_url": meta["canonical_url"],
                "title": meta.get("title") or "(untitled)",
                "domain": meta.get("domain", ""),
                "chunks": [],
            },
        )
        page["chunks"].append(
            {
                "id": cid,
                "text": doc,
                "index": meta.get("chunk_index", 0),
                "emb": np.asarray(emb, dtype=np.float32),
            }
        )

    for page in pages.values():
        page["chunks"].sort(key=lambda c: c["index"])
        # Centroid, not one chunk: the confusable unit is the page as a whole.
        # Normalised so a dot product IS the cosine.
        mean = np.mean([c["emb"] for c in page["chunks"]], axis=0)
        page["centroid"] = mean / (float(np.linalg.norm(mean)) or 1.0)

    _attach_identifying_terms(pages)
    return pages


def _attach_identifying_terms(pages: dict[str, dict]) -> None:
    """Mark each page's title words that IDENTIFY the page rather than its subject.

    "Describe it, do not name it" needs a definition of "name", and the two
    obvious ones both fail:
      - overlap with the title: "system design" is a title word and also the only
        way to refer to the subject at all. Flags a correct question as a cheat.
      - capitalisation: most titles are Title Case throughout, so every word looks
        like a proper noun.

    Document frequency separates them, which is just inverse document frequency
    used for its original purpose. A word appearing in ≤2 of 90 pages (an
    author's surname, a product name, a company) exists in the corpus because THIS
    page does — reusing it is naming. A word appearing in many pages ("design",
    "agent", "jobs") is a topical anchor, and the question is unanswerable
    without it. Measured on the corpus, so it needs no hand-maintained list.

    Used twice, deliberately: as the ban list handed to the generator, and as the
    compliance check on its output. The metric then measures exactly the rule
    that was given, rather than a proxy for it.
    """
    df: Counter[str] = Counter()
    for page in pages.values():
        df.update(_content_words(" ".join(c["text"] for c in page["chunks"])))
    for page in pages.values():
        page["identifying"] = sorted(
            w for w in _content_words(page["title"]) if df[w] <= MAX_IDENTIFYING_DF
        )


def name_leak(question: str, identifying: list[str]) -> float | None:
    """Fraction of a page's identifying terms the question reused. 0 = described it.

    None when a page has no identifying terms at all — there was no rule to break,
    so a 0 would be indistinguishable from compliance.
    """
    if not identifying:
        return None
    q = _content_words(question)
    return len([w for w in identifying if w in q]) / len(identifying)


def _nearest_pages(pages: dict[str, dict], url: str, k: int) -> list[tuple[float, str]]:
    """The k most similar OTHER pages, most similar first."""
    me = pages[url]["centroid"]
    sims = sorted(
        ((float(me @ p["centroid"]), u) for u, p in pages.items() if u != url), reverse=True
    )
    return sims[:k]


def _spread(chunks: list[dict], n: int) -> list[dict] | None:
    """n chunks spread across a page, no two adjacent — or None if impossible.

    Adjacency is disqualifying, not merely untidy: chunks overlap by
    CHUNK_OVERLAP characters, so a question built from chunks 4 and 5 may be fully
    answerable from either. It would LOOK like a synthesis question and test
    nothing. Requiring a gap is what makes the synthesis real.
    """
    if len(chunks) < 2 * n - 1:
        return None
    step = len(chunks) / n
    positions = [min(int(step * (i + 0.5)), len(chunks) - 1) for i in range(n)]
    if len(set(positions)) < n or any(b - a < 2 for a, b in zip(positions, positions[1:])):
        return None
    return [chunks[p] for p in positions]


@retry(wait=wait, stop=stop_after_attempt(3))
def _generate_hard_one(prompt: str) -> dict | None:
    try:
        return json.loads(_strip_fence(text(_judge.invoke(prompt))))
    except (json.JSONDecodeError, TypeError, ValueError) as e:
        logger.warning(f"Unparseable hard test: {e}")
        return None


def _vague_prompt(page: dict, neighbours: list[str], gist: list[dict], voice: str) -> str:
    excerpts = "\n\n".join(f"[section {i+1}]\n{c['text'][:600]}" for i, c in enumerate(gist))
    others = "\n".join(f"- {t[:110]}" for t in neighbours) or "- (none)"
    banned = ", ".join(page["identifying"]) or "(none)"
    return f"""Someone read this page days or weeks ago and now only half-remembers it.
You are writing the question they would type to find it again.

THE PAGE
Title: {page['title']}
Site: {page['domain']}
What it covers:
{excerpts}

ALSO IN THEIR HISTORY — the most similar other pages:
{others}
{voice}
Write ONE question in the voice of someone recalling the page from memory.

DO:
- Frame it as recall of a visit: "the article i read about ...", "that repo i \
visited that had ...", "i read something on ... what did it say".
- Refer to the page by its SUBJECT, described in YOUR OWN words.
- Ask for something the page genuinely answers.
- Keep it short and informal, the way people type. Lowercase is fine.

DO NOT:
- Use ANY of these words, in any form. They name this specific page rather than \
its subject, and using them turns the question into a lookup: {banned}
- Reuse distinctive phrases from the excerpts. Subject words are fine; borrowed \
phrasing is not.
- Be so vague that one of the similar pages listed above could also answer it. It \
must point at THIS page and no other.
- Invent anything the page does not contain.

If the two constraints genuinely conflict — the page cannot be pointed at without
a banned word — output exactly: {{"question": ""}}

{_JSON_TAIL}"""


def _multi_chunk_prompt(page: dict, picked: list[dict], voice: str) -> str:
    excerpts = "\n\n".join(
        f"--- PASSAGE {i+1} (from section {c['index']}) ---\n{c['text'][:700]}"
        for i, c in enumerate(picked)
    )
    banned = ", ".join(page["identifying"]) or "(none)"
    return f"""Below are {len(picked)} passages from DIFFERENT, NON-ADJACENT parts of ONE web page.

Page: "{page['title']}" ({page['domain']})

{excerpts}
{voice}
Write ONE question that CANNOT be answered correctly from any single passage —
answering it fully requires information from ALL {len(picked)} of them.

DO:
- Prefer shapes that force assembly: "what are all the X it lists", "how does A \
compare with B", "what are the steps from X through to Y".
- Ask it from memory, the way a person types: short, informal, lowercase is fine.
- Make `reference_answer` draw on every passage.

DO NOT:
- Staple separate questions together with "and". ONE question, ONE combined answer.
- Use ANY of these words — they name this specific page rather than its \
subject: {banned}
- Copy distinctive phrases from the passages.
- Mention "the passages", "the page" or "the text" — the person asking has no \
document in front of them.

{_JSON_TAIL}"""


def _multi_page_prompt(a: dict, b: dict, ca: dict, cb: dict, voice: str) -> str:
    banned = ", ".join(sorted(set(a["identifying"]) | set(b["identifying"]))) or "(none)"
    return f"""Below are excerpts from TWO different pages in someone's browsing history.

--- PAGE A: "{a['title']}" ({a['domain']}) ---
{ca['text'][:700]}

--- PAGE B: "{b['title']}" ({b['domain']}) ---
{cb['text'][:700]}
{voice}
Write ONE question whose correct answer needs BOTH pages. A comparison or a
connection between them is usually the honest shape.

DO:
- Ask it from memory, informally: "i read two things about X, how did they differ".
- Make it genuinely require both — if either page alone answers it, it is not a \
valid question for this set.

DO NOT:
- Staple two questions together with "and". ONE question.
- Use ANY of these words — they name a specific page rather than its \
subject: {banned}
- Name the sites or authors. Refer to the subjects.
- Force a connection that is not really there. If these two pages have nothing \
substantive in common, output exactly: {{"question": ""}}

{_JSON_TAIL}"""


def _finalise(
    raw: dict, *, qtype: str, urls: list[str], chunks: list[dict], identifying: list[str] = ()
) -> dict | None:
    """Validate one generated row and attach labels + leak measurements."""
    if not raw or not str(raw.get("question", "")).strip():
        return None  # includes the deliberate "cannot write a valid question" escape
    source = " ".join(c["text"] for c in chunks)
    row = TestQuestion(
        question=str(raw["question"]).strip(),
        keywords=[str(k) for k in raw.get("keywords", []) if isinstance(k, (str, int, float))],
        reference_answer=str(raw.get("reference_answer", "")),
        category=str(raw.get("category", "general")),
        question_type=qtype,
        relevant_urls=urls,
        source_chunk_ids=[c["id"] for c in chunks],
    ).model_dump()
    row["leak"] = round(leak_score(row["question"], source), 4)
    row["word_leak"] = round(word_leak(row["question"], source), 4)
    # Only meaningful for `vague`, where "describe, do not name" is the rule given.
    nl = name_leak(row["question"], list(identifying))
    row["name_leak"] = round(nl, 4) if nl is not None else None
    row["generated_by"] = JUDGE_MODEL_ID
    return row


def generate_hard(n: int = 60, seed: int = 42) -> list[dict]:
    """Write `n` hard tests, split roughly evenly across the three shapes.

    Split rather than weighted because each shape probes a different failure and
    the whole point is to read them as separate rows. A set that is 80% vague
    would report one number dominated by one shape, which is the mistake the
    tier system already exists to prevent.
    """
    pages = _corpus()
    rng = random.Random(seed)  # seeded: regenerating must not reshuffle the corpus
    voice = _voice_prompt()
    per_type = max(1, n // 3)
    out: list[dict] = []

    # ── vague: one per page, sampled across the corpus ──
    urls = sorted(pages)
    rng.shuffle(urls)
    for url in urls:
        if sum(1 for r in out if r["question_type"] == "vague") >= per_type:
            break
        page = pages[url]
        if not (gist := _spread(page["chunks"], 3)):
            gist = page["chunks"][:3]  # short page: every chunk is the gist
        neighbours = [pages[u]["title"] for _, u in _nearest_pages(pages, url, 5)]
        raw = _generate_hard_one(_vague_prompt(page, neighbours, gist, voice))
        # `chunks=gist` so leak is measured against the text the generator saw.
        if row := _finalise(
            raw, qtype="vague", urls=[url], chunks=gist, identifying=page["identifying"]
        ):
            # But the LABEL is the page, not those chunks. A vague question asks
            # about the page's subject, so any chunk of it is a legitimate answer;
            # pinning chunk-level ground truth here would invent a requirement the
            # question never had, and chunk_coverage would punish a correct answer.
            row["source_chunk_ids"] = []
            out.append(row)
            logger.info(f"  vague {len(out)}: {row['question'][:70]}")

    # ── multi_chunk: pages long enough to supply non-adjacent sections ──
    eligible = [u for u in urls if len(pages[u]["chunks"]) >= MULTI_MIN_CHUNKS]
    logger.info(f"{len(eligible)}/{len(pages)} pages have ≥{MULTI_MIN_CHUNKS} chunks")
    made = 0
    for url in eligible:
        if made >= per_type:
            break
        page = pages[url]
        if not (picked := _spread(page["chunks"], MULTI_CHUNK_N)):
            continue
        raw = _generate_hard_one(_multi_chunk_prompt(page, picked, voice))
        if row := _finalise(
            raw, qtype="multi_chunk", urls=[url], chunks=picked,
            identifying=page["identifying"],
        ):
            out.append(row)
            made += 1
            logger.info(f"  multi_chunk {made}: {row['question'][:70]}")

    # ── multi_page: the most similar page pairs ──
    seen: set[tuple[str, str]] = set()
    pairs: list[tuple[float, str, str]] = []
    near_dupes = 0
    for url in pages:
        for sim, other in _nearest_pages(pages, url, 1):
            key = tuple(sorted((url, other)))
            if key in seen:
                continue
            seen.add(key)
            if sim > PAIR_SIM_CEILING:
                near_dupes += 1
            elif sim >= PAIR_SIM_FLOOR:
                pairs.append((sim, key[0], key[1]))
    pairs.sort(reverse=True)  # most similar usable pair first — the most defensible
    logger.info(
        f"{len(pairs)} page pairs in cosine [{PAIR_SIM_FLOOR}, {PAIR_SIM_CEILING}]; "
        f"{near_dupes} rejected as near-duplicates"
    )

    made = 0
    for sim, ua, ub in pairs:
        if made >= per_type:
            break
        a, b = pages[ua], pages[ub]
        ca, cb = a["chunks"][len(a["chunks"]) // 2], b["chunks"][len(b["chunks"]) // 2]
        raw = _generate_hard_one(_multi_page_prompt(a, b, ca, cb, voice))
        if row := _finalise(
            raw, qtype="multi_page", urls=[ua, ub], chunks=[ca, cb],
            identifying=sorted(set(a["identifying"]) | set(b["identifying"])),
        ):
            row["pair_similarity"] = round(sim, 4)
            out.append(row)
            made += 1
            logger.info(f"  multi_page {made} (cos {sim:.2f}): {row['question'][:60]}")

    save_jsonl(out, HARD_TESTS_FILE)

    print(f"\n{'='*62}\n  HARD TESTS — {len(out)} questions\n{'='*62}")
    for qtype in ("vague", "multi_chunk", "multi_page"):
        rows = [r for r in out if r["question_type"] == qtype]
        if not rows:
            print(f"  {qtype:<13}   0")
            continue
        leak = sum(r["leak"] for r in rows) / len(rows)
        line = f"  {qtype:<13}{len(rows):>4}   phrase leak {leak:.3f}"
        if named := [r for r in rows if r.get("name_leak") is not None]:
            nl = sum(r["name_leak"] for r in named) / len(named)
            broke = sum(1 for r in named if r["name_leak"] > 0)
            line += f"   name leak {nl:.3f}  ({broke}/{len(named)} used a banned term)"
        print(line)
    print(
        f"\n  name leak = fraction of a page's IDENTIFYING terms (title words in\n"
        f"  ≤{MAX_IDENTIFYING_DF} of {len(pages)} pages) that the question reused. Topical words like\n"
        f"  \"system design\" do not count — only words that name this page.\n"
        f"  Any value > 0 is a question that looked something up instead of\n"
        f"  recalling it. Inspect those rows.\n"
        f"  → {HARD_TESTS_FILE.name}\n"
        f"  Next: python evaluate.py compare   (retrieval only, no LLM calls)\n"
    )
    return out


def _retrieval_row(label: str, tests: list[TestQuestion], resolve) -> None:
    if not tests:
        print(f"  {label:<16}   — empty")
        return
    scores = [score_retrieval(t, resolve) for t in tests]
    leaks = [t.leak for t in tests if t.leak is not None]
    covered = [s for s in scores if s.n_required_chunks]
    n = len(scores)
    cov = f"{sum(s.chunk_coverage for s in covered)/len(covered):>8.3f}" if covered else f"{'—':>8}"
    print(
        f"  {label:<16}{n:>4}"
        f"{sum(s.hit_at(1) for s in scores)/n:>8.3f}"
        f"{sum(s.hit_at(3) for s in scores)/n:>8.3f}"
        f"{sum(s.hit_at(10) for s in scores)/n:>8.3f}"
        f"{sum(s.mrr for s in scores)/n:>8.3f}"
        f"{sum(s.recall_at_k for s in scores)/n:>8.3f}"
        f"{cov}"
        f"{(sum(leaks)/len(leaks) if leaks else float('nan')):>7.3f}"
    )


def compare_retrieval() -> None:
    """Score every test file on retrieval ONLY and print them side by side.

    Retrieval scoring costs $0 — local embeddings and a Chroma query. So a change
    to the test data can be validated without spending a single LLM call on
    judging, and the delta isolates the one variable that changed: the questions.

    Hard tests are broken out BY SHAPE, not rolled into one row. Averaging a
    vague question with a multi_page one hides which of the two the retriever
    actually fails, and those failures have different fixes.
    """
    resolve = _label_resolver()
    print(f"\n{'='*88}\n  RETRIEVAL — page-level, k=10\n{'='*88}")
    print(
        f"  {'set':<16}{'n':>4}{'R@1':>8}{'R@3':>8}{'R@10':>8}"
        f"{'MRR':>8}{'pageR':>8}{'chunkR':>8}{'leak':>7}"
    )

    for label, path in (
        ("synthetic", TESTS_FILE),
        ("paraphrased", PARAPHRASED_TESTS_FILE),
        ("golden", GOLDEN_TESTS_FILE),
    ):
        _retrieval_row(label, load_tests(path), resolve)

    hard = load_tests(HARD_TESTS_FILE)
    for qtype in ("vague", "multi_chunk", "multi_page"):
        if rows := [t for t in hard if t.question_type == qtype]:
            _retrieval_row(f"hard:{qtype}", rows, resolve)

    print(
        "\n  R@k    = the labelled page's BEST chunk reached rank k (any-hit).\n"
        "  pageR  = fraction of ALL labelled pages retrieved — the one that matters\n"
        "           for multi_page, where any-hit can be 1.0 on half an answer.\n"
        "  chunkR = fraction of REQUIRED chunks retrieved. A lower bound: chunks\n"
        "           overlap, so a neighbouring chunk may carry the fact and still\n"
        "           count as a miss. Only defined where chunk-level labels exist.\n"
        "  leak   = question bigrams reused from the source text. Lower is harder.\n"
    )
    print(f"  Random-baseline R@10 by set (expected from 10 uniform draws):")
    for label, tests in (
        ("synthetic", load_tests(TESTS_FILE)),
        ("paraphrased", load_tests(PARAPHRASED_TESTS_FILE)),
        ("hard", hard),
        ("golden", load_tests(GOLDEN_TESTS_FILE)),
    ):
        if tests:
            print(f"    {label:<14}{random_baseline(tests, resolve):.3f}")
    print(
        "\n  Read the GAP to the baseline, not the absolute number. A small\n"
        "  synthetic→paraphrased delta means the circularity was never mainly\n"
        "  lexical; the hard rows are the test of that claim.\n"
    )



# ─── Page inventory ─────────────────────────────────────────────────────────
# A human-readable catalogue of the corpus, so golden questions can be authored
# without reading 90 pages. The LLM returns ONLY topic groupings as indices —
# every fact printed below comes from the actual data.

PEEK_CHARS = 200


def _indexed_pages() -> list[dict]:
    """One record per page IN THE INDEX, joined to its scraped text.

    Driven off the index, not scraped_pages.jsonl: that file still holds the 21
    duplicates index.py excluded, and a golden question labelled with an
    unreachable page would score as a retrieval failure rather than a bad label.
    """
    collection = PersistentClient(path=VECTOR_DB_DIR).get_collection(collection_name())
    metas = collection.get(include=["metadatas"])["metadatas"]
    if not metas:
        raise SystemExit("Index is empty. Run index.py first.")

    chunk_counts = Counter(m["canonical_url"] for m in metas)
    first: dict[str, dict] = {}
    for m in metas:
        first.setdefault(m["canonical_url"], m)

    content = {p["url"]: p.get("content", "") for p in load_jsonl(SCRAPED_FILE)}

    pages = [
        {
            "canonical_url": canonical,
            "title": meta.get("title") or "(untitled)",
            "domain": meta.get("domain", ""),
            "visits": meta.get("visit_count", 0),
            "last_visit": meta.get("last_visit_date", ""),
            "words": meta.get("word_count", 0),
            "chunks": chunk_counts[canonical],
            "peek": " ".join(content.get(meta["url"], "").split())[:PEEK_CHARS],
        }
        for canonical, meta in first.items()
    ]
    # Longest first: a 12,000-word course page supports far more questions than a
    # 300-word landing page, so it should be read while attention is freshest.
    pages.sort(key=lambda p: -p["words"])
    return pages


@retry(wait=wait_exponential(multiplier=1, min=5, max=60), stop=stop_after_attempt(4))
def _propose_groups(pages: list[dict]) -> dict[str, list[int]]:
    """One call for the whole set, on the JUDGE model.

    "Is LangChain its own topic or part of RAG?" cannot be answered one page at a
    time — per-page classification needs a taxonomy fixed in advance, which is
    the thing being discovered. Small models fail this, producing a few vague
    buckets with pages assigned twice.
    """
    listing = "\n".join(
        f"{i}. {p['title'][:110]}  [{p['domain']}]" for i, p in enumerate(pages, 1)
    )
    prompt = f"""Below are {len(pages)} web pages from someone's browser history.

Group them into 6-12 topic groups. Use specific, concrete topic names describing
the actual subject matter (e.g. "RAG & Vector Search", "Job Listings"), not vague
ones like "Technology" or "Miscellaneous".

Pages:
{listing}

Rules:
- Every number from 1 to {len(pages)} must appear in exactly one group.
- Do NOT rewrite the titles. Return numbers only.

Output ONLY a JSON object: {{"Topic Name": [1, 4, 9], "Another": [2, 3]}}"""

    groups = json.loads(_strip_fence(text(_judge.invoke(prompt))))
    if not isinstance(groups, dict):
        raise ValueError(f"Expected a JSON object, got {type(groups).__name__}")
    return groups


def _assign(pages: list[dict], groups: dict[str, list[int]]) -> dict[str, list[dict]]:
    """Resolve indices to real pages. Three failure modes, all visible:
    out-of-range → dropped + logged; duplicate → first group wins + logged;
    missing → "Unsorted". A grouping tool must never be able to lose an item.
    """
    assigned: dict[str, list[dict]] = {}
    claimed: set[int] = set()

    for topic, indices in groups.items():
        bucket = []
        for i in indices if isinstance(indices, list) else []:
            if not isinstance(i, int) or not 1 <= i <= len(pages):
                logger.warning(f"Invalid index {i!r} under '{topic}'")
                continue
            if i in claimed:
                logger.warning(f"Index {i} assigned twice; keeping first group")
                continue
            claimed.add(i)
            bucket.append(pages[i - 1])
        if bucket:
            assigned[topic] = bucket

    if missing := [p for i, p in enumerate(pages, 1) if i not in claimed]:
        logger.warning(f"{len(missing)} pages ungrouped — filed as Unsorted")
        assigned["Unsorted"] = missing
    return assigned


_INVENTORY_HEADER = """# Page Inventory

**{n_pages} pages · {n_chunks:,} chunks** in `{collection}`.

Everything the retriever can reach. Use it to write golden tests in
`data/golden_tests.jsonl`, one JSON object per line:

```json
{{"question": "...", "relevant_urls": ["<canonical url>"], "reference_answer": "...", "category": "..."}}
```

**Write the question the way you would actually ask it** — vague, partial, from
memory ("that post about splitting documents for embeddings"). Do NOT copy
phrasing out of the peek text below. A question reusing the page's own words
tests string matching, not retrieval — that is exactly the flaw that makes the
synthetic tests unusable.

Use the `canonical_url` verbatim in `relevant_urls`; that is the key the index is
labelled with. Multiple urls are fine when several pages legitimately answer it.

Also write questions about topics NOT in this list. The system should refuse
those, and nothing currently tests whether it does.

---

"""


def build_inventory() -> dict:
    pages = _indexed_pages()
    n_chunks = sum(p["chunks"] for p in pages)

    try:
        groups = _propose_groups(pages)
    except Exception as e:
        # The facts are the valuable part; topic headings are convenience. A
        # failed grouping must not cost you the inventory.
        logger.error(f"Grouping failed ({e}); emitting a flat list")
        groups = {}

    grouped = _assign(pages, groups)

    out = [_INVENTORY_HEADER.format(
        n_pages=len(pages), n_chunks=n_chunks, collection=collection_name()
    )]
    for topic in sorted(grouped, key=lambda t: (t == "Unsorted", -len(grouped[t]))):
        out.append(f"## {topic}  ({len(grouped[topic])} pages)\n")
        for p in grouped[topic]:
            out.append(f"### {p['title']}\n")
            out.append(f"- `{p['canonical_url']}`")
            out.append(
                f"- {p['domain']} · {p['visits']} visit(s) · last {p['last_visit']} "
                f"· {p['words']:,} words · {p['chunks']} chunks"
            )
            if p["peek"]:
                out.append(f"- > {p['peek']}…")
            out.append("")
        out.append("")

    PAGE_INVENTORY_FILE.write_text("\n".join(out))
    return {"pages": len(pages), "chunks": n_chunks, "topics": len(grouped)}


# ─── CLI ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"

    if cmd == "inventory":
        s = build_inventory()
        print(f"\n✅ {PAGE_INVENTORY_FILE}")
        print(f"   {s['pages']} pages · {s['chunks']:,} chunks · {s['topics']} topics")

    elif cmd == "generate":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
        tests = generate_tests(n)
        print(f"\n✅ {len(tests)} synthetic tests → {TESTS_FILE}")
        print("   ⚠ Circular by construction. Next: python evaluate.py paraphrase")

    elif cmd == "paraphrase":
        paraphrase_tests()

    elif cmd == "hard":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 60
        generate_hard(n)

    elif cmd == "rescore":
        print("\nRecomputing leak with the current metric (no LLM calls):")
        rescore_leak()
        print()

    elif cmd == "compare":
        compare_retrieval()

    elif cmd == "run":
        path = TESTS_FILE
        if "--golden" in sys.argv:
            path = GOLDEN_TESTS_FILE
        elif "--hard" in sys.argv:
            path = HARD_TESTS_FILE
        elif "--paraphrased" in sys.argv:
            path = PARAPHRASED_TESTS_FILE
        print_results(run_evaluation(path))

    else:
        raise SystemExit(
            f"Unknown command '{cmd}'. Use: inventory | generate [n] | paraphrase | "
            f"hard [n] | rescore | compare | run [--paraphrased|--hard|--golden]"
        )
