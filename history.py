"""Stage 1 — browser history → filter → canonicalise → dedupe → JSONL.

    python history.py                   extract, filter, save
    python history.py dry-run           report what the filter would do
    python history.py sample-dropped 30 write a labelling worksheet
    python history.py filter-recall     score the labelled worksheet

Chromium browsers (Chrome, Edge, Brave, Arc, Vivaldi) and Firefox keep history in
SQLite. A running browser holds a lock on it that no PRAGMA can bypass — so we
copy the file first.

Four filter rules and one guard, in cheapest-first order. Every drop is written
to data/excluded_urls.jsonl with its reason: a silent drop is unauditable.
"""

import os
import re
import sys
import json
import math
import random
import shutil
import sqlite3
import logging
import tempfile
from pathlib import Path
from collections import Counter
from datetime import datetime, timedelta, timezone
from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode

from config import (
    BROWSER,
    BROWSER_PROFILE,
    HISTORY_DB_PATH,
    HISTORY_DAYS,
    HISTORY_FILE,
    EXCLUDED_URLS_FILE,
    FILTER_AUDIT_FILE,
    BLOCKED_URL_SUBSTRINGS,
    INTERNAL_DOMAIN_SUFFIXES,
    APP_PATH_FRAGMENTS,
    ID_PATH_PATTERNS,
    TEMPLATE_TITLE_THRESHOLD,
    TRACKING_PARAM_PREFIXES,
    TRACKING_QUERY_PARAMS,
)

logger = logging.getLogger(__name__)

_ID_PATH_RE = [re.compile(p) for p in ID_PATH_PATTERNS]  # compile once, not per URL


class Drop:
    """Drop reasons. Named constants because these become aggregate counts —
    a typo'd string literal silently splits one real number into two wrong ones.
    """

    BLOCKED = "blocked"                    # rule 1: known-bad site, or non-http
    INTERNAL_DOMAIN = "internal_domain"    # rule 2: corporate estate
    APP_URL = "app_url"                    # rule 3: app view, not prose
    TEMPLATE_TITLE = "template_title"      # rule 4: title shared by N+ urls
    EMPTY_TITLE = "empty_title"            # guard: redirect or API call
    DUPLICATE_URL = "duplicate_url"        # same page, different string
    DUPLICATE_CONTENT = "duplicate_content"  # same text, unrelated urls


# ─── JSONL ──────────────────────────────────────────────────────────────────
# One JSON object per line: append-friendly, stream-readable, greppable. A JSON
# array can't be appended to; CSV mangles URLs containing commas.


def save_jsonl(data: list[dict], path: Path) -> None:
    with open(path, "w") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")
    logger.info(f"Saved {len(data)} records to {path.name}")


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(item: dict, path: Path) -> None:
    """Append one record. Used mid-scrape so a crash doesn't lose completed work."""
    with open(path, "a") as f:
        f.write(json.dumps(item) + "\n")


# ─── Canonicalisation & dedupe ──────────────────────────────────────────────


def _is_tracking_param(key: str) -> bool:
    k = key.lower()
    return k.startswith(TRACKING_PARAM_PREFIXES) or k in TRACKING_QUERY_PARAMS


def canonicalize_url(url: str) -> str:
    """Reduce a URL to a stable identity KEY for the page it points at.

    Not a fetchable URL — callers keep the original for fetching. Normalises
    scheme, www., trailing slash, fragment and tracking params; deliberately
    preserves path case and unknown params.
    """
    try:
        parts = urlsplit(url)
    except ValueError:
        return url  # Malformed — stays its own key rather than merging wrongly

    if parts.scheme not in ("http", "https"):
        return url

    host = parts.netloc.lower()
    if "@" in host:
        host = host.split("@", 1)[1]
    if host.endswith((":80", ":443")):
        host = host.rsplit(":", 1)[0]
    if host.startswith("www."):
        host = host[4:]

    path = parts.path or "/"
    if len(path) > 1:
        path = path.rstrip("/") or "/"

    kept = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not _is_tracking_param(k)
    ]
    # Sorted so ?a=1&b=2 and ?b=2&a=1 produce one key.
    return urlunsplit(("https", host, path, urlencode(sorted(kept)), ""))


def dedupe_by_key(entries: list[dict], key_fn, reason: str) -> tuple[list[dict], list[dict]]:
    """Collapse entries sharing a key. Returns (kept, dropped_audit).

    The key decides what "same page" MEANS; this decides which variant survives.
    Two callers pass two keys (canonical url, content hash) but share this one
    implementation, so a page cannot win one pass and lose the other.

    Winner: highest visit_count, tie-break shortest url. Counts are SUMMED onto
    the winner — index.py embeds visit_count into every chunk's context header.

    Groups are collected fully before picking. A streaming version accumulates
    into the incumbent, so by the third variant it compares a challenger against
    an already-summed total and picks the wrong winner.
    """
    groups: dict[str, list[dict]] = {}
    for entry in entries:
        groups.setdefault(key_fn(entry), []).append(entry)

    kept: list[dict] = []
    dropped: list[dict] = []

    for group in groups.values():
        winner, *losers = sorted(
            group, key=lambda e: (-e.get("visit_count", 0), len(e["url"]))
        )
        winner = {**winner, "visit_count": sum(e.get("visit_count", 0) for e in group)}
        kept.append(winner)
        dropped.extend(
            {
                "url": loser["url"],
                "title": loser.get("title", ""),
                "domain": loser.get("domain", ""),
                "drop_reason": reason,
                "duplicate_of": winner["url"],
            }
            for loser in losers
        )

    return kept, dropped


def dedupe_by_canonical(entries: list[dict]) -> tuple[list[dict], list[dict]]:
    """Collapse URL variants naming the same page. Kept entries gain canonical_url."""
    tagged = [{**e, "canonical_url": canonicalize_url(e["url"])} for e in entries]
    kept, dropped = dedupe_by_key(tagged, lambda e: e["canonical_url"], Drop.DUPLICATE_URL)
    if dropped:
        logger.info(f"Dedupe: {len(entries)} → {len(kept)} ({len(dropped)} url variants)")
    return kept, dropped


# ─── The filter ─────────────────────────────────────────────────────────────


def _is_internal(host: str) -> bool:
    """Rule 2. Suffix match, so one entry kills an entire internal estate."""
    h = host.lower()
    return any(h == s.lstrip(".") or h.endswith(s) for s in INTERNAL_DOMAIN_SUFFIXES)


def _is_app_url(parts) -> bool:
    """Rule 3 — an application view rather than prose. Three signals, one rule:

    app path      /commit/, /settings, /api/
    id segment    /1234567, a UUID, a long hex blob
    spa fragment  a "/" inside the fragment is client-side routing, e.g.
                  portal.azure.com/#view/Microsoft_AAD_IAM/Overview — the server
                  path is just "/", so no path rule can see it. Doc anchors
                  (#installation) have no slash and survive.

    They were three separate rules dropping 117 / 133 / 41 URLs. One rule, one
    reason, same verdict — the counts were never acted on separately.
    """
    path = parts.path.lower()
    return (
        any(frag in path for frag in APP_PATH_FRAGMENTS)
        or any(rx.match(seg) for seg in path.split("/") if seg for rx in _ID_PATH_RE)
        or "/" in parts.fragment
    )


def classify_url(entry: dict, template_titles: set[str]) -> str | None:
    """Return a Drop reason, or None to keep.

    None-means-keep because the question is "what is wrong with this URL?" — no
    answer means nothing is wrong, and the reason comes back for free.
    """
    url = entry["url"]
    title = (entry.get("title") or "").strip()

    if not title:
        return Drop.EMPTY_TITLE

    parts = urlsplit(url)
    # Non-http schemes (file://, javascript:) fold in here: structurally the same
    # category as the chrome:// entries already in the blocklist.
    if parts.scheme not in ("http", "https"):
        return Drop.BLOCKED

    if any(s in url.lower() for s in BLOCKED_URL_SUBSTRINGS):
        return Drop.BLOCKED

    if _is_internal(parts.netloc):
        return Drop.INTERNAL_DOMAIN

    if _is_app_url(parts):
        return Drop.APP_URL

    if title in template_titles:
        return Drop.TEMPLATE_TITLE

    return None


def _template_titles(entries: list[dict]) -> set[str]:
    """Rule 4. You cannot tell "Password Vault" is a template from one URL —
    repetition across the corpus is the signal, hence a survey pass first.
    """
    counts = Counter(
        t for e in entries if (t := (e.get("title") or "").strip())
    )
    titles = {t for t, n in counts.items() if n >= TEMPLATE_TITLE_THRESHOLD}
    if titles:
        logger.info(f"{len(titles)} template titles (shared by {TEMPLATE_TITLE_THRESHOLD}+ urls)")
    return titles


def filter_history(entries: list[dict]) -> tuple[list[dict], dict[str, int]]:
    """Dedupe then filter. Returns (kept, drop_counts); drops go to disk.

    Dedupe runs FIRST for two reasons, the second non-obvious: rule 4 counts
    DISTINCT urls sharing a title, and three variants of one page are three urls
    with one title — enough of those would push a real article over the
    threshold and delete it. Deduping first makes that count mean what it says.
    """
    n_in = len(entries)
    entries, dropped = dedupe_by_canonical(entries)
    counts: Counter = Counter(d["drop_reason"] for d in dropped)

    templates = _template_titles(entries)
    kept = []
    for entry in entries:
        reason = classify_url(entry, templates)
        if reason is None:
            kept.append(entry)
        else:
            counts[reason] += 1
            dropped.append({
                "url": entry["url"],
                "title": entry.get("title", ""),
                "domain": entry.get("domain", ""),
                "drop_reason": reason,
            })

    # Rewrite, not append: this is one run's full verdict under current rules.
    save_jsonl(dropped, EXCLUDED_URLS_FILE)

    logger.info(f"Filter: {n_in} → {len(kept)} kept, {len(dropped)} dropped")
    for reason, n in counts.most_common():
        logger.info(f"    {reason}: {n}")
    return kept, dict(counts)


# ─── Browser SQLite ─────────────────────────────────────────────────────────

# Per-OS user-data directories. Chromium browsers put each profile in a subfolder
# ("Default", "Profile 1", ...) with a `History` file inside.
_CHROMIUM_DIRS = {
    "chrome": {
        "darwin": "~/Library/Application Support/Google/Chrome",
        "win32": "%LOCALAPPDATA%/Google/Chrome/User Data",
        "linux": "~/.config/google-chrome",
    },
    "edge": {
        "darwin": "~/Library/Application Support/Microsoft Edge",
        "win32": "%LOCALAPPDATA%/Microsoft/Edge/User Data",
        "linux": "~/.config/microsoft-edge",
    },
    "brave": {
        "darwin": "~/Library/Application Support/BraveSoftware/Brave-Browser",
        "win32": "%LOCALAPPDATA%/BraveSoftware/Brave-Browser/User Data",
        "linux": "~/.config/BraveSoftware/Brave-Browser",
    },
    "vivaldi": {
        "darwin": "~/Library/Application Support/Vivaldi",
        "win32": "%LOCALAPPDATA%/Vivaldi/User Data",
        "linux": "~/.config/vivaldi",
    },
    "chromium": {
        "darwin": "~/Library/Application Support/Chromium",
        "win32": "%LOCALAPPDATA%/Chromium/User Data",
        "linux": "~/.config/chromium",
    },
    "arc": {
        "darwin": "~/Library/Application Support/Arc/User Data",
    },
}

_FIREFOX_DIRS = {
    "darwin": ["~/Library/Application Support/Firefox/Profiles"],
    "win32": ["%APPDATA%/Mozilla/Firefox/Profiles"],
    "linux": ["~/.mozilla/firefox", "~/snap/firefox/common/.mozilla/firefox"],
}

SUPPORTED_BROWSERS = (*_CHROMIUM_DIRS, "firefox")


def _platform() -> str:
    return "linux" if sys.platform.startswith("linux") else sys.platform


def _expand(path: str) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(path)))


def _firefox_db() -> Path:
    """places.sqlite of the chosen Firefox profile.

    Firefox profile folders have random prefixes ("x8k2.default-release"), so
    BROWSER_PROFILE is matched as a substring; with none set, the profile whose
    history was written most recently wins.
    """
    candidates = [
        db
        for root in _FIREFOX_DIRS.get(_platform(), [])
        for db in _expand(root).glob("*/places.sqlite")
        if BROWSER_PROFILE in db.parent.name
    ]
    if not candidates:
        raise FileNotFoundError(
            "No Firefox profile with places.sqlite found"
            + (f" matching BROWSER_PROFILE={BROWSER_PROFILE!r}" if BROWSER_PROFILE else "")
            + ". Set HISTORY_DB_PATH to the file directly."
        )
    return max(candidates, key=lambda p: p.stat().st_mtime)


def history_db_path() -> Path:
    """Locate the history database for BROWSER on this OS."""
    if HISTORY_DB_PATH:
        return _expand(HISTORY_DB_PATH)
    if BROWSER not in SUPPORTED_BROWSERS:
        raise SystemExit(f"HISTORY_BROWSER must be one of {', '.join(SUPPORTED_BROWSERS)}, got {BROWSER!r}")
    if BROWSER == "firefox":
        return _firefox_db()

    base = _CHROMIUM_DIRS[BROWSER].get(_platform())
    if base is None:
        raise SystemExit(
            f"No known {BROWSER} location on {sys.platform}. Set HISTORY_DB_PATH."
        )
    return _expand(base) / (BROWSER_PROFILE or "Default") / "History"


# Seconds between 1601-01-01 (Windows NT epoch, what Chromium uses) and 1970.
_CHROMIUM_EPOCH_OFFSET = 11_644_473_600


def _from_chromium(chromium_us: int) -> datetime:
    if not chromium_us:
        return datetime(1970, 1, 1, tzinfo=timezone.utc)
    return datetime.fromtimestamp(
        chromium_us / 1_000_000 - _CHROMIUM_EPOCH_OFFSET, tz=timezone.utc
    )


def _to_chromium(dt: datetime) -> int:
    return int((dt.timestamp() + _CHROMIUM_EPOCH_OFFSET) * 1_000_000)


def _from_unix_us(us: int) -> datetime:
    return datetime.fromtimestamp((us or 0) / 1_000_000, tz=timezone.utc)


# urls holds one row per distinct URL; visits one row per visit. The join sums
# visit_duration. hidden=0 excludes URLs the browser itself hid (redirects).
_CHROMIUM_SQL = """
    SELECT u.url, u.title, u.visit_count, u.last_visit_time AS ts,
           COALESCE(SUM(v.visit_duration), 0) AS duration_us
    FROM urls u LEFT JOIN visits v ON u.id = v.url
    WHERE u.last_visit_time > ? AND u.hidden = 0
    GROUP BY u.url ORDER BY u.last_visit_time DESC
"""

# Firefox timestamps are unix microseconds, and it does not record dwell time.
_FIREFOX_SQL = """
    SELECT url, title, visit_count, last_visit_date AS ts, 0 AS duration_us
    FROM moz_places
    WHERE last_visit_date > ? AND hidden = 0 AND visit_count > 0
    ORDER BY last_visit_date DESC
"""


def _query_history(days: int) -> list[dict]:
    """Copy the locked DB, then read recent URLs."""
    db = history_db_path()
    if not db.exists():
        raise FileNotFoundError(
            f"{BROWSER} history not found at {db}. Set BROWSER_PROFILE if you use a "
            f"non-default profile, or HISTORY_DB_PATH to point at the file."
        )

    firefox = BROWSER == "firefox" or db.name == "places.sqlite"
    since = datetime.now(tz=timezone.utc) - timedelta(days=days)
    cutoff = int(since.timestamp() * 1_000_000) if firefox else _to_chromium(since)
    to_dt = _from_unix_us if firefox else _from_chromium

    with tempfile.TemporaryDirectory(prefix="browser_history_") as tmp:
        copy = Path(tmp) / db.name
        shutil.copy2(db, copy)
        # Recent visits may still sit in the write-ahead log of a running browser.
        wal = db.with_name(db.name + "-wal")
        if wal.exists():
            shutil.copy2(wal, copy.with_name(copy.name + "-wal"))

        conn = sqlite3.connect(str(copy))
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(_FIREFOX_SQL if firefox else _CHROMIUM_SQL, (cutoff,)).fetchall()
        finally:
            conn.close()

    results = [
        {
            "url": r["url"],
            "title": r["title"] or "",
            "domain": urlsplit(r["url"]).netloc,
            "visit_count": r["visit_count"],
            "last_visit_time": to_dt(r["ts"]).isoformat(),
            "total_duration_seconds": round(r["duration_us"] / 1_000_000, 1),
        }
        for r in rows
    ]
    logger.info(f"Read {len(results)} URLs from the last {days} days ({db})")
    return results


def extract_history(days: int | None = None) -> list[dict]:
    """Extract → filter → save. Returns the kept entries."""
    kept, _ = filter_history(_query_history(days or HISTORY_DAYS))
    save_jsonl(kept, HISTORY_FILE)

    top = Counter(e["domain"] for e in kept).most_common(10)
    logger.info(f"Top domains: {', '.join(f'{d}({n})' for d, n in top)}")
    return kept


# ─── Filter recall audit ────────────────────────────────────────────────────
# Label a random sample of drops to find out how many GOOD pages the filter is
# throwing away — the rules are otherwise tuned by eyeballing the URLs they judge.


def sample_dropped(n: int = 30) -> None:
    """Write a labelling worksheet of n randomly dropped URLs.

    Duplicates are excluded from the frame: collapsing a duplicate is correct by
    construction, so counting those as drops would flatter the filter.
    """
    pool = [
        d
        for d in load_jsonl(EXCLUDED_URLS_FILE)
        if d["drop_reason"] not in (Drop.DUPLICATE_URL, Drop.DUPLICATE_CONTENT)
    ]
    if not pool:
        raise SystemExit("No drops recorded. Run `python history.py` first.")

    # Seeded: re-running must not quietly reshuffle a sample you already labelled.
    sample = random.Random(42).sample(pool, min(n, len(pool)))
    save_jsonl(
        [{**d, "population": len(pool), "verdict": ""} for d in sample],
        FILTER_AUDIT_FILE,
    )
    print(f"\n📝 {len(sample)} of {len(pool)} drops → {FILTER_AUDIT_FILE}")
    print('   Set each "verdict" to "good" (a page worth indexing) or "noise".')
    print("   Then: python history.py filter-recall")


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval. Used instead of the normal approximation because
    at n=30 with a small k the normal interval can extend below zero.
    """
    if n == 0:
        return 0.0, 0.0
    p, z2 = k / n, z * z
    denom = 1 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def filter_recall() -> None:
    """Score the labelled worksheet."""
    rows = [r for r in load_jsonl(FILTER_AUDIT_FILE) if r.get("verdict")]
    if not rows:
        raise SystemExit(f"No verdicts in {FILTER_AUDIT_FILE.name}. Label it first.")

    n = len(rows)
    bad_drops = sum(1 for r in rows if r["verdict"].lower().startswith("good"))
    population = rows[0].get("population", n)
    kept = len(load_jsonl(HISTORY_FILE))

    rate = bad_drops / n
    lo, hi = _wilson(bad_drops, n)
    lost = rate * population

    print(f"\n{'='*58}\n  FILTER RECALL ({n} labelled of {population} drops)\n{'='*58}")
    print(f"  Good pages wrongly dropped: {bad_drops}/{n} = {rate:.1%}")
    print(f"  95% Wilson interval:        [{lo:.1%}, {hi:.1%}]")
    print(f"  Extrapolated pages lost:    ~{lost:.0f}  (range {lo*population:.0f}–{hi*population:.0f})")
    if kept:
        print(f"\n  Recall ≈ {kept/(kept+lost):.1%}   ({kept} kept / {kept} + {lost:.0f} lost)")
        print(f"  ⚠ Assumes every kept URL was worth keeping — that is PRECISION,")
        print(f"    measured separately. This is an upper bound on recall.")
    by_reason = Counter(r["drop_reason"] for r in rows if r["verdict"].lower().startswith("good"))
    if by_reason:
        print(f"\n  Which rules over-fire:")
        for reason, count in by_reason.most_common():
            print(f"    {reason:20} {count}")
    print()


# ─── CLI ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    cmd = sys.argv[1] if len(sys.argv) > 1 else "extract"

    if cmd == "sample-dropped":
        sample_dropped(int(sys.argv[2]) if len(sys.argv) > 2 else 30)

    elif cmd == "filter-recall":
        filter_recall()

    elif cmd == "dry-run":
        raw = _query_history(HISTORY_DAYS)
        kept, counts = filter_history(raw)
        print(f"\n{'='*58}\n  FILTER DRY RUN\n{'='*58}")
        print(f"  {len(raw)} in → {len(kept)} kept ({len(kept)/max(len(raw), 1):.1%})")
        for reason, n in sorted(counts.items(), key=lambda x: -x[1]):
            print(f"    {reason:20} {n:>5}")
        domains = Counter(e["domain"] for e in kept)
        print(f"\n  Top surviving domains ({len(domains)} unique):")
        for d, n in domains.most_common(15):
            print(f"    {n:>4}  {d}")
        print(f"\n  Audit trail: {EXCLUDED_URLS_FILE}  (history file NOT written)")

    else:
        kept = extract_history()
        print(f"\n✅ {len(kept)} URLs → {HISTORY_FILE}")
        for e in kept[:5]:
            print(f"   [{e['visit_count']}x] {e['title'][:60]}")
