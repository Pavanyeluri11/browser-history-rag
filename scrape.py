"""Stage 2 — URLs → page text. The most fragile stage in the pipeline.

    python scrape.py

trafilatura, not BeautifulSoup: bs4 parses HTML, trafilatura decides which part
of it is the article and strips nav, ads, footers and cookie banners.

Each success is appended to scraped_pages.jsonl immediately, and every URL that
has already been tried (success OR failure) is skipped on re-run — so an
interrupted scrape resumes rather than restarts.

Failures are categorised because they need opposite treatment: a 403 wants a
logged-in browser, a timeout wants a retry, a short page wants dropping. The
PASS_2_REASONS below are the candidates for a future logged-in-browser pass
(e.g. Playwright with your real profile).
"""

# ⚠ config first: it runs truststore.inject_into_ssl(), which must precede
# requests/urllib3 building their SSL context. See config.py.
from config import (  # noqa: E402
    HISTORY_FILE,
    SCRAPED_FILE,
    SCRAPE_FAILURES_FILE,
    SCRAPE_TIMEOUT,
    SCRAPE_DELAY,
    MIN_CONTENT_LENGTH,
)

import time
import logging
from datetime import datetime, timezone

import requests
import trafilatura

from history import load_jsonl, append_jsonl

logger = logging.getLogger(__name__)

_HEADERS = {
    # Identify honestly. Some sites reject an empty User-Agent outright.
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "BrowserHistoryRAG/1.0 (personal-knowledge-base)"
    ),
    "Accept": "text/html,application/xhtml+xml",
}

_LOGIN_HINTS = ("login", "signin", "sign-in", "auth", "sso", "cas/")


class Fail:
    AUTH_REQUIRED = "auth_required"          # 401/403 → Pass 2 candidate
    NOT_FOUND = "not_found"                  # 404 → may be PRIVATE, see below
    REDIRECT_TO_LOGIN = "redirect_to_login"  # → Pass 2 candidate
    PARSE_ERROR = "parse_error"              # valid HTML, empty body → JS-rendered
    TIMEOUT = "timeout"
    CONNECTION_ERROR = "connection_error"
    HTTP_ERROR = "http_error"
    CONTENT_TOO_SHORT = "content_too_short"
    NON_HTML = "non_html"
    BUG = "bug"  # our code, not the page's fault — never launder into parse_error


# 404 is its own category because GitHub/GitLab/Bitbucket return 404, not 403,
# for private repos you aren't authenticated for — a 403 would confirm the repo
# exists. Lumping these into http_error hides real Pass 2 candidates.
PASS_2_REASONS = (
    Fail.AUTH_REQUIRED,
    Fail.NOT_FOUND,
    Fail.REDIRECT_TO_LOGIN,
    Fail.PARSE_ERROR,
)


def fetch_content(url: str) -> tuple[str | None, str | None, int | None]:
    """Returns (content, None, status) or (None, failure_reason, status).

    The status is returned alongside the reason because a reason alone is not
    diagnosable: "http_error" says nothing, "http_error 404" says the repo might
    be private. requests is used directly rather than trafilatura.fetch_url()
    for exactly that — access to the status, content-type and final URL.
    """
    try:
        r = requests.get(url, timeout=SCRAPE_TIMEOUT, headers=_HEADERS, allow_redirects=True)
        status = r.status_code

        if status in (401, 403):
            return None, Fail.AUTH_REQUIRED, status
        if status == 404:
            return None, Fail.NOT_FOUND, status
        if status >= 400:
            return None, Fail.HTTP_ERROR, status

        ctype = r.headers.get("Content-Type", "")
        if not any(t in ctype for t in ("text/html", "text/plain", "application/xhtml")):
            return None, Fail.NON_HTML, status

        # Which hint matched matters: if the ORIGINAL url already said "login",
        # landing on a login page is not a redirect, it's the requested page.
        matched = next((h for h in _LOGIN_HINTS if h in r.url.lower()), None)
        if matched and matched not in url.lower():
            return None, Fail.REDIRECT_TO_LOGIN, status

        content = trafilatura.extract(
            r.text,
            include_tables=True,   # technical pages carry data in tables
            include_links=False,   # hyperlink text is noise in an embedding
            favor_recall=True,
            output_format="txt",
        )
        if not content:
            return None, Fail.PARSE_ERROR, status
        if len(content) < MIN_CONTENT_LENGTH:
            return None, Fail.CONTENT_TOO_SHORT, status
        return content, None, status

    except requests.exceptions.Timeout:
        return None, Fail.TIMEOUT, None
    except requests.exceptions.ConnectionError:
        return None, Fail.CONNECTION_ERROR, None
    except requests.exceptions.RequestException:
        return None, Fail.HTTP_ERROR, None
    except Exception as e:
        # A bug in OUR code. Its own category with a traceback, so the failure
        # stats stay honest exactly where we need them to be.
        logger.error(f"BUG scraping {url}: {e}", exc_info=True)
        return None, Fail.BUG, None


def scrape_pages(history: list[dict] | None = None) -> dict:
    """Scrape every not-yet-attempted URL. Returns stats."""
    if history is None:
        history = load_jsonl(HISTORY_FILE)
        if not history:
            logger.error("No history found. Run history.py first.")
            return {"total": 0, "scraped": 0, "failed": 0, "skipped": 0, "by_reason": {}}

    done_ok = {e["url"] for e in load_jsonl(SCRAPED_FILE)}
    done_bad = {e["url"] for e in load_jsonl(SCRAPE_FAILURES_FILE)}
    todo = [h for h in history if h["url"] not in done_ok | done_bad]
    skipped = len(history) - len(todo)

    if not todo:
        logger.info(f"Nothing new — all {len(history)} URLs already attempted")
        return {
            "total": len(history), "scraped": len(done_ok),
            "failed": len(done_bad), "skipped": skipped, "by_reason": {},
        }

    logger.info(f"Scraping {len(todo)} new URLs ({skipped} already attempted)")
    stats = {"scraped": 0, "failed": 0, "by_reason": {}}

    for i, entry in enumerate(todo, 1):
        if i == 1 or i % 25 == 0:
            logger.info(f"  {i}/{len(todo)} — {stats['scraped']} ok, {stats['failed']} failed")

        content, reason, status = fetch_content(entry["url"])

        if content:
            append_jsonl(
                {
                    "url": entry["url"],
                    "title": entry["title"],
                    "domain": entry["domain"],
                    "visit_count": entry["visit_count"],
                    "last_visit_time": entry["last_visit_time"],
                    "content": content,
                    "word_count": len(content.split()),
                    "char_count": len(content),
                    "scraped_at": datetime.now(tz=timezone.utc).isoformat(),
                },
                SCRAPED_FILE,
            )
            stats["scraped"] += 1
        else:
            append_jsonl(
                {
                    "url": entry["url"],
                    "title": entry["title"],
                    "domain": entry["domain"],
                    "reason": reason,
                    "status_code": status,
                    "visit_count": entry["visit_count"],
                    "failed_at": datetime.now(tz=timezone.utc).isoformat(),
                },
                SCRAPE_FAILURES_FILE,
            )
            stats["failed"] += 1
            stats["by_reason"][reason] = stats["by_reason"].get(reason, 0) + 1

        if i < len(todo):
            time.sleep(SCRAPE_DELAY)  # be polite; also avoids 429s

    stats["total"] = len(history)
    stats["skipped"] = skipped
    stats["scraped"] += len(done_ok)
    return stats


if __name__ == "__main__":
    stats = scrape_pages()
    print(f"\n✅ {stats['scraped']} pages scraped, {stats['failed']} failed this run")
    for reason, n in sorted(stats["by_reason"].items(), key=lambda x: -x[1]):
        print(f"   {reason:20} {n}")
    pass_2 = sum(stats["by_reason"].get(r, 0) for r in PASS_2_REASONS)
    if pass_2:
        print(f"\n🔒 {pass_2} need a real browser — see {SCRAPE_FAILURES_FILE.name}")
