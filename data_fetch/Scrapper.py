import asyncio
import json
import os
import random
import time
from datetime import datetime
from typing import Optional
from urllib.parse import parse_qs, quote_plus, urlparse

import ollama
import trafilatura
from bs4 import BeautifulSoup
from playwright.async_api import Browser, BrowserContext, Page, async_playwright

# ============================================================
# CONFIG
# ============================================================

company = 'tata power'

def fetch_symbol(company_name: str) -> str:
    with open(r'D:\Advanced AI Programming\Trade helper\INVEX AI\news_agent\share_name_to_symbol_mapping.json') as f:
        mapping = json.load(f)
    reverse = {}
    for sym, aliases in mapping.items():
        for alias in aliases:
            reverse[alias] = sym
    sym = reverse.get(company_name.lower())
    print(sym)
    return sym

symbol = fetch_symbol(company)

# Search
NEWS_QUERY_TEMPLATE: str = "live stock news in last 24 hours for {stock}"
NEWS_TOP_N: int = 10
NEWS_SEARCH_URL: str = "https://html.duckduckgo.com/html/?q={query}"

NEWS_BLOCKED_DOMAINS: set[str] = {
    "youtube.com", "youtu.be", "facebook.com", "twitter.com", "x.com",
    "instagram.com", "linkedin.com", "tiktok.com", "pinterest.com",
    "duckduckgo.com", "google.com", "bing.com", "wikipedia.org",
}

# Concurrency — async semaphore caps simultaneous scrapes
MAX_PARALLEL: int = 4

# Browser
HEADLESS: bool = True
VIEWPORT: dict = {"width": 1280, "height": 800}
LOCALE: str = "en-IN"
TIMEZONE: str = "Asia/Kolkata"
PROXY: Optional[dict] = None

# Navigation timeouts
PAGE_TIMEOUT_MS: int = 25_000
SEARCH_TIMEOUT_MS: int = 20_000

# Retry
MAX_RETRIES: int = 2
RETRY_DELAY: float = 1.0

# Storage
OUTPUT_DIR: str = "D:/Advanced AI Programming/Trade helper/INVEX AI/news_agent/storage/scrapper-storage"
track=1

# LLM (Ollama) — final screener pass only
OLLAMA_HOST: str = "http://localhost:11434"
LLM_MODEL: str = "qwen2.5:7b"
LLM_FINAL_SCREEN: bool = True
LLM_NUM_CTX: int = 32768
LLM_TEMPERATURE: float = 0.1
LLM_TIMEOUT_S: int = 90

USER_AGENTS: list[str] = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:124.0) Gecko/20100101 Firefox/124.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14.4; rv:124.0) Gecko/20100101 Firefox/124.0",
    "Mozilla/5.0 (X11; Linux x86_64; rv:124.0) Gecko/20100101 Firefox/124.0",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:123.0) Gecko/20100101 Firefox/123.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 13.6; rv:123.0) Gecko/20100101 Firefox/123.0",
]


# ============================================================
# UTILITIES
# ============================================================

def log(level: str, message: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] [{level.upper():5s}] {message}")


def pick_user_agent() -> str:
    return random.choice(USER_AGENTS)


def domain_of(url: str) -> str:
    try:
        host = urlparse(url).hostname or ""
        return host.lower().lstrip("www.")
    except Exception:
        return ""


def ensure_output_dir() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# BROWSER (async)
# ============================================================

async def create_context(browser: Browser) -> BrowserContext:
    opts: dict = {
        "user_agent": pick_user_agent(),
        "viewport": VIEWPORT,
        "locale": LOCALE,
        "timezone_id": TIMEZONE,
    }
    if PROXY:
        opts["proxy"] = PROXY
    return await browser.new_context(**opts)


# ============================================================
# DUCKDUCKGO SEARCH
# ============================================================

def _resolve_ddg_link(href: str) -> str:
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    if "duckduckgo.com" in (parsed.hostname or "") and parsed.path.startswith("/l/"):
        qs = parse_qs(parsed.query)
        if "uddg" in qs:
            return qs["uddg"][0]
    return href


async def fetch_news_urls(context: BrowserContext, query: str, n: int) -> list[str]:
    search_url = NEWS_SEARCH_URL.format(query=quote_plus(query))
    log("info", f"DDG search → {query!r}")

    page = await context.new_page()
    try:
        await page.goto(search_url, timeout=SEARCH_TIMEOUT_MS, wait_until="domcontentloaded")
        await page.wait_for_timeout(1000)
        html = await page.content()
    finally:
        try:
            await page.close()
        except Exception:
            pass

    soup = BeautifulSoup(html, "html.parser")
    raw_links: list[str] = []
    for a in soup.select("a.result__a"):
        href = a.get("href", "").strip()
        if href:
            raw_links.append(href)
    if not raw_links:
        for a in soup.select("h2 a, .result__title a"):
            href = a.get("href", "").strip()
            if href:
                raw_links.append(href)

    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in raw_links:
        url = _resolve_ddg_link(raw)
        if not url or not url.startswith("http"):
            continue
        if url in seen:
            continue
        d = domain_of(url)
        if any(d == bd or d.endswith("." + bd) for bd in NEWS_BLOCKED_DOMAINS):
            continue
        seen.add(url)
        cleaned.append(url)
        if len(cleaned) >= n:
            break

    log("info", f"Got {len(cleaned)} news URLs")
    for i, u in enumerate(cleaned, 1):
        log("info", f"  {i}. {u}")
    return cleaned


# ============================================================
# HEURISTIC EXTRACTION + CLEANING (no LLM)
# ============================================================

_BOILERPLATE_SUBSTRINGS: tuple[str, ...] = (
    "accept cookies", "accept all cookies", "cookie policy", "cookie settings",
    "sign in to continue", "sign in to your account", "create an account",
    "subscribe to our newsletter", "subscribe now", "follow us on",
    "skip to main content", "skip to content", "toggle navigation",
    "advertisement", "sponsored content", "sponsored by",
    "back to top", "share this article", "all rights reserved",
)


def _is_boilerplate_line(line: str) -> bool:
    low = line.lower().strip()
    if not low:
        return True
    if len(low) < 3:
        return True
    for phrase in _BOILERPLATE_SUBSTRINGS:
        if phrase in low:
            return True
    if not any(c.isalnum() for c in low):
        return True
    return False


def _heuristic_clean(text: str) -> str:
    out_lines: list[str] = []
    blank_streak = 0
    for line in text.splitlines():
        stripped = line.strip()
        if _is_boilerplate_line(stripped) and not stripped.startswith("#"):
            if not stripped:
                blank_streak += 1
                if blank_streak <= 1:
                    out_lines.append("")
            continue
        blank_streak = 0
        out_lines.append(line.rstrip())

    deduped: list[str] = []
    prev = None
    for line in out_lines:
        if line == prev and (line.strip() == "" or len(line) > 0):
            continue
        deduped.append(line)
        prev = line

    return "\n".join(deduped).strip()


def heuristic_extract(html: str) -> str:
    parts: list[str] = []

    try:
        extracted = trafilatura.extract(
            html,
            output_format="markdown",
            include_comments=True,
            include_tables=True,
            include_links=False,
            include_images=False,
            include_formatting=True,
            favor_recall=True,
            deduplicate=True,
        )
        if extracted and len(extracted.strip()) > 100:
            parts.append(extracted.strip())
    except Exception as exc:
        log("warn", f"trafilatura failed: {exc}")

    try:
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup.find_all(["script", "style", "noscript", "head",
                                  "meta", "link", "iframe", "nav", "footer", "aside"]):
            tag.decompose()

        bs4_blocks: list[str] = []
        for el in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6"]):
            text = el.get_text(separator=" ", strip=True)
            if text and len(text) < 200:
                level = int(el.name[1])
                bs4_blocks.append(f"{'#' * level} {text}")

        for dl in soup.find_all("dl"):
            for dt, dd in zip(dl.find_all("dt"), dl.find_all("dd")):
                k = dt.get_text(separator=" ", strip=True)
                v = dd.get_text(separator=" ", strip=True)
                if k and v:
                    bs4_blocks.append(f"- {k}: {v}")

        for tbl in soup.find_all("table"):
            for row in tbl.find_all("tr"):
                cells = [c.get_text(separator=" ", strip=True)
                         for c in row.find_all(["td", "th"])]
                cells = [c for c in cells if c]
                if cells:
                    bs4_blocks.append(" | ".join(cells))

        if bs4_blocks:
            parts.append("\n## Additional extracted data\n\n" +
                         "\n".join(bs4_blocks))
    except Exception as exc:
        log("warn", f"BS4 supplement failed: {exc}")

    combined = "\n\n".join(parts).strip()
    if not combined:
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup.find_all(["script", "style", "noscript"]):
            tag.decompose()
        combined = soup.get_text(separator="\n", strip=True)

    return _heuristic_clean(combined)


# ============================================================
# PER-PAGE SCRAPE (async, heuristic only)
# ============================================================

async def scrape_one(browser: Browser, url: str,
                     semaphore: asyncio.Semaphore) -> Optional[dict]:
    """Scrape one URL with its own short-lived context. Bounded by semaphore."""
    async with semaphore:
        for attempt in range(1, MAX_RETRIES + 1):
            context: Optional[BrowserContext] = None
            page: Optional[Page] = None
            try:
                log("info", f"[{attempt}/{MAX_RETRIES}] → {url}")
                context = await create_context(browser)
                page = await context.new_page()
                await page.goto(url, timeout=PAGE_TIMEOUT_MS, wait_until="domcontentloaded")
                await page.wait_for_timeout(800)
                html = await page.content()

                cleaned = heuristic_extract(html)
                if not cleaned or len(cleaned) < 200:
                    raise RuntimeError(f"too little content ({len(cleaned)} chars)")

                log("ok", f"  ✓ {url}  ({len(cleaned):,} chars)")
                return {"url": url, "content": cleaned}

            except Exception as exc:
                log("warn", f"  attempt {attempt} failed: {url} :: {str(exc)[:120]}")
                if attempt < MAX_RETRIES:
                    await asyncio.sleep(RETRY_DELAY)
            finally:
                try:
                    if page: await page.close()
                except Exception:
                    pass
                try:
                    if context: await context.close()
                except Exception:
                    pass

    log("error", f"  ✗ giving up: {url}")
    return None


async def scrape_parallel(browser: Browser, urls: list[str],
                          max_parallel: int) -> list[dict]:
    """Scrape urls concurrently with a semaphore cap. Returns successful results in original order."""
    log("info", f"Scraping {len(urls)} URL(s) with concurrency={max_parallel}")
    semaphore = asyncio.Semaphore(max_parallel)
    tasks = [scrape_one(browser, u, semaphore) for u in urls]
    raw_results = await asyncio.gather(*tasks, return_exceptions=True)

    results: list[dict] = []
    for r in raw_results:
        if isinstance(r, dict):
            results.append(r)
        elif isinstance(r, Exception):
            log("warn", f"  task exception: {r}")

    # Preserve original ranking
    order = {u: i for i, u in enumerate(urls)}
    results.sort(key=lambda r: order.get(r["url"], 999))
    return results


# ============================================================
# CONSOLIDATION
# ============================================================

def save_consolidated(stock: str, query: str, articles: list[dict],
                      suffix: str = "", track=track) -> str:
    name = f"news_{stock}_{track}{suffix}.txt"
    filepath = os.path.join(OUTPUT_DIR, name)

    parts: list[str] = [
        f"# Consolidated News for {stock}",
        f"# Query: {query}",
        f"# Scraped: {datetime.now().isoformat()}",
        f"# Articles: {len(articles)}",
        "=" * 60,
        "",
    ]
    for i, art in enumerate(articles, 1):
        parts += [
            "",
            "=" * 60,
            f"# Article {i}/{len(articles)}",
            f"# Source: {art['url']}",
            "=" * 60,
            "",
            art["content"],
            "",
        ]
    track+=1
    with open(filepath, "w", encoding="utf-8") as fh:
        fh.write("\n".join(parts))
    return filepath


# ============================================================
# OPTIONAL FINAL LLM SCREENER (sync — runs after browser is closed)
# ============================================================

_SCREENER_PROMPT = """You are a final-pass content screener. You receive a consolidated text file containing multiple scraped news articles about a stock. Your job is to clean it ONE LAST TIME for handoff to a downstream summarizer.

PHILOSOPHY: Light touch. The text is already heuristic-cleaned. You are the final screener, not an editor.

DO:
- Remove obvious leftover boilerplate the heuristic missed: residual ad lines, "trending now" widgets, "more from this author", "related stories" lists.
- Drop articles or sections that are clearly OFF-TOPIC (not about the stock or its sector).
- Keep article delimiters (=== Article N/M === blocks) intact so structure is preserved.

DO NOT:
- Summarize, paraphrase, or shorten the actual article text.
- Reorder articles.
- Remove numerical data, prices, dates, or analyst quotes.
- Add commentary or preamble.

Output ONLY the cleaned consolidated text, beginning directly with the original file header."""


def llm_final_screen(consolidated_text: str, topic: str) -> Optional[str]:
    try:
        client = ollama.Client(host=OLLAMA_HOST, timeout=LLM_TIMEOUT_S)
    except TypeError:
        client = ollama.Client(host=OLLAMA_HOST)

    user_msg = (
        f"TOPIC: {topic}\n\n"
        f"CONSOLIDATED TEXT:\n---\n{consolidated_text}\n---\n\n"
        f"Return the lightly-screened version now."
    )

    try:
        log("info", f"Final screener pass (model={LLM_MODEL}, timeout={LLM_TIMEOUT_S}s)")
        t0 = time.time()
        resp = client.chat(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": _SCREENER_PROMPT},
                {"role": "user",   "content": user_msg},
            ],
            options={"temperature": LLM_TEMPERATURE, "num_ctx": LLM_NUM_CTX},
        )
        dt = time.time() - t0
        out = resp["message"]["content"].strip()
        log("ok", f"Screener returned {len(out):,} chars in {dt:.1f}s")
        return out
    except Exception as exc:
        log("warn", f"Final screener failed (keeping heuristic file): {exc}")
        return None


# ============================================================
# PIPELINE (async)
# ============================================================

async def run_pipeline_async() -> tuple[str, int, int]:
    """Returns (final_path, num_articles, num_attempted)."""
    ensure_output_dir()
    query = NEWS_QUERY_TEMPLATE.format(stock=symbol)

    async with async_playwright() as pw:
        log("info", "Launching Firefox …")
        browser = await pw.firefox.launch(headless=HEADLESS)
        try:
            # ── Phase 1: search ──
            search_ctx = await create_context(browser)
            try:
                urls = await fetch_news_urls(search_ctx, query, NEWS_TOP_N)
            finally:
                await search_ctx.close()

            if not urls:
                log("error", "No news URLs found — aborting")
                return ("", 0, 0)

            # ── Phase 2: parallel scrape + heuristic clean ──
            t0 = time.time()
            articles = await scrape_parallel(browser, urls, MAX_PARALLEL)
            log("ok", f"Scrape phase done in {time.time()-t0:.1f}s — "
                      f"{len(articles)}/{len(urls)} succeeded")

            if not articles:
                log("error", "All scrapes failed — aborting")
                return ("", 0, len(urls))

            # ── Phase 3: consolidate (sync, fast) ──
            heuristic_path = save_consolidated(symbol, query, articles, suffix="_heuristic")
            log("ok", f"Heuristic file → {heuristic_path}")

            return (heuristic_path, len(articles), len(urls))
        finally:
            await browser.close()
            log("info", "Browser closed")


def run_pipeline() -> None:
    overall_t0 = time.time()
    topic = f"{company.upper()} ({symbol}) — Indian listed company, stock, financials, news."

    # Run the async portion (browser work)
    heuristic_path, n_articles, n_attempted = asyncio.run(run_pipeline_async())

    if not heuristic_path:
        return

    # ── Phase 4: optional final screener (sync, after browser closed) ──
    final_path = heuristic_path
    if LLM_FINAL_SCREEN:
        with open(heuristic_path, "r", encoding="utf-8") as fh:
            consolidated_text = fh.read()
        screened = llm_final_screen(consolidated_text, topic)
        if screened:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            screened_path = os.path.join(OUTPUT_DIR, f"news_{symbol}_{timestamp}_screened.txt")
            with open(screened_path, "w", encoding="utf-8") as fh:
                fh.write(screened + "\n")
            log("ok", f"Screened file → {screened_path}")
            final_path = screened_path

    total = time.time() - overall_t0
    print("\n" + "=" * 60)
    print(f"  Pipeline complete in {total:.1f}s")
    print(f"  Articles : {n_articles}/{n_attempted}")
    print(f"  Final    : {final_path}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    run_pipeline()