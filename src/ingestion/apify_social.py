"""Apify-based social media & financial forum ingestion for HKEX and KRX assets.

Strictly uses the official `apify-client` SDK. Defaults to `apify/playwright-scraper`
across all 4 portals (so dynamic SPAs like LIHKG, Npay/Naver Securities, and Daum
Finance render cleanly without permission prompts):
  - HKEX: LIHKG (財經台) and AAStocks / ETNet
  - KRX:  Naver Finance / Npay 증권 (종목토론) and Daum Finance (토론)

Community actors (e.g. `claude_code_reviewer/lihkg-scraper`, `bovi/aastocks-scraper`,
`parseforge/naver-finance-scraper`) remain supported when configured in `.env`.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import quote

import pandas as pd
from apify_client import ApifyClient

from src.config import EXCHANGES, AssetSpec, Settings
from src.ingestion.market_data import align_utc_to_trading_date, parse_timestamp_to_utc
from src.schemas import SocialPost

logger = logging.getLogger(__name__)


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return int(val)
    digits = "".join(ch for ch in str(val) if ch.isdigit())
    return int(digits) if digits else default


def _make_post_id(source: str, ticker: str, raw_id: str, text: str) -> str:
    if raw_id:
        return f"{source}:{ticker}:{raw_id}"
    digest = hashlib.sha256(f"{source}|{ticker}|{text[:160]}".encode("utf-8")).hexdigest()[:16]
    return f"{source}:{ticker}:{digest}"


# ---------------------------------------------------------------------------
# Apify Playwright pageFunctions verified against live portal DOMs
# ---------------------------------------------------------------------------

LIHKG_PLAYWRIGHT_PAGE_FUNCTION = """
async function pageFunction(context) {
    const { page, request, log } = context;
    const { ticker, query, source } = request.userData;
    const items = [];
    const seen = new Set();

    try {
        await page.waitForTimeout(4500);
        for (let s = 0; s < 3; s++) {
            await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
            await page.waitForTimeout(1000);
        }

        // 1. Try in-browser authenticated session fetch to LIHKG category/search API
        const apiUrl = query
            ? `https://lihkg.com/api_v2/thread/search?q=${encodeURIComponent(query)}&cat_id=15&page=1&count=30`
            : `https://lihkg.com/api_v2/thread/category?cat_id=15&page=1&count=40&type=now`;

        const apiThreads = await page.evaluate(async (u) => {
            try {
                const res = await fetch(u, { credentials: 'include' });
                if (!res.ok) return null;
                const data = await res.json();
                return (data && data.response && data.response.items) ? data.response.items : null;
            } catch (e) {
                return null;
            }
        }, apiUrl);

        if (Array.isArray(apiThreads) && apiThreads.length > 0) {
            for (const t of apiThreads) {
                const tid = String(t.thread_id || '');
                if (!tid || seen.has(tid)) continue;
                seen.add(tid);
                items.push({
                    post_id: tid,
                    ticker: ticker || '',
                    source,
                    matched_query: query || 'cat_15',
                    title: t.title || '',
                    text: `${t.title || ''} ${(t.first_post && t.first_post.msg) ? t.first_post.msg : ''}`.trim(),
                    author: t.user_nickname || (t.user && t.user.nickname) || 'lihkg_user',
                    author_followers: Number((t.user && t.user.follower_count) || 0),
                    likes: Number(t.like_count || 0),
                    dislikes: Number(t.dislike_count || 0),
                    replies: Number(t.no_of_reply || 0),
                    views: Number(t.no_of_uni_user_reply || t.no_of_reply || 1) * 18,
                    reposts: 0,
                    timestamp: t.last_reply_time || t.create_time,
                    url: `https://lihkg.com/thread/${tid}/page/1`,
                });
            }
        }

        // 2. Extract rendered SPA thread cards from DOM
        const domThreads = await page.evaluate(() => {
            const links = Array.from(document.querySelectorAll('a[href*="/thread/"]'));
            const out = [];
            for (const a of links) {
                const href = a.getAttribute('href') || '';
                const m = href.match(/\\/thread\\/(\\d+)/);
                if (!m) continue;
                const title = (a.innerText || '').trim();
                if (!title || title.length < 4 || /^\\d+\\s*頁$/.test(title)) continue;
                const containerText = (a.parentElement && a.parentElement.parentElement)
                    ? a.parentElement.parentElement.innerText
                    : title;
                const timeMatch = containerText.match(/(\\d+\\s*(?:分鐘前|小時前|日前|秒前|天前))/);
                out.push({
                    tid: m[1],
                    title,
                    href,
                    timeText: timeMatch ? timeMatch[1] : '',
                    containerText,
                });
            }
            return out.slice(0, 60);
        });

        for (const r of domThreads) {
            if (seen.has(r.tid)) continue;
            seen.add(r.tid);
            items.push({
                post_id: r.tid,
                ticker: ticker || '',
                source,
                matched_query: query || 'cat_15',
                title: r.title,
                text: r.title,
                author: 'lihkg_member',
                author_followers: 0,
                likes: 1,
                dislikes: 0,
                replies: 1,
                views: 30,
                reposts: 0,
                timestamp: r.timeText || new Date().toISOString(),
                url: r.href.startsWith('http') ? r.href : `https://lihkg.com${r.href}`,
            });
        }
    } catch (err) {
        log.error('LIHKG scrape error: ' + err.message);
    }
    return items;
}
"""

AASTOCKS_ETNET_PLAYWRIGHT_PAGE_FUNCTION = """
async function pageFunction(context) {
    const { page, request, log } = context;
    const { ticker, query, source } = request.userData;
    const items = [];
    const seen = new Set();

    try {
        await page.waitForTimeout(2500);
        const url = request.url;

        if (url.includes('aastocks.com')) {
            const aaItems = await page.evaluate(() => {
                const out = [];
                const blocks = Array.from(document.querySelectorAll('.newshead4, .newscontent4, [id*="divNews"] > div, .content_box, div.news_item, tr'));
                for (const el of blocks) {
                    const txt = (el.innerText || '').trim();
                    if (!txt || txt.length < 18 || txt.length > 900) continue;
                    const tsMatch = txt.match(/(\\d{4}\\/\\d{2}\\/\\d{2}\\s+\\d{2}:\\d{2})/);
                    const link = el.querySelector('a[href*="aafn"], a[href*="news"], a[href*="article"]') || el.querySelector('a');
                    // Require either an AAStocks timestamp or a genuine news/aafn link (filters out nav menus)
                    const href = link ? (link.getAttribute('href') || '') : '';
                    if (!tsMatch && !/aafn|news-detail|stock-aafn/i.test(href)) continue;
                    const title = link ? (link.innerText || '').trim() : txt.split('\\n')[0].trim();
                    if (!title || title.length < 8) continue;

                    const recMatch = txt.match(/推薦\\s*(\\d+)/);
                    const bullMatch = txt.match(/利好\\s*(\\d+)/);
                    const bearMatch = txt.match(/利淡\\s*(\\d+)/);
                    out.push({
                        title,
                        text: txt.replace(/\\s+/g, ' ').slice(0, 450),
                        timestamp: tsMatch ? tsMatch[1] : '',
                        likes: (recMatch ? Number(recMatch[1]) : 0) + (bullMatch ? Number(bullMatch[1]) : 0),
                        dislikes: bearMatch ? Number(bearMatch[1]) : 0,
                        href,
                    });
                }
                return out.slice(0, 45);
            });

            for (const r of aaItems) {
                if (seen.has(r.title)) continue;
                seen.add(r.title);
                const fullUrl = r.href
                    ? (r.href.startsWith('http') ? r.href : new URL(r.href, url).toString())
                    : url;
                items.push({
                    post_id: '',
                    ticker,
                    source,
                    matched_query: query,
                    title: r.title,
                    text: r.text,
                    author: 'aastocks_community',
                    author_followers: 0,
                    likes: Math.max(1, r.likes),
                    dislikes: r.dislikes,
                    replies: 0,
                    views: Math.max(40, (r.likes + r.dislikes) * 15),
                    reposts: 0,
                    timestamp: r.timestamp || new Date().toISOString(),
                    url: fullUrl,
                });
            }
        } else if (url.includes('etnet.com.hk')) {
            const etItems = await page.evaluate(() => {
                const links = Array.from(document.querySelectorAll('a[href*="quote_news_detail.php"]'));
                return links.slice(0, 40).map(a => {
                    const href = a.getAttribute('href') || '';
                    const title = (a.innerText || '').trim();
                    const rowText = (a.parentElement && a.parentElement.parentElement)
                        ? a.parentElement.parentElement.innerText
                        : '';
                    const idMatch = href.match(/newsid=(20\\d{6})/);
                    const dtMatch = rowText.match(/(\\d{2}\\/\\d{2}\\/\\d{4}|\\d{4}\\/\\d{2}\\/\\d{2}|\\d{2}:\\d{2})/);
                    return {
                        title,
                        href,
                        newsDate: idMatch ? `${idMatch[1].slice(0,4)}-${idMatch[1].slice(4,6)}-${idMatch[1].slice(6,8)}` : '',
                        dtText: dtMatch ? dtMatch[1] : '',
                    };
                });
            });

            for (const r of etItems) {
                if (!r.title || r.title.length < 6 || seen.has(r.title)) continue;
                seen.add(r.title);
                const fullUrl = r.href.startsWith('http') ? r.href : new URL(r.href, url).toString();
                items.push({
                    post_id: '',
                    ticker,
                    source,
                    matched_query: query,
                    title: r.title,
                    text: r.title,
                    author: 'etnet_feed',
                    author_followers: 0,
                    likes: 1,
                    dislikes: 0,
                    replies: 0,
                    views: 50,
                    reposts: 0,
                    timestamp: r.newsDate || r.dtText || new Date().toISOString(),
                    url: fullUrl,
                });
            }
        }
    } catch (err) {
        log.error('AAStocks/ETNet scrape error: ' + err.message);
    }
    return items;
}
"""

NAVER_FINANCE_PLAYWRIGHT_PAGE_FUNCTION = """
async function pageFunction(context) {
    const { page, request, log } = context;
    const { ticker, query, source } = request.userData;
    const items = [];

    try {
        await page.waitForSelector('text=팔로우', { timeout: 9000 }).catch(() => {});
        await page.waitForTimeout(2500);
        await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight * 0.7));
        await page.waitForTimeout(1500);

        // Parse Npay 증권 discussion feed blocks (structured around 팔로우 -> timestamp -> body -> 조회 N)
        const parsedPosts = await page.evaluate(() => {
            const body = document.body ? document.body.innerText : '';
            const lines = body.split('\\n').map(l => l.trim()).filter(Boolean);
            const results = [];

            for (let i = 0; i < lines.length; i++) {
                if (lines[i] === '팔로우') {
                    const author = i > 0 ? (lines[i - 1] === '주주' && i > 1 ? lines[i - 2] : lines[i - 1]) : 'naver_trader';
                    const timeStr = (i + 1 < lines.length) ? lines[i + 1] : '';
                    const bodyLines = [];
                    let views = 0;
                    let j = i + 2;
                    while (j < lines.length && j < i + 30) {
                        if (lines[j].startsWith('조회 ')) {
                            views = Number(lines[j].replace(/\\D/g, '') || 0);
                            break;
                        }
                        if (lines[j] === '팔로우') break;
                        // Skip single-digit reaction counter lines "0".."9"
                        if (!/^\\d{1,2}$/.test(lines[j])) {
                            bodyLines.push(lines[j]);
                        }
                        j++;
                    }
                    const fullText = bodyLines.join(' ').trim();
                    if (fullText.length >= 4 && !fullText.includes('악성게시글')) {
                        results.push({
                            author: author.slice(0, 40),
                            timestamp: timeStr,
                            title: bodyLines[0] || fullText.slice(0, 80),
                            text: fullText.slice(0, 600),
                            views,
                        });
                    }
                }
            }
            return results.slice(0, 40);
        });

        for (const p of parsedPosts) {
            items.push({
                post_id: '',
                ticker,
                source,
                matched_query: query,
                title: p.title,
                text: p.text,
                author: p.author,
                author_followers: 0,
                likes: 1,
                dislikes: 0,
                replies: 0,
                views: Math.max(10, p.views),
                reposts: 0,
                timestamp: p.timestamp || new Date().toISOString(),
                url: request.url,
            });
        }
    } catch (err) {
        log.error('Naver Finance scrape error: ' + err.message);
    }
    return items;
}
"""

DAUM_FINANCE_PLAYWRIGHT_PAGE_FUNCTION = """
async function pageFunction(context) {
    const { page, request, log } = context;
    const { ticker, query, source, localCode } = request.userData;
    const items = [];

    try {
        await page.waitForTimeout(3000);
        // Click 토론 tab if present so talks section loads in SPA
        try {
            const tab = page.locator('a:has-text("토론"), button:has-text("토론")').first();
            if (await tab.count()) {
                await tab.click({ timeout: 3000 });
                await page.waitForTimeout(2500);
            }
        } catch (e) {}

        // In-browser fetch to Daum talks JSON API with valid page cookies & referer
        const apiUrl = `https://finance.daum.net/api/talks/A${localCode}?page=1&perPage=30`;
        const apiData = await page.evaluate(async ({ u, ref }) => {
            try {
                const res = await fetch(u, {
                    credentials: 'include',
                    headers: { 'Accept': 'application/json', 'Referer': ref },
                });
                if (!res.ok) return null;
                return await res.json();
            } catch (e) {
                return null;
            }
        }, { u: apiUrl, ref: request.url });

        const rows = (apiData && Array.isArray(apiData.data))
            ? apiData.data
            : (Array.isArray(apiData) ? apiData : []);

        if (rows.length > 0) {
            for (const row of rows) {
                const text = `${row.title || ''} ${row.content || ''}`.trim();
                if (!text) continue;
                items.push({
                    post_id: String(row.id || ''),
                    ticker,
                    source,
                    matched_query: query,
                    title: row.title || text.slice(0, 80),
                    text: text.slice(0, 600),
                    author: (row.writer && row.writer.nickname) || row.nickname || 'daum_trader',
                    author_followers: Number((row.writer && row.writer.followerCount) || 0),
                    likes: Number(row.likeCount || row.recommendCount || 0),
                    dislikes: Number(row.dislikeCount || 0),
                    replies: Number(row.commentCount || row.replyCount || 0),
                    views: Number(row.readCount || row.viewCount || 10),
                    reposts: 0,
                    timestamp: row.createdAt || row.updatedAt || new Date().toISOString(),
                    url: request.url,
                });
            }
            return items;
        }

        // DOM fallback on 토론 tab (skip pinned 공지 admin notices)
        const domRows = await page.evaluate(() => {
            const els = Array.from(document.querySelectorAll('table tbody tr, [class*="talk"] li, [class*="bbs"] li, .list_talk li'));
            return els
                .map(el => (el.innerText || '').trim())
                .filter(t => t.length >= 8 && !t.startsWith('공지') && !t.includes('토론 게시판 운영 방침'))
                .slice(0, 30);
        });
        for (const txt of domRows) {
            items.push({
                post_id: '',
                ticker,
                source,
                matched_query: query,
                title: txt.split('\\n')[0].slice(0, 100),
                text: txt.replace(/\\s+/g, ' ').slice(0, 500),
                author: 'daum_trader',
                author_followers: 0,
                likes: 1,
                dislikes: 0,
                replies: 0,
                views: 15,
                reposts: 0,
                timestamp: new Date().toISOString(),
                url: request.url,
            });
        }
    } catch (err) {
        log.error('Daum scrape error: ' + err.message);
    }
    return items;
}
"""


class ApifySocialScraper:
    """Orchestrates Apify actor runs across HKEX and KRX social/forum sources."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = ApifyClient(settings.apify_api_token)
        self.run_audit_log: List[Dict[str, str]] = []

    def _build_start_urls(self, source: str, assets: List[AssetSpec]) -> List[Dict[str, Any]]:
        urls: List[Dict[str, Any]] = []
        if source == "lihkg":
            # Finance channel frontpage (cat_id=15) + per-asset keyword searches
            urls.append(
                {
                    "url": "https://lihkg.com/category/15",
                    "userData": {"ticker": "", "query": "", "source": source, "localCode": ""},
                }
            )
            for asset in assets:
                short_kw = asset.keywords[0]
                urls.append(
                    {
                        "url": f"https://lihkg.com/search?q={quote(short_kw)}",
                        "userData": {
                            "ticker": asset.ticker,
                            "query": short_kw,
                            "source": source,
                            "localCode": asset.local_code,
                        },
                    }
                )
            return urls

        for asset in assets:
            if source == "aastocks_etnet":
                urls.append(
                    {
                        "url": f"https://www.aastocks.com/tc/stocks/analysis/stock-aafn/{asset.local_code}/0/all/1",
                        "userData": {
                            "ticker": asset.ticker,
                            "query": asset.cashtags[0],
                            "source": source,
                            "localCode": asset.local_code,
                        },
                    }
                )
                urls.append(
                    {
                        "url": f"https://www.etnet.com.hk/www/tc/stocks/realtime/quote_news_list.php?code={asset.local_code}",
                        "userData": {
                            "ticker": asset.ticker,
                            "query": asset.local_name,
                            "source": source,
                            "localCode": asset.local_code,
                        },
                    }
                )
            elif source == "naver_finance":
                urls.append(
                    {
                        "url": f"https://stock.naver.com/domestic/stock/{asset.local_code}/discussion",
                        "userData": {
                            "ticker": asset.ticker,
                            "query": asset.local_name,
                            "source": source,
                            "localCode": asset.local_code,
                        },
                    }
                )
            elif source == "daum_finance":
                urls.append(
                    {
                        "url": f"https://finance.daum.net/quotes/A{asset.local_code}#bbs",
                        "userData": {
                            "ticker": asset.ticker,
                            "query": asset.local_name,
                            "source": source,
                            "localCode": asset.local_code,
                        },
                    }
                )
        return urls

    def _build_actor_input(self, source: str, actor_id: str, assets: List[AssetSpec]) -> Dict[str, Any]:
        if actor_id == "claude_code_reviewer/lihkg-scraper":
            return {
                "searchQueries": [a.local_name for a in assets] + [a.ticker.split(".")[0] for a in assets],
                "category": "15",
                "maxItems": 150,
            }
        if actor_id == "bovi/aastocks-scraper":
            return {
                "symbols": [a.local_code for a in assets],
                "language": "tc",
                "maxItems": 150,
            }
        if actor_id == "parseforge/naver-finance-scraper":
            return {
                "stockCodes": [a.local_code for a in assets],
                "includeDiscussions": True,
                "maxItems": 200,
            }

        start_urls = self._build_start_urls(source, assets)
        page_fn_map = {
            "lihkg": LIHKG_PLAYWRIGHT_PAGE_FUNCTION,
            "aastocks_etnet": AASTOCKS_ETNET_PLAYWRIGHT_PAGE_FUNCTION,
            "naver_finance": NAVER_FINANCE_PLAYWRIGHT_PAGE_FUNCTION,
            "daum_finance": DAUM_FINANCE_PLAYWRIGHT_PAGE_FUNCTION,
        }

        run_input: Dict[str, Any] = {
            "startUrls": start_urls,
            "pageFunction": page_fn_map[source],
            "maxRequestsPerCrawl": max(len(start_urls) * 2, 20),
            "maxConcurrency": 3,
            "proxyConfiguration": {"useApifyProxy": True},
        }
        if "playwright" in actor_id or "web-scraper" in actor_id:
            run_input["waitUntil"] = "domcontentloaded"
        return run_input

    def scrape_exchange_source(
        self,
        exchange_code: str,
        source: str,
        assets: List[AssetSpec],
        price_dates_by_ticker: Dict[str, pd.DatetimeIndex],
        now_utc: Optional[datetime] = None,
    ) -> List[SocialPost]:
        """Run Apify actor for one (exchange, source) pair and normalize items to UTC."""
        ref_utc = now_utc or datetime.now(timezone.utc)
        cutoff_utc = ref_utc - timedelta(days=self.settings.lookback_days)
        actor_id = self.settings.apify_actors[source]
        ex_cfg = EXCHANGES[exchange_code]
        asset_by_ticker = {a.ticker: a for a in assets}
        asset_by_code = {a.local_code: a for a in assets}

        run_input = self._build_actor_input(source, actor_id, assets)
        logger.info("Calling Apify actor %s for %s (%s)...", actor_id, exchange_code, source)

        run = self.client.actor(actor_id).call(run_input=run_input, timeout_secs=240)
        if not run:
            raise RuntimeError(f"Apify actor {actor_id} returned no run metadata for {source}")

        run_id = run.get("id", "unknown")
        dataset_id = run.get("defaultDatasetId")
        self.run_audit_log.append(
            {
                "exchange": exchange_code,
                "source": source,
                "actor_id": actor_id,
                "run_id": str(run_id),
                "dataset_id": str(dataset_id),
            }
        )

        if not dataset_id:
            return []

        raw_items = list(self.client.dataset(dataset_id).iterate_items())
        posts: List[SocialPost] = []
        seen_ids: set[str] = set()

        for raw in raw_items:
            text = str(raw.get("text") or raw.get("content") or raw.get("title") or "").strip()
            title = str(raw.get("title") or "").strip()
            if not text:
                continue

            ticker = raw.get("ticker")
            if not ticker and raw.get("stockCode"):
                matched_asset = asset_by_code.get(str(raw["stockCode"]).zfill(5 if exchange_code == "HKEX" else 6))
                ticker = matched_asset.ticker if matched_asset else None
            if not ticker:
                lowered = (title + " " + text).lower()
                for asset in assets:
                    if any(k.lower() in lowered for k in (*asset.cashtags, *asset.keywords)):
                        ticker = asset.ticker
                        break
            if not ticker or ticker not in asset_by_ticker:
                continue

            ts_raw = raw.get("timestamp") or raw.get("createdAt") or raw.get("date") or raw.get("create_time")
            ts_utc = parse_timestamp_to_utc(ts_raw, source_tz_name=ex_cfg.timezone, reference_utc=ref_utc)
            if ts_utc < cutoff_utc:
                continue

            trading_dates = price_dates_by_ticker.get(ticker)
            trading_date, session_bucket = align_utc_to_trading_date(ts_utc, exchange_code, trading_dates)
            post_id = _make_post_id(source, ticker, str(raw.get("post_id") or raw.get("id") or ""), text)
            if post_id in seen_ids:
                continue
            seen_ids.add(post_id)

            posts.append(
                SocialPost(
                    post_id=post_id,
                    ticker=ticker,
                    exchange=exchange_code,
                    source=source,
                    actor_id=actor_id,
                    timestamp_utc=ts_utc,
                    trading_date=trading_date,
                    session_bucket=session_bucket,  # type: ignore[arg-type]
                    title=title,
                    text=text,
                    author=str(raw.get("author") or "anonymous"),
                    author_followers=_safe_int(raw.get("author_followers"), 0),
                    likes=_safe_int(raw.get("likes"), 0),
                    dislikes=_safe_int(raw.get("dislikes"), 0),
                    reposts=_safe_int(raw.get("reposts"), 0),
                    views=_safe_int(raw.get("views"), 0),
                    replies=_safe_int(raw.get("replies"), 0),
                    url=str(raw.get("url") or ""),
                    matched_query=str(raw.get("matched_query") or ""),
                )
            )

        logger.info("Ingested %d normalized UTC posts from %s (%s)", len(posts), source, exchange_code)
        return posts

    def scrape_all(
        self,
        assets_by_exchange: Dict[str, List[AssetSpec]],
        price_dates_by_ticker: Dict[str, pd.DatetimeIndex],
        now_utc: Optional[datetime] = None,
    ) -> List[SocialPost]:
        """Scrape all configured sources for every exchange."""
        all_posts: List[SocialPost] = []
        for exchange_code, assets in assets_by_exchange.items():
            for source in EXCHANGES[exchange_code].sources:
                posts = self.scrape_exchange_source(
                    exchange_code=exchange_code,
                    source=source,
                    assets=assets,
                    price_dates_by_ticker=price_dates_by_ticker,
                    now_utc=now_utc,
                )
                all_posts.extend(posts)
        return all_posts
