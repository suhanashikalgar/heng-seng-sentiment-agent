"""Financial news ingestion using Exa.com (`exa-py`) aligned to UTC and trading bars."""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional
from urllib.parse import urlparse

import pandas as pd
from exa_py import Exa

from src.config import AssetSpec, Settings
from src.ingestion.market_data import align_utc_to_trading_date, parse_timestamp_to_utc
from src.schemas import NewsArticle

logger = logging.getLogger(__name__)


class ExaNewsIngestor:
    """Fetches recent relevant financial news per asset using Exa.com."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = Exa(api_key=settings.exa_api_key)

    def fetch_asset_news(
        self,
        asset: AssetSpec,
        trading_dates: Optional[pd.DatetimeIndex] = None,
        num_results: int = 8,
        now_utc: Optional[datetime] = None,
    ) -> List[NewsArticle]:
        """Query Exa search_and_contents for the last N days of news on an asset."""
        ref_utc = now_utc or datetime.now(timezone.utc)
        start_utc = ref_utc - timedelta(days=self.settings.lookback_days)
        start_iso = start_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

        query = (
            f"{asset.name} {asset.local_name} ({asset.ticker}) stock earnings analyst outlook news"
        )
        logger.info("Querying Exa news for %s since %s", asset.ticker, start_iso)

        response = self.client.search(
            query=query,
            type="auto",
            num_results=num_results,
            start_published_date=start_iso,
            category="news",
            contents={
                "text": {"max_characters": 1500},
                "highlights": {"num_sentences": 3},
            },
        )

        articles: List[NewsArticle] = []
        seen_urls: set[str] = set()

        for res in getattr(response, "results", []):
            url = str(getattr(res, "url", "") or "")
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)

            title = str(getattr(res, "title", "") or "").strip()
            text = str(getattr(res, "text", "") or "").strip()
            highlights = list(getattr(res, "highlights", None) or [])
            pub_raw = getattr(res, "published_date", None)
            pub_utc = parse_timestamp_to_utc(pub_raw, source_tz_name="UTC", reference_utc=ref_utc)
            if pub_utc < start_utc:
                continue

            trading_date, _ = align_utc_to_trading_date(pub_utc, asset.exchange, trading_dates)
            domain = urlparse(url).netloc.replace("www.", "")
            aid = hashlib.sha256(f"{asset.ticker}|{url}".encode("utf-8")).hexdigest()[:16]

            articles.append(
                NewsArticle(
                    article_id=f"exa:{asset.ticker}:{aid}",
                    ticker=asset.ticker,
                    exchange=asset.exchange,
                    title=title or domain,
                    url=url,
                    published_utc=pub_utc,
                    trading_date=trading_date,
                    text=text,
                    highlights=highlights,
                    source_domain=domain,
                )
            )

        logger.info("Retrieved %d Exa news articles for %s", len(articles), asset.ticker)
        return articles

    def fetch_all(
        self,
        assets: List[AssetSpec],
        price_dates_by_ticker: Dict[str, pd.DatetimeIndex],
        num_results_per_asset: int = 8,
        now_utc: Optional[datetime] = None,
    ) -> List[NewsArticle]:
        """Fetch Exa news across all tracked assets."""
        all_articles: List[NewsArticle] = []
        for asset in assets:
            all_articles.extend(
                self.fetch_asset_news(
                    asset=asset,
                    trading_dates=price_dates_by_ticker.get(asset.ticker),
                    num_results=num_results_per_asset,
                    now_utc=now_utc,
                )
            )
        return all_articles
