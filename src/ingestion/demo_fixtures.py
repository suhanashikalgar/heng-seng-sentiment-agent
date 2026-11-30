"""Synthetic multi-lingual fixtures strictly for `main.py demo` and unit testing.

Live runs (`main.py run`) never import or call this module; they strictly execute
Apify actors and Exa search_and_contents.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Dict, List

import numpy as np
import pandas as pd

from src.config import ASSETS, EXCHANGES, AssetSpec
from src.ingestion.market_data import align_utc_to_trading_date
from src.schemas import NewsArticle, SocialPost

_HK_BULLISH_TEMPLATES = [
    "{local_name} 業績勝預期，大行上調目標價，今次真係爆升 🚀 看好",
    "{ticker} 成交量放大突破阻力位，北水狂買，加倉長揸！",
    "{local_name} 估值仍然偏低，基本面強勁，準備開車突破",
]
_HK_BEARISH_TEMPLATES = [
    "{local_name} 仲跌緊，蟹貨太多要止蝕離場，好淡爭持",
    "{ticker} 業績指引偏弱，小心回調插水，短期睇淡",
]
_HK_NEUTRAL_TEMPLATES = [
    "{local_name} 今日橫盤整固，等業績公布再睇方向",
]

_KR_BULLISH_TEMPLATES = [
    "{local_name} 외국인 기관 쌍끌이 매수! 떡상 가즈아 목표가 상향 🚀",
    "{ticker} 실적 서프라이즈 기대감에 반등 시작, 지금이 매수 타이밍",
    "{local_name} 거래량 터지면서 돌파 중, 불장 온다 강력 매수",
]
_KR_BEARISH_TEMPLATES = [
    "{local_name} 또 물렸다... 공매도 너무 심하네 손절 고민 중 떡락",
    "{ticker} 업황 둔화 우려로 하락 압력, 당분간 관망",
]
_KR_NEUTRAL_TEMPLATES = [
    "{local_name} 박스권 횡보 중, 다음 주 실적 발표 대기",
]


def generate_synthetic_ohlcv(asset: AssetSpec, days: int = 120, seed: int = 42) -> pd.DataFrame:
    """Create deterministic daily OHLCV bars for offline environments where yfinance is unavailable."""
    rng = np.random.default_rng(abs(hash(asset.ticker)) % 100_000 + seed)
    base_price = 400.0 if asset.exchange == "HKEX" else 72000.0
    if asset.ticker == "0005.HK":
        base_price = 72.0
    elif asset.ticker == "9988.HK":
        base_price = 92.0
    elif asset.ticker == "3690.HK":
        base_price = 165.0
    elif asset.ticker == "1211.HK":
        base_price = 275.0
    elif asset.ticker == "000660.KS":
        base_price = 185000.0
    elif asset.ticker == "035420.KS":
        base_price = 195000.0
    elif asset.ticker == "005380.KS":
        base_price = 235000.0
    elif asset.ticker == "373220.KS":
        base_price = 390000.0

    end_date = datetime.now(timezone.utc).date()
    dates = pd.bdate_range(end=end_date, periods=days)
    returns = rng.normal(loc=0.0008, scale=0.018, size=len(dates))
    closes = base_price * np.cumprod(1.0 + returns)
    opens = np.roll(closes, 1) * (1.0 + rng.normal(0, 0.004, size=len(dates)))
    opens[0] = base_price
    highs = np.maximum(opens, closes) * (1.0 + np.abs(rng.normal(0.006, 0.004, size=len(dates))))
    lows = np.minimum(opens, closes) * (1.0 - np.abs(rng.normal(0.006, 0.004, size=len(dates))))
    vols = rng.integers(2_000_000, 18_000_000, size=len(dates)).astype(float)

    return pd.DataFrame(
        {
            "trading_date": [d.strftime("%Y-%m-%d") for d in dates],
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
        }
    )


def generate_demo_social_and_news(
    price_frames: Dict[str, pd.DataFrame],
    lookback_days: int = 10,
    now_utc: datetime | None = None,
) -> tuple[List[SocialPost], List[NewsArticle]]:
    """Generate realistic multi-source social posts & Exa-shaped news aligned to price regimes."""
    ref = now_utc or datetime.now(timezone.utc)
    posts: List[SocialPost] = []
    articles: List[NewsArticle] = []

    for idx, asset in enumerate(ASSETS):
        df = price_frames[asset.ticker]
        trading_dates = pd.to_datetime(df["trading_date"])
        rng = np.random.default_rng(1000 + idx)
        sources = EXCHANGES[asset.exchange].sources

        # Bias sentiment slightly by asset so leaderboards show distinct bullish/bearish rankings
        bull_prob = 0.72 if idx % 3 == 0 else (0.35 if idx % 3 == 1 else 0.55)

        for day_offset in range(lookback_days):
            day_dt = ref - timedelta(days=day_offset)
            # Determine actual recent return around that day to create realistic correlation
            ret_hint = float(df["close"].pct_change().iloc[-max(1, min(len(df) - 1, day_offset + 1))])
            adj_bull_prob = float(np.clip(bull_prob + ret_hint * 6.0, 0.15, 0.88))

            for src in sources:
                n_posts = int(rng.integers(3, 7))
                for p_i in range(n_posts):
                    ts_utc = day_dt - timedelta(hours=int(rng.integers(0, 18)), minutes=int(rng.integers(0, 59)))
                    td, bucket = align_utc_to_trading_date(ts_utc, asset.exchange, trading_dates)
                    roll = rng.random()
                    if asset.exchange == "HKEX":
                        if roll < adj_bull_prob:
                            tmpl = str(rng.choice(_HK_BULLISH_TEMPLATES))
                        elif roll < adj_bull_prob + 0.22:
                            tmpl = str(rng.choice(_HK_BEARISH_TEMPLATES))
                        else:
                            tmpl = str(rng.choice(_HK_NEUTRAL_TEMPLATES))
                    else:
                        if roll < adj_bull_prob:
                            tmpl = str(rng.choice(_KR_BULLISH_TEMPLATES))
                        elif roll < adj_bull_prob + 0.22:
                            tmpl = str(rng.choice(_KR_BEARISH_TEMPLATES))
                        else:
                            tmpl = str(rng.choice(_KR_NEUTRAL_TEMPLATES))

                    txt = tmpl.format(local_name=asset.local_name, ticker=asset.ticker)
                    posts.append(
                        SocialPost(
                            post_id=f"demo:{src}:{asset.ticker}:{day_offset}:{p_i}",
                            ticker=asset.ticker,
                            exchange=asset.exchange,
                            source=src,
                            actor_id=f"demo/{src}",
                            timestamp_utc=ts_utc,
                            trading_date=td,
                            session_bucket=bucket,  # type: ignore[arg-type]
                            title=txt[:60],
                            text=txt,
                            author=f"trader_{idx}_{p_i}",
                            author_followers=int(rng.integers(20, 4500)),
                            likes=int(rng.integers(1, 85)),
                            dislikes=int(rng.integers(0, 12)),
                            reposts=int(rng.integers(0, 15)),
                            views=int(rng.integers(80, 4200)),
                            replies=int(rng.integers(0, 28)),
                            url=f"https://example.com/{src}/{asset.local_code}/{day_offset}_{p_i}",
                            matched_query=asset.cashtags[0],
                        )
                    )

        # News articles via Exa shape
        for n_i in range(5):
            pub_utc = ref - timedelta(days=int(rng.integers(0, lookback_days)), hours=int(rng.integers(1, 12)))
            td, _ = align_utc_to_trading_date(pub_utc, asset.exchange, trading_dates)
            is_pos = rng.random() < bull_prob
            headline = (
                f"{asset.name} ({asset.ticker}) posts strong margin expansion and upbeat guidance"
                if is_pos
                else f"{asset.name} ({asset.ticker}) faces regulatory headwinds and cautious outlook"
            )
            articles.append(
                NewsArticle(
                    article_id=f"demo:exa:{asset.ticker}:{n_i}",
                    ticker=asset.ticker,
                    exchange=asset.exchange,
                    title=headline,
                    url=f"https://reuters.com/markets/asia/{asset.local_code}-{n_i}",
                    published_utc=pub_utc,
                    trading_date=td,
                    text=headline + ". Institutional analysts updated target multiples after quarterly review.",
                    highlights=[headline],
                    source_domain="reuters.com" if n_i % 2 == 0 else "bloomberg.com",
                )
            )

    return posts, articles
