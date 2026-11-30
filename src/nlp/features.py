"""Alternative-data feature engineering aligning social & news signals to price bars."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.schemas import NewsArticle, SocialPost


def compute_post_influence_weight(post: SocialPost) -> float:
    """Compute engagement- and follower-weighted influence factor for a social post."""
    return (
        1.0
        + 0.50 * math.log1p(max(0, post.likes))
        + 0.80 * math.log1p(max(0, post.reposts))
        + 0.35 * math.log1p(max(0, post.replies))
        + 0.25 * math.log1p(max(0, post.views))
        + 0.40 * math.log1p(max(0, post.author_followers))
    )


def build_daily_sentiment_panel(
    ticker: str,
    price_df: pd.DataFrame,
    posts: List[SocialPost],
    articles: List[NewsArticle],
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, float]]]:
    """Align social posts & Exa news onto the asset's daily price bar table.

    Returns:
      - `merged_df`: `price_df` enriched with daily sentiment & creative alternative-data features
      - `source_breakdown`: summary metrics per social/news source over the lookback window
    """
    ticker_posts = [p for p in posts if p.ticker == ticker]
    ticker_news = [a for a in articles if a.ticker == ticker]

    # Aggregate social posts per trading_date
    social_rows = []
    for td, grp in pd.DataFrame(
        [
            {
                "trading_date": p.trading_date,
                "sentiment": p.sentiment_score,
                "weight": compute_post_influence_weight(p),
                "engagement": p.likes + p.reposts + p.replies,
                "views": p.views,
                "is_bull": 1 if p.sentiment_score > 0.1 else 0,
                "is_bear": 1 if p.sentiment_score < -0.1 else 0,
                "after_hours": 1 if p.session_bucket == "after_hours_premarket" else 0,
            }
            for p in ticker_posts
        ]
    ).groupby("trading_date") if ticker_posts else []:
        w = grp["weight"].to_numpy(dtype=float)
        s = grp["sentiment"].to_numpy(dtype=float)
        w_sent = float(np.sum(w * s) / np.sum(w)) if np.sum(w) > 0 else 0.0
        ah_mask = grp["after_hours"] == 1
        ah_sent = float(grp.loc[ah_mask, "sentiment"].mean()) if ah_mask.any() else w_sent
        social_rows.append(
            {
                "trading_date": td,
                "social_sentiment": w_sent,
                "social_mentions": int(len(grp)),
                "social_engagement": float(grp["engagement"].sum()),
                "social_views": float(grp["views"].sum()),
                "bull_ratio": float(grp["is_bull"].mean()),
                "bear_ratio": float(grp["is_bear"].mean()),
                "after_hours_sentiment": ah_sent,
                "social_dispersion": float(grp["sentiment"].std(ddof=0)),
            }
        )

    social_df = pd.DataFrame(social_rows)

    # Aggregate Exa news per trading_date
    news_rows = []
    if ticker_news:
        ndf = pd.DataFrame(
            [
                {
                    "trading_date": a.trading_date,
                    "sentiment": a.sentiment_score,
                    "conf": a.sentiment_confidence,
                }
                for a in ticker_news
            ]
        )
        for td, grp in ndf.groupby("trading_date"):
            w = grp["conf"].to_numpy(dtype=float)
            s = grp["sentiment"].to_numpy(dtype=float)
            news_rows.append(
                {
                    "trading_date": td,
                    "news_sentiment": float(np.sum(w * s) / np.sum(w)) if np.sum(w) > 0 else 0.0,
                    "news_count": int(len(grp)),
                }
            )
    news_df = pd.DataFrame(news_rows)

    merged = price_df.copy()
    if not social_df.empty:
        merged = merged.merge(social_df, on="trading_date", how="left")
    else:
        for col in (
            "social_sentiment",
            "social_mentions",
            "social_engagement",
            "social_views",
            "bull_ratio",
            "bear_ratio",
            "after_hours_sentiment",
            "social_dispersion",
        ):
            merged[col] = 0.0

    if not news_df.empty:
        merged = merged.merge(news_df, on="trading_date", how="left")
    else:
        merged["news_sentiment"] = 0.0
        merged["news_count"] = 0

    fill_zero_cols = [
        "social_sentiment",
        "social_mentions",
        "social_engagement",
        "social_views",
        "bull_ratio",
        "bear_ratio",
        "after_hours_sentiment",
        "social_dispersion",
        "news_sentiment",
        "news_count",
    ]
    for col in fill_zero_cols:
        merged[col] = merged[col].fillna(0.0)

    # Decay-carry sentiment for days without fresh articles within the recent window (no look-ahead)
    merged["social_sent_ema3"] = merged["social_sentiment"].ewm(span=3, adjust=False).mean()
    merged["news_sent_ema3"] = merged["news_sentiment"].ewm(span=3, adjust=False).mean()
    merged["composite_sentiment"] = 0.65 * merged["social_sent_ema3"] + 0.35 * merged["news_sent_ema3"]
    merged["retail_news_divergence"] = merged["social_sent_ema3"] - merged["news_sent_ema3"]
    merged["sentiment_momentum_1d"] = merged["composite_sentiment"].diff().fillna(0.0)

    # Attention / Hype FOMO index (z-score of log mentions * abs sentiment)
    log_m = np.log1p(merged["social_mentions"])
    m_mean = log_m.rolling(20, min_periods=3).mean().fillna(0.0)
    m_std = log_m.rolling(20, min_periods=3).std(ddof=0).replace(0.0, 1.0).fillna(1.0)
    merged["mention_zscore"] = (log_m - m_mean) / m_std
    merged["hype_fomo_index"] = merged["mention_zscore"] * np.abs(merged["social_sentiment"])

    # Per-source summary over the 10-day window
    breakdown: Dict[str, Dict[str, float]] = {}
    if ticker_posts:
        by_src = pd.DataFrame(
            [
                {
                    "source": p.source,
                    "sentiment": p.sentiment_score,
                    "weight": compute_post_influence_weight(p),
                    "engagement": p.likes + p.reposts + p.replies,
                }
                for p in ticker_posts
            ]
        ).groupby("source")
        for src, grp in by_src:
            w = grp["weight"].to_numpy(dtype=float)
            s = grp["sentiment"].to_numpy(dtype=float)
            breakdown[str(src)] = {
                "mentions": float(len(grp)),
                "sentiment": round(float(np.sum(w * s) / np.sum(w)), 4),
                "engagement": float(grp["engagement"].sum()),
            }
    if ticker_news:
        breakdown["exa_news"] = {
            "mentions": float(len(ticker_news)),
            "sentiment": round(float(np.mean([a.sentiment_score for a in ticker_news])), 4),
            "engagement": float(len(ticker_news)),
        }

    return merged, breakdown
