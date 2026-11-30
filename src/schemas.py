"""Typed Pydantic schemas for social posts, Exa news, price bars, features, and reports."""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class SocialPost(BaseModel):
    """Normalized social media / forum post aligned to UTC."""

    post_id: str
    ticker: str
    exchange: str
    source: str  # e.g., lihkg, aastocks_etnet, naver_finance, daum_finance
    actor_id: str
    timestamp_utc: datetime
    trading_date: str  # YYYY-MM-DD trading bar date this post informs (respecting close cutoff)
    session_bucket: Literal["intraday", "after_hours_premarket"] = "intraday"
    title: str = ""
    text: str
    author: str = "anonymous"
    author_followers: int = 0
    likes: int = 0
    dislikes: int = 0
    reposts: int = 0
    views: int = 0
    replies: int = 0
    url: str = ""
    matched_query: str = ""
    sentiment_score: float = 0.0  # [-1.0, +1.0]
    sentiment_confidence: float = 0.5  # [0.0, 1.0]
    sentiment_method: str = "lexicon"


class NewsArticle(BaseModel):
    """Financial news article retrieved via Exa.com and aligned to UTC."""

    article_id: str
    ticker: str
    exchange: str
    title: str
    url: str
    published_utc: datetime
    trading_date: str
    text: str = ""
    highlights: List[str] = Field(default_factory=list)
    source_domain: str = ""
    sentiment_score: float = 0.0
    sentiment_confidence: float = 0.5


class SupportResistanceLevels(BaseModel):
    """Multi-method Support & Resistance levels for risk framing."""

    pivot: float
    s1: float
    s2: float
    r1: float
    r2: float
    swing_low_20d: float
    swing_high_20d: float
    bollinger_lower: float
    bollinger_upper: float
    nearest_support: float
    nearest_resistance: float
    risk_reward_ratio: float


class ValidationMetrics(BaseModel):
    """Rigorous out-of-sample walk-forward validation metrics."""

    model_name: str
    n_oos_samples: int
    rmse: float
    mae: float
    mape_pct: float
    directional_accuracy_pct: float
    naive_rmse: float
    naive_directional_accuracy_pct: float
    skill_score_vs_naive: float  # 1 - (MSE_model / MSE_naive)
    spearman_ic: float
    oos_strategy_return_pct: float
    oos_sharpe_ratio: float


class TickerPredictionReport(BaseModel):
    """Complete per-ticker extraction, sentiment summary, S/R levels, and n+1 prediction."""

    ticker: str
    exchange: str
    asset_name: str
    local_name: str
    currency: str
    as_of_utc: datetime
    current_price: float
    predicted_next_price: float
    predicted_return_pct: float
    prediction_ci_low: float
    prediction_ci_high: float
    direction: Literal["BULLISH", "BEARISH", "NEUTRAL"]
    position: Literal["LONG", "SHORT", "FLAT"]
    position_size_pct: float
    confidence_score: float

    # Sentiment & alternative-data features
    composite_sentiment: float
    social_sentiment: float
    news_sentiment: float
    retail_news_divergence: float  # social - news (creative contrarian/confirmation alpha)
    hype_fomo_index: float
    total_social_mentions: int
    total_news_articles: int
    total_engagement: int
    source_breakdown: Dict[str, Dict[str, float]] = Field(default_factory=dict)

    # Technicals & S/R
    rsi_14: float
    atr_14: float
    return_5d_pct: float
    support_resistance: SupportResistanceLevels

    # OOS Model Performance
    best_model_name: str
    validation: ValidationMetrics
    oos_backtest_dates: List[str] = Field(default_factory=list)
    oos_actual_prices: List[float] = Field(default_factory=list)
    oos_predicted_prices: List[float] = Field(default_factory=list)

    # Qualitative highlights
    top_news_headlines: List[Dict[str, str]] = Field(default_factory=list)
    top_social_posts: List[Dict[str, str]] = Field(default_factory=list)
    rationale: str = ""
