"""End-to-end orchestration pipeline and n+1 prediction verification."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from src.config import ASSETS, AssetSpec, Settings
from src.ingestion.apify_social import ApifySocialScraper
from src.ingestion.demo_fixtures import generate_demo_social_and_news, generate_synthetic_ohlcv
from src.ingestion.exa_news import ExaNewsIngestor
from src.ingestion.market_data import fetch_price_history, parse_timestamp_to_utc
from src.nlp.features import build_daily_sentiment_panel, compute_post_influence_weight
from src.nlp.sentiment import HybridSentimentAnalyzer
from src.quant.model import walk_forward_validate_and_predict
from src.quant.technicals import (
    add_causal_technicals,
    compute_support_resistance,
    derive_direction_and_position,
)
from src.reporting.report_generator import export_all_reports
from src.schemas import NewsArticle, SocialPost, TickerPredictionReport

logger = logging.getLogger(__name__)


def _group_assets_by_exchange(assets: List[AssetSpec]) -> Dict[str, List[AssetSpec]]:
    grouped: Dict[str, List[AssetSpec]] = defaultdict(list)
    for asset in assets:
        grouped[asset.exchange].append(asset)
    return dict(grouped)


def run_pipeline(
    settings: Settings,
    demo: bool = False,
    exchanges_filter: Optional[List[str]] = None,
    social_scraper: Optional[ApifySocialScraper] = None,
    news_ingestor: Optional[ExaNewsIngestor] = None,
) -> Dict[str, object]:
    """Run the full ingestion -> NLP -> quant -> OOS validation -> reporting pipeline."""
    now_utc = datetime.now(timezone.utc)
    selected_assets = [
        a for a in ASSETS if not exchanges_filter or a.exchange in exchanges_filter
    ]
    if not selected_assets:
        raise ValueError("No assets matched the requested exchange filter.")

    if not demo and (social_scraper is None or news_ingestor is None):
        settings.validate_live_keys()

    # 1. Fetch historical OHLCV bars per ticker
    price_frames: Dict[str, pd.DataFrame] = {}
    price_dates_by_ticker: Dict[str, pd.DatetimeIndex] = {}
    for asset in selected_assets:
        try:
            df = fetch_price_history(asset, history_days=settings.price_history_days, end_utc=now_utc)
        except Exception as exc:
            if not demo:
                raise
            logger.warning("yfinance unavailable in demo mode for %s (%s); using synthetic OHLCV.", asset.ticker, exc)
            df = generate_synthetic_ohlcv(asset, days=settings.price_history_days)
        price_frames[asset.ticker] = df
        price_dates_by_ticker[asset.ticker] = pd.to_datetime(df["trading_date"])

    # 2. Ingest social sentiment (Apify) & financial news (Exa.com)
    actor_audit_log: List[Dict[str, str]] = []
    if demo:
        posts, articles = generate_demo_social_and_news(
            price_frames=price_frames,
            lookback_days=settings.lookback_days,
            now_utc=now_utc,
        )
        posts = [p for p in posts if p.exchange in {a.exchange for a in selected_assets}]
        articles = [a for a in articles if a.exchange in {a.exchange for a in selected_assets}]
        actor_audit_log = [
            {"exchange": ex, "source": "demo_fixture", "actor_id": "offline_demo", "run_id": "demo", "dataset_id": "demo"}
            for ex in sorted({a.exchange for a in selected_assets})
        ]
    else:
        scraper = social_scraper or ApifySocialScraper(settings)
        ingestor = news_ingestor or ExaNewsIngestor(settings)
        posts = scraper.scrape_all(
            assets_by_exchange=_group_assets_by_exchange(selected_assets),
            price_dates_by_ticker=price_dates_by_ticker,
            now_utc=now_utc,
        )
        articles = ingestor.fetch_all(
            assets=selected_assets,
            price_dates_by_ticker=price_dates_by_ticker,
            now_utc=now_utc,
        )
        actor_audit_log = scraper.run_audit_log

    # 3. Multilingual NLP Sentiment Scoring
    analyzer = HybridSentimentAnalyzer(settings)
    analyzer.annotate_posts(posts)
    analyzer.annotate_news(articles)

    # 4. Feature Engineering, S/R Extraction & Walk-Forward OOS Prediction per Ticker
    reports: List[TickerPredictionReport] = []
    for asset in selected_assets:
        df_price = price_frames[asset.ticker]
        df_feat, source_breakdown = build_daily_sentiment_panel(
            ticker=asset.ticker,
            price_df=df_price,
            posts=posts,
            articles=articles,
        )
        df_feat = add_causal_technicals(df_feat)

        forecast = walk_forward_validate_and_predict(df_feat)
        sr_levels = compute_support_resistance(df_feat)

        last_row = df_feat.iloc[-1]
        ticker_posts = [p for p in posts if p.ticker == asset.ticker]
        ticker_news = [a for a in articles if a.ticker == asset.ticker]

        social_sent_10d = (
            float(
                sum(compute_post_influence_weight(p) * p.sentiment_score for p in ticker_posts)
                / max(sum(compute_post_influence_weight(p) for p in ticker_posts), 1e-8)
            )
            if ticker_posts
            else 0.0
        )
        news_sent_10d = (
            float(sum(a.sentiment_score for a in ticker_news) / len(ticker_news))
            if ticker_news
            else 0.0
        )
        comp_sent_10d = round(0.65 * social_sent_10d + 0.35 * news_sent_10d, 4) if (ticker_posts or ticker_news) else 0.0
        divergence = round(social_sent_10d - news_sent_10d, 4)

        direction, position, size_pct, confidence = derive_direction_and_position(
            predicted_return_pct=forecast.predicted_return_pct,
            composite_sentiment=comp_sent_10d,
            rsi_14=float(last_row["rsi_14"]),
            vol_10d=float(last_row["vol_10d"]),
            directional_acc_pct=forecast.validation.directional_accuracy_pct,
        )

        top_social = sorted(
            ticker_posts,
            key=lambda p: compute_post_influence_weight(p),
            reverse=True,
        )[:3]
        top_news = sorted(
            ticker_news,
            key=lambda a: a.published_utc,
            reverse=True,
        )[:3]

        rationale = (
            f"{forecast.best_model_name} forecasts {forecast.predicted_return_pct:+.2f}% to "
            f"{forecast.predicted_next_price:,.2f} {asset.currency} (OOS DirAcc {forecast.validation.directional_accuracy_pct:.1f}%). "
            f"10d Social={social_sent_10d:+.2f} ({len(ticker_posts)} posts), Exa News={news_sent_10d:+.2f} ({len(ticker_news)} articles). "
            f"Support={sr_levels.nearest_support:,.2f}, Resistance={sr_levels.nearest_resistance:,.2f}."
        )

        reports.append(
            TickerPredictionReport(
                ticker=asset.ticker,
                exchange=asset.exchange,
                asset_name=asset.name,
                local_name=asset.local_name,
                currency=asset.currency,
                as_of_utc=now_utc,
                current_price=round(float(last_row["close"]), 2),
                predicted_next_price=forecast.predicted_next_price,
                predicted_return_pct=forecast.predicted_return_pct,
                prediction_ci_low=forecast.prediction_ci_low,
                prediction_ci_high=forecast.prediction_ci_high,
                direction=direction,  # type: ignore[arg-type]
                position=position,  # type: ignore[arg-type]
                position_size_pct=size_pct,
                confidence_score=confidence,
                composite_sentiment=comp_sent_10d,
                social_sentiment=round(social_sent_10d, 4),
                news_sentiment=round(news_sent_10d, 4),
                retail_news_divergence=divergence,
                hype_fomo_index=round(float(last_row["hype_fomo_index"]), 3),
                total_social_mentions=len(ticker_posts),
                total_news_articles=len(ticker_news),
                total_engagement=sum(p.likes + p.reposts + p.replies for p in ticker_posts),
                source_breakdown=source_breakdown,
                rsi_14=round(float(last_row["rsi_14"]), 2),
                atr_14=round(float(last_row["atr_14"]), 2),
                return_5d_pct=round(float(last_row["ret_5d"]) * 100.0, 2),
                support_resistance=sr_levels,
                best_model_name=forecast.best_model_name,
                validation=forecast.validation,
                oos_backtest_dates=forecast.oos_dates,
                oos_actual_prices=forecast.oos_actual_prices,
                oos_predicted_prices=forecast.oos_predicted_prices,
                top_news_headlines=[
                    {"title": a.title, "url": a.url, "domain": a.source_domain, "sentiment": f"{a.sentiment_score:+.2f}"}
                    for a in top_news
                ],
                top_social_posts=[
                    {"source": p.source, "text": p.text[:140], "sentiment": f"{p.sentiment_score:+.2f}", "url": p.url}
                    for p in top_social
                ],
                rationale=rationale,
            )
        )

    artifacts = export_all_reports(
        reports=reports,
        output_dir=settings.output_dir,
        actor_audit_log=actor_audit_log,
        mode="demo" if demo else "live",
    )

    return {
        "reports": reports,
        "artifacts": artifacts,
        "actor_audit_log": actor_audit_log,
        "posts_count": len(posts),
        "news_count": len(articles),
    }


def verify_saved_predictions(predictions_json_path: Path) -> List[Dict[str, object]]:
    """Compare saved n+1 predictions against newly realized market closes (when available) and OOS metrics."""
    if not predictions_json_path.exists():
        raise FileNotFoundError(f"Predictions file not found: {predictions_json_path}")

    payload = json.loads(predictions_json_path.read_text(encoding="utf-8"))
    asset_map = {a.ticker: a for a in ASSETS}
    rows: List[Dict[str, object]] = []

    for rec in payload.get("reports", []):
        ticker = rec["ticker"]
        asset = asset_map.get(ticker)
        as_of = parse_timestamp_to_utc(rec["as_of_utc"])
        realized_price = None
        realized_ret_pct = None
        direction_hit = None

        if asset is not None:
            try:
                hist = fetch_price_history(asset, history_days=15)
                newer = hist[pd.to_datetime(hist["trading_date"]).dt.date > as_of.date()]
                if not newer.empty:
                    realized_price = round(float(newer.iloc[0]["close"]), 2)
                    realized_ret_pct = round(((realized_price / rec["current_price"]) - 1.0) * 100.0, 3)
                    direction_hit = (realized_ret_pct >= 0) == (rec["predicted_return_pct"] >= 0)
            except Exception:
                pass

        val = rec["validation"]
        rows.append(
            {
                "ticker": ticker,
                "exchange": rec["exchange"],
                "base_price": rec["current_price"],
                "predicted_n1": rec["predicted_next_price"],
                "pred_ret_pct": rec["predicted_return_pct"],
                "realized_n1": realized_price,
                "realized_ret_pct": realized_ret_pct,
                "n1_direction_hit": direction_hit,
                "oos_dir_acc_pct": val["directional_accuracy_pct"],
                "oos_rmse": val["rmse"],
                "naive_rmse": val["naive_rmse"],
            }
        )

    return rows
