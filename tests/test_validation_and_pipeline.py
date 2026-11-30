"""Tests for walk-forward OOS validation and mocked Apify + Exa end-to-end pipeline."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd

from src.config import ASSETS, Settings
from src.ingestion.apify_social import ApifySocialScraper
from src.ingestion.demo_fixtures import generate_synthetic_ohlcv
from src.ingestion.exa_news import ExaNewsIngestor
from src.nlp.features import build_daily_sentiment_panel
from src.pipeline import run_pipeline, verify_saved_predictions
from src.quant.model import walk_forward_validate_and_predict
from src.quant.technicals import add_causal_technicals


def test_walk_forward_validation_produces_oos_metrics():
    df = generate_synthetic_ohlcv(ASSETS[5], days=90)
    df, _ = build_daily_sentiment_panel(ASSETS[5].ticker, df, [], [])
    df = add_causal_technicals(df)

    bundle = walk_forward_validate_and_predict(df, min_train_bars=35, max_oos_bars=20)
    assert bundle.validation.n_oos_samples == 20
    assert len(bundle.oos_actual_prices) == 20
    assert len(bundle.oos_predicted_prices) == 20
    assert bundle.prediction_ci_low < bundle.predicted_next_price < bundle.prediction_ci_high
    assert 0.0 <= bundle.validation.directional_accuracy_pct <= 100.0


def test_mocked_apify_and_exa_live_pipeline(tmp_path, monkeypatch):
    settings = Settings(
        apify_api_token="apify_test_token",
        exa_api_key="exa_test_key",
        output_dir=tmp_path / "reports",
        price_history_days=90,
        lookback_days=10,
    )

    # Patch fetch_price_history so tests run deterministically offline
    monkeypatch.setattr(
        "src.pipeline.fetch_price_history",
        lambda asset, history_days=120, end_utc=None: generate_synthetic_ohlcv(asset, days=history_days),
    )

    now_iso = datetime.now(timezone.utc).isoformat()

    # Mock ApifyClient returning realistic items per source
    mock_apify = MagicMock()

    def fake_actor(actor_id):
        actor_mock = MagicMock()

        def fake_call(run_input=None, timeout_secs=240):
            # Capture ticker from startUrls to echo realistic scraped items
            urls = (run_input or {}).get("startUrls", [])
            dataset_id = f"ds_{actor_id}_{len(urls)}"
            items = []
            for u in urls[:5]:
                ud = u.get("userData", {})
                items.append(
                    {
                        "post_id": f"p_{ud.get('ticker')}_{ud.get('source')}",
                        "ticker": ud.get("ticker"),
                        "source": ud.get("source"),
                        "title": f"{ud.get('ticker')} 睇好 爆升 매수 가즈아",
                        "text": f"{ud.get('ticker')} earnings strong 爆升 떡상",
                        "author": "retail_whale",
                        "author_followers": 1200,
                        "likes": 24,
                        "dislikes": 2,
                        "reposts": 5,
                        "views": 600,
                        "replies": 8,
                        "timestamp": now_iso,
                        "url": u.get("url"),
                    }
                )
            mock_apify._datasets[dataset_id] = items
            return {"id": f"run_{dataset_id}", "defaultDatasetId": dataset_id}

        actor_mock.call.side_effect = fake_call
        return actor_mock

    mock_apify._datasets = {}
    mock_apify.actor.side_effect = fake_actor
    mock_apify.dataset.side_effect = lambda ds_id: MagicMock(
        iterate_items=lambda: iter(mock_apify._datasets.get(ds_id, []))
    )

    scraper = ApifySocialScraper(settings)
    scraper.client = mock_apify

    # Mock Exa client
    mock_exa = MagicMock()
    mock_exa.search.return_value = SimpleNamespace(
        results=[
            SimpleNamespace(
                title="Analysts upgrade Asian tech leaders on margin expansion",
                url="https://reuters.com/markets/asia-tech-upgrade",
                published_date=now_iso,
                text="Strong quarterly beat drives upward target revisions.",
                highlights=["Strong quarterly beat drives upward target revisions."],
            )
        ]
    )
    ingestor = ExaNewsIngestor(settings)
    ingestor.client = mock_exa

    result = run_pipeline(
        settings=settings,
        demo=False,
        social_scraper=scraper,
        news_ingestor=ingestor,
    )

    reports = result["reports"]
    artifacts = result["artifacts"]
    assert len(reports) == 10
    assert artifacts["html"].exists()
    assert artifacts["csv"].exists()
    assert artifacts["json"].exists()
    assert artifacts["leaderboard_png"].exists()
    assert artifacts["oos_grid_png"].exists()
    assert len(result["actor_audit_log"]) == 4  # 2 HKEX sources + 2 KRX sources

    verified_rows = verify_saved_predictions(artifacts["json"])
    assert len(verified_rows) == 10
    assert all("oos_dir_acc_pct" in row for row in verified_rows)
