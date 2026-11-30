"""Tests for multilingual NLP sentiment scoring, support/resistance, and sizing."""

from src.config import ASSETS, Settings
from src.ingestion.demo_fixtures import generate_synthetic_ohlcv
from src.nlp.sentiment import HybridSentimentAnalyzer
from src.quant.technicals import (
    add_causal_technicals,
    compute_support_resistance,
    derive_direction_and_position,
)


def test_multilingual_sentiment_polarities():
    analyzer = HybridSentimentAnalyzer(Settings())

    hk_bull, _, _ = analyzer.score_text("騰訊控股 業績勝預期，大行上調目標價，爆升 🚀", likes=30, dislikes=1)
    hk_bear, _, _ = analyzer.score_text("美團 蟹貨太多，要止蝕插水 📉", likes=2, dislikes=15)
    kr_bull, _, _ = analyzer.score_text("삼성전자 외국인 쌍끌이 매수! 떡상 가즈아", likes=45, dislikes=3)
    kr_bear, _, _ = analyzer.score_text("또 물렸다... 어닝쇼크 손절 고민 중 떡락", likes=1, dislikes=20)
    neg_eng, _, _ = analyzer.score_text("Guidance is not strong and faces headwinds")

    assert hk_bull > 0.4
    assert hk_bear < -0.4
    assert kr_bull > 0.4
    assert kr_bear < -0.4
    assert neg_eng < 0.0


def test_support_resistance_and_position_sizing():
    df = generate_synthetic_ohlcv(ASSETS[0], days=80)
    df = add_causal_technicals(df)
    sr = compute_support_resistance(df)
    current = float(df.iloc[-1]["close"])

    assert sr.s2 <= sr.s1
    assert sr.r1 <= sr.r2
    assert sr.nearest_support < current
    assert sr.nearest_resistance > current
    assert sr.risk_reward_ratio >= 0.0

    direction, position, size_pct, conf = derive_direction_and_position(
        predicted_return_pct=1.45,
        composite_sentiment=0.62,
        rsi_14=56.0,
        vol_10d=0.018,
        directional_acc_pct=62.0,
    )
    assert direction == "BULLISH"
    assert position == "LONG"
    assert 2.0 <= size_pct <= 15.0
    assert 0.0 <= conf <= 1.0
