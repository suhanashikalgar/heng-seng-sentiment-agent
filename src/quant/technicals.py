"""Causal technical indicators, Support/Resistance levels, and position sizing."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

from src.schemas import SupportResistanceLevels


def add_causal_technicals(df: pd.DataFrame) -> pd.DataFrame:
    """Compute causal (look-ahead-free) technical features on daily OHLCV bars."""
    out = df.copy()
    close = out["close"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    vol = out["volume"].astype(float)

    out["ret_1d"] = close.pct_change(1).fillna(0.0)
    out["ret_3d"] = close.pct_change(3).fillna(0.0)
    out["ret_5d"] = close.pct_change(5).fillna(0.0)
    out["ret_10d"] = close.pct_change(10).fillna(0.0)

    out["vol_10d"] = out["ret_1d"].rolling(10, min_periods=3).std(ddof=0).fillna(0.015)

    # True Range & ATR(14)
    prev_close = close.shift(1).fillna(close)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr_14"] = tr.rolling(14, min_periods=3).mean().fillna(high - low)

    # RSI(14)
    delta = close.diff().fillna(0.0)
    gain = delta.clip(lower=0.0).rolling(14, min_periods=3).mean()
    loss = (-delta.clip(upper=0.0)).rolling(14, min_periods=3).mean()
    rs = gain / loss.replace(0.0, np.nan)
    out["rsi_14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # MACD histogram
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    out["macd_hist"] = (macd - signal) / close.replace(0.0, np.nan)
    out["macd_hist"] = out["macd_hist"].fillna(0.0)

    # Distance from SMA20 and Bollinger Z-score
    sma20 = close.rolling(20, min_periods=5).mean().fillna(close)
    std20 = close.rolling(20, min_periods=5).std(ddof=0).replace(0.0, np.nan).fillna(close * 0.02)
    out["dist_sma20"] = (close - sma20) / sma20.replace(0.0, np.nan)
    out["dist_sma20"] = out["dist_sma20"].fillna(0.0)
    out["bb_zscore"] = ((close - sma20) / std20).clip(-4.0, 4.0).fillna(0.0)
    out["bb_upper"] = sma20 + 2.0 * std20
    out["bb_lower"] = sma20 - 2.0 * std20

    # Relative volume
    vol_ma10 = vol.rolling(10, min_periods=3).mean().replace(0.0, np.nan).fillna(vol.median() or 1.0)
    out["vol_ratio_10d"] = (vol / vol_ma10).clip(0.1, 5.0).fillna(1.0)

    return out


def compute_support_resistance(df: pd.DataFrame) -> SupportResistanceLevels:
    """Extract multi-method Support & Resistance levels (Floor Pivots, Swing H/L, Bollinger)."""
    last = df.iloc[-1]
    current_price = float(last["close"])
    high_prev = float(last["high"])
    low_prev = float(last["low"])

    # Classic Floor Pivot Points
    pivot = (high_prev + low_prev + current_price) / 3.0
    r1 = 2.0 * pivot - low_prev
    s1 = 2.0 * pivot - high_prev
    r2 = pivot + (high_prev - low_prev)
    s2 = pivot - (high_prev - low_prev)

    recent_20 = df.tail(20)
    swing_low_20d = float(recent_20["low"].min())
    swing_high_20d = float(recent_20["high"].max())

    bb_lower = float(last.get("bb_lower", swing_low_20d))
    bb_upper = float(last.get("bb_upper", swing_high_20d))

    supports = [lvl for lvl in (s1, s2, swing_low_20d, bb_lower) if lvl < current_price]
    resistances = [lvl for lvl in (r1, r2, swing_high_20d, bb_upper) if lvl > current_price]

    nearest_support = max(supports) if supports else min(s1, current_price * 0.97)
    nearest_resistance = min(resistances) if resistances else max(r1, current_price * 1.03)

    downside = max(current_price - nearest_support, current_price * 0.005)
    upside = max(nearest_resistance - current_price, 0.0)
    rr_ratio = upside / downside

    return SupportResistanceLevels(
        pivot=round(pivot, 2),
        s1=round(s1, 2),
        s2=round(s2, 2),
        r1=round(r1, 2),
        r2=round(r2, 2),
        swing_low_20d=round(swing_low_20d, 2),
        swing_high_20d=round(swing_high_20d, 2),
        bollinger_lower=round(bb_lower, 2),
        bollinger_upper=round(bb_upper, 2),
        nearest_support=round(nearest_support, 2),
        nearest_resistance=round(nearest_resistance, 2),
        risk_reward_ratio=round(float(rr_ratio), 2),
    )


def derive_direction_and_position(
    predicted_return_pct: float,
    composite_sentiment: float,
    rsi_14: float,
    vol_10d: float,
    directional_acc_pct: float,
) -> Tuple[str, str, float, float]:
    """Determine signal direction, trading position, size %, and confidence score.

    Combines model n+1 return forecast, composite sentiment confirmation, and
    volatility-scaled position sizing (capped at 15% gross single-name exposure).
    """
    # Combined conviction signal
    blended_signal = 0.65 * (predicted_return_pct / 2.0) + 0.35 * composite_sentiment

    # RSI exhaustion guard
    if rsi_14 > 78 and blended_signal > 0:
        blended_signal *= 0.65
    elif rsi_14 < 22 and blended_signal < 0:
        blended_signal *= 0.65

    if blended_signal > 0.12 and predicted_return_pct > 0.15:
        direction = "BULLISH"
        position = "LONG"
    elif blended_signal < -0.12 and predicted_return_pct < -0.15:
        direction = "BEARISH"
        position = "SHORT"
    else:
        direction = "NEUTRAL"
        position = "FLAT"

    # Confidence in [0, 1] anchored to OOS directional accuracy & signal magnitude
    acc_factor = float(np.clip((directional_acc_pct - 45.0) / 30.0, 0.15, 1.0))
    mag_factor = float(np.clip(abs(blended_signal) * 1.4, 0.10, 1.0))
    confidence = round(0.5 * acc_factor + 0.5 * mag_factor, 3)

    if position == "FLAT":
        size_pct = 0.0
    else:
        # Inverse-volatility fractional Kelly sizing capped at 15%
        ann_vol_proxy = max(vol_10d, 0.008)
        raw_size = (confidence * 0.12) / (ann_vol_proxy / 0.018)
        size_pct = round(float(np.clip(raw_size * 100.0, 2.0, 15.0)), 2)

    return direction, position, size_pct, confidence
