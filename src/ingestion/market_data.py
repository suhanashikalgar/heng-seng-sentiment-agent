"""Market OHLCV ingestion, UTC timestamp normalization, and look-ahead-free bar alignment."""

from __future__ import annotations

import re
from datetime import datetime, time, timedelta, timezone
from typing import Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

from src.config import EXCHANGES, AssetSpec


def parse_timestamp_to_utc(
    raw_ts: object,
    source_tz_name: str = "UTC",
    reference_utc: Optional[datetime] = None,
) -> datetime:
    """Parse heterogeneous social/news timestamps into timezone-aware UTC datetimes.

    Supports:
    - datetime objects (naive assumed in `source_tz_name`)
    - Unix epoch seconds or milliseconds
    - ISO-8601 strings
    - Korean/Chinese/English formats (`2026.11.29 14:20`, `11/29 14:20`, `3분 전`, `2小時前`, `어제`)
    """
    ref = reference_utc or datetime.now(timezone.utc)
    src_tz = ZoneInfo(source_tz_name)

    if isinstance(raw_ts, datetime):
        dt = raw_ts if raw_ts.tzinfo else raw_ts.replace(tzinfo=src_tz)
        return dt.astimezone(timezone.utc)

    if isinstance(raw_ts, (int, float)) and not np.isnan(raw_ts):
        val = float(raw_ts)
        if val > 1e12:  # milliseconds
            val /= 1000.0
        return datetime.fromtimestamp(val, tz=timezone.utc)

    text = str(raw_ts or "").strip()
    if not text:
        return ref

    # Relative patterns: English / Korean / Chinese (allow optional internal spaces)
    rel_patterns = [
        (r"(\d+)\s*(?:s|sec|secs|second|seconds|초\s*전|秒\s*前)", "seconds"),
        (r"(\d+)\s*(?:m|min|mins|minute|minutes|분\s*전|分\s*鐘\s*前|分\s*前)", "minutes"),
        (r"(\d+)\s*(?:h|hr|hrs|hour|hours|시간\s*전|小\s*時\s*前)", "hours"),
        (r"(\d+)\s*(?:d|day|days|일\s*전|日\s*前|天\s*前)", "days"),
    ]
    for pattern, unit in rel_patterns:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            delta = timedelta(**{unit: int(m.group(1))})
            return (ref - delta).astimezone(timezone.utc)

    # Korean AM/PM format from Npay/Naver discussion e.g. "오후 9:54" or "오전 10:15"
    m_kr_ampm = re.fullmatch(r"(오전|오후)\s*(\d{1,2}):(\d{2})", text)
    if m_kr_ampm:
        local_ref = ref.astimezone(src_tz)
        hour = int(m_kr_ampm.group(2))
        minute = int(m_kr_ampm.group(3))
        if m_kr_ampm.group(1) == "오후" and hour < 12:
            hour += 12
        elif m_kr_ampm.group(1) == "오전" and hour == 12:
            hour = 0
        candidate = local_ref.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if candidate > local_ref + timedelta(minutes=10):
            candidate -= timedelta(days=1)
        return candidate.astimezone(timezone.utc)

    if any(tok in text.lower() for tok in ("just now", "방금", "剛剛")):
        return ref
    if any(tok in text.lower() for tok in ("yesterday", "어제", "昨天")):
        return (ref - timedelta(days=1)).astimezone(timezone.utc)

    # Numeric epoch string
    if re.fullmatch(r"\d{10,13}", text):
        val = float(text)
        if val > 1e12:
            val /= 1000.0
        return datetime.fromtimestamp(val, tz=timezone.utc)

    # Normalize Korean/Naver/Daum dot dates e.g. "2026.11.29 14:22" or "26.11.29"
    cleaned = text.replace(".", "-").replace("/", "-")
    # Handle MM-DD HH:MM without year
    m_noyear = re.fullmatch(r"(\d{1,2})-(\d{1,2})(?:\s+(\d{1,2}):(\d{2}))?", cleaned)
    if m_noyear:
        local_ref = ref.astimezone(src_tz)
        month, day = int(m_noyear.group(1)), int(m_noyear.group(2))
        hour = int(m_noyear.group(3) or 12)
        minute = int(m_noyear.group(4) or 0)
        candidate = datetime(local_ref.year, month, day, hour, minute, tzinfo=src_tz)
        if candidate > local_ref + timedelta(days=2):
            candidate = candidate.replace(year=local_ref.year - 1)
        return candidate.astimezone(timezone.utc)

    # Handle HH:MM today (Naver board posts from today often show "14:22")
    m_time = re.fullmatch(r"(\d{1,2}):(\d{2})(?::(\d{2}))?", cleaned)
    if m_time:
        local_ref = ref.astimezone(src_tz)
        candidate = local_ref.replace(
            hour=int(m_time.group(1)),
            minute=int(m_time.group(2)),
            second=int(m_time.group(3) or 0),
            microsecond=0,
        )
        return candidate.astimezone(timezone.utc)

    # Fallback pandas parser
    try:
        ts = pd.to_datetime(text, utc=False)
        if pd.isna(ts):
            return ref
        dt = ts.to_pydatetime()
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=src_tz)
        return dt.astimezone(timezone.utc)
    except Exception:
        return ref


def align_utc_to_trading_date(
    timestamp_utc: datetime,
    exchange_code: str,
    trading_dates: Optional[pd.DatetimeIndex] = None,
) -> Tuple[str, str]:
    """Map a UTC timestamp to the trading bar date it informs without look-ahead bias.

    Rule:
    - Convert UTC timestamp to exchange local time.
    - If local time is on a weekday BEFORE or AT market close, it informs that day's
      feature vector (used to predict t+1).
    - If local time is AFTER market close, or on a weekend/non-trading day, it rolls
      forward to the next trading day's feature bucket (`after_hours_premarket`).
    """
    ex = EXCHANGES[exchange_code]
    local_tz = ZoneInfo(ex.timezone)
    local_dt = timestamp_utc.astimezone(local_tz)
    close_t = time(ex.market_close_hour, ex.market_close_minute)

    is_after_close = local_dt.time() > close_t
    is_weekend = local_dt.weekday() >= 5

    if is_weekend or is_after_close:
        session_bucket = "after_hours_premarket"
        candidate_date = local_dt.date() + timedelta(days=1)
    else:
        session_bucket = "intraday"
        candidate_date = local_dt.date()

    # Roll past weekends
    while candidate_date.weekday() >= 5:
        candidate_date += timedelta(days=1)

    if trading_dates is not None and len(trading_dates) > 0:
        valid_dates = sorted({d.strftime("%Y-%m-%d") for d in trading_dates})
        cand_str = candidate_date.strftime("%Y-%m-%d")
        # Snap to first available trading date >= cand_str if within known bar range
        if cand_str <= valid_dates[-1]:
            for vd in valid_dates:
                if vd >= cand_str:
                    return vd, session_bucket
        return cand_str, session_bucket

    return candidate_date.strftime("%Y-%m-%d"), session_bucket


def fetch_price_history(
    asset: AssetSpec,
    history_days: int = 120,
    end_utc: Optional[datetime] = None,
) -> pd.DataFrame:
    """Download daily OHLCV price bars via yfinance and align index to UTC trading dates."""
    end_dt = end_utc or datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=history_days + 10)

    ticker_obj = yf.Ticker(asset.ticker)
    df = ticker_obj.history(
        start=start_dt.strftime("%Y-%m-%d"),
        end=(end_dt + timedelta(days=1)).strftime("%Y-%m-%d"),
        interval="1d",
        auto_adjust=True,
    )

    if df is None or df.empty:
        raise RuntimeError(f"Failed to download price bars from yfinance for {asset.ticker}")

    df = df.copy()
    if df.index.tz is None:
        df.index = df.index.tz_localize(EXCHANGES[asset.exchange].timezone)
    df.index = df.index.tz_convert("UTC")
    df["trading_date"] = df.index.tz_convert(EXCHANGES[asset.exchange].timezone).strftime("%Y-%m-%d")
    df = df.rename(
        columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )
    cols = ["trading_date", "open", "high", "low", "close", "volume"]
    df = df[cols].dropna(subset=["close"])
    df = df.drop_duplicates(subset=["trading_date"]).reset_index(drop=True)
    return df


def fetch_latest_intraday_bars(asset: AssetSpec, days: int = 10) -> pd.DataFrame:
    """Fetch 1-hour intraday bars in UTC for granular timestamp-bar alignment."""
    ticker_obj = yf.Ticker(asset.ticker)
    df = ticker_obj.history(period=f"{max(days, 5)}d", interval="1h", auto_adjust=True)
    if df is None or df.empty:
        return pd.DataFrame(columns=["timestamp_utc", "open", "high", "low", "close", "volume"])

    df = df.copy()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    df = df.reset_index().rename(
        columns={
            "Datetime": "timestamp_utc",
            "Date": "timestamp_utc",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )
    return df[["timestamp_utc", "open", "high", "low", "close", "volume"]]
