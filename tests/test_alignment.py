"""Tests for UTC timestamp normalization and look-ahead-free trading-date alignment."""

from datetime import datetime, timezone

import pandas as pd

from src.ingestion.market_data import align_utc_to_trading_date, parse_timestamp_to_utc


def test_parse_kst_and_relative_timestamps_to_utc():
    ref = datetime(2026, 11, 30, 10, 0, 0, tzinfo=timezone.utc)

    # KST 2026.11.30 14:30 -> UTC 05:30
    dt_kst = parse_timestamp_to_utc("2026.11.30 14:30", source_tz_name="Asia/Seoul", reference_utc=ref)
    assert dt_kst == datetime(2026, 11, 30, 5, 30, 0, tzinfo=timezone.utc)

    # Korean relative "30분 전" -> 09:30 UTC
    dt_rel_kr = parse_timestamp_to_utc("30분 전", source_tz_name="Asia/Seoul", reference_utc=ref)
    assert dt_rel_kr == datetime(2026, 11, 30, 9, 30, 0, tzinfo=timezone.utc)

    # Cantonese/TC relative "2小時前" -> 08:00 UTC
    dt_rel_hk = parse_timestamp_to_utc("2小時前", source_tz_name="Asia/Hong_Kong", reference_utc=ref)
    assert dt_rel_hk == datetime(2026, 11, 30, 8, 0, 0, tzinfo=timezone.utc)

    # Spaced Cantonese "2 分鐘前" -> 09:58 UTC
    dt_rel_hk_sp = parse_timestamp_to_utc("2 分鐘前", source_tz_name="Asia/Hong_Kong", reference_utc=ref)
    assert dt_rel_hk_sp == datetime(2026, 11, 30, 9, 58, 0, tzinfo=timezone.utc)

    # Korean AM/PM "오후 6:30" (18:30 KST = 09:30 UTC)
    dt_kr_pm = parse_timestamp_to_utc("오후 6:30", source_tz_name="Asia/Seoul", reference_utc=ref)
    assert dt_kr_pm == datetime(2026, 11, 30, 9, 30, 0, tzinfo=timezone.utc)

    # Epoch milliseconds
    epoch_ms = int(datetime(2026, 11, 29, 12, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    dt_ms = parse_timestamp_to_utc(epoch_ms)
    assert dt_ms == datetime(2026, 11, 29, 12, 0, 0, tzinfo=timezone.utc)


def test_align_utc_respects_market_close_cutoff():
    trading_dates = pd.to_datetime(["2026-11-27", "2026-11-30", "2026-12-01"])

    # HKEX closes at 16:00 HKT = 08:00 UTC.
    # 07:30 UTC on Friday 2026-11-27 is 15:30 HKT -> intraday Friday
    td_before, bucket_before = align_utc_to_trading_date(
        datetime(2026, 11, 27, 7, 30, tzinfo=timezone.utc), "HKEX", trading_dates
    )
    assert td_before == "2026-11-27"
    assert bucket_before == "intraday"

    # 08:30 UTC on Friday 2026-11-27 is 16:30 HKT (after close) -> rolls to Monday 2026-11-30
    td_after, bucket_after = align_utc_to_trading_date(
        datetime(2026, 11, 27, 8, 30, tzinfo=timezone.utc), "HKEX", trading_dates
    )
    assert td_after == "2026-11-30"
    assert bucket_after == "after_hours_premarket"

    # KRX closes at 15:30 KST = 06:30 UTC.
    # 07:00 UTC on Monday 2026-11-30 is 16:00 KST -> rolls to Tuesday 2026-12-01
    td_kr_after, bucket_kr_after = align_utc_to_trading_date(
        datetime(2026, 11, 30, 7, 0, tzinfo=timezone.utc), "KRX", trading_dates
    )
    assert td_kr_after == "2026-12-01"
    assert bucket_kr_after == "after_hours_premarket"
