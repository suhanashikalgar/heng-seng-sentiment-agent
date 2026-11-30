"""CLI entrypoint for the Hang Seng (HKEX) & KOSPI (KRX) Sentiment Price Prediction Agent."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List

from rich.console import Console
from rich.table import Table

from src.config import Settings
from src.pipeline import run_pipeline, verify_saved_predictions
from src.reporting.report_generator import sort_reports_for_exchange
from src.schemas import TickerPredictionReport

console = Console()


def _print_console_summary(reports: List[TickerPredictionReport], artifacts: dict, actor_log: list) -> None:
    for ex in ("HKEX", "KRX"):
        ex_reports = sort_reports_for_exchange(reports, ex)
        if not ex_reports:
            continue
        table = Table(title=f"{ex} Leaderboard (Sorted by Social Mentions & Sentiment)")
        table.add_column("Ticker", style="bold cyan")
        table.add_column("Asset")
        table.add_column("Current", justify="right")
        table.add_column("Pred n+1", justify="right")
        table.add_column("Mentions", justify="right")
        table.add_column("Sentiment", justify="right")
        table.add_column("Direction")
        table.add_column("Position")
        table.add_column("S1 / R1")
        table.add_column("OOS DirAcc", justify="right")

        for r in ex_reports:
            sr = r.support_resistance
            table.add_row(
                r.ticker,
                r.asset_name,
                f"{r.current_price:,.2f}",
                f"{r.predicted_next_price:,.2f} ({r.predicted_return_pct:+.2f}%)",
                str(r.total_social_mentions),
                f"{r.composite_sentiment:+.3f}",
                r.direction,
                f"{r.position} ({r.position_size_pct:.1f}%)",
                f"{sr.s1:,.1f} / {sr.r1:,.1f}",
                f"{r.validation.directional_accuracy_pct:.1f}%",
            )
        console.print(table)

    console.print("\n[bold green]Generated Artifacts:[/bold green]")
    for k, v in artifacts.items():
        console.print(f"  • {k}: [underline]{v}[/underline]")

    if actor_log:
        console.print("\n[bold cyan]Apify Actor Audit Log (for reproducibility submission):[/bold cyan]")
        for entry in actor_log:
            console.print(f"  • {entry}")


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Hang Seng (HKEX) & KOSPI (KRX) Sentiment Price Prediction Agent"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run live pipeline using Apify + Exa.com + yfinance")
    p_run.add_argument("--exchanges", nargs="+", choices=["HKEX", "KRX"], help="Optional exchange filter")

    p_demo = sub.add_parser("demo", help="Run offline/demo preview using synthetic social/news fixtures")
    p_demo.add_argument("--exchanges", nargs="+", choices=["HKEX", "KRX"], help="Optional exchange filter")

    p_ver = sub.add_parser("verify", help="Verify saved n+1 predictions against realized market prices & OOS stats")
    p_ver.add_argument("--predictions", default="reports/predictions.json", help="Path to predictions.json")

    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    settings = Settings()

    if args.command in ("run", "demo"):
        try:
            res = run_pipeline(
                settings=settings,
                demo=(args.command == "demo"),
                exchanges_filter=getattr(args, "exchanges", None),
            )
        except EnvironmentError as exc:
            console.print(f"[bold red]Configuration Error:[/bold red]\n{exc}")
            return 2

        _print_console_summary(res["reports"], res["artifacts"], res["actor_audit_log"])  # type: ignore[arg-type]
        return 0

    if args.command == "verify":
        rows = verify_saved_predictions(Path(args.predictions))
        table = Table(title="n+1 Prediction & Out-of-Sample Verification")
        table.add_column("Ticker", style="bold cyan")
        table.add_column("Base Price", justify="right")
        table.add_column("Predicted n+1", justify="right")
        table.add_column("Realized n+1", justify="right")
        table.add_column("n+1 Hit")
        table.add_column("OOS DirAcc", justify="right")
        table.add_column("OOS RMSE vs Naive", justify="right")

        for r in rows:
            realized_str = (
                f"{r['realized_n1']:,.2f} ({r['realized_ret_pct']:+.2f}%)"
                if r["realized_n1"] is not None
                else "Pending next close"
            )
            hit_str = (
                "HIT" if r["n1_direction_hit"] is True else ("MISS" if r["n1_direction_hit"] is False else "Pending")
            )
            table.add_row(
                str(r["ticker"]),
                f"{r['base_price']:,.2f}",
                f"{r['predicted_n1']:,.2f} ({r['pred_ret_pct']:+.2f}%)",
                realized_str,
                hit_str,
                f"{r['oos_dir_acc_pct']:.1f}%",
                f"{r['oos_rmse']:.2f} / {r['naive_rmse']:.2f}",
            )
        console.print(table)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
