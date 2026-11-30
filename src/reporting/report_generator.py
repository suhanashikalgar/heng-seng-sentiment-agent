"""Generates interactive Plotly HTML reports, static PNG charts, CSV, and JSON artifacts."""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.schemas import TickerPredictionReport


def sort_reports_for_exchange(
    reports: List[TickerPredictionReport],
    exchange: str,
) -> List[TickerPredictionReport]:
    """Sort tickers for an exchange by social mentions, composite sentiment score, and direction."""
    dir_rank = {"BULLISH": 2, "NEUTRAL": 1, "BEARISH": 0}
    filtered = [r for r in reports if r.exchange == exchange]
    return sorted(
        filtered,
        key=lambda r: (r.total_social_mentions, abs(r.composite_sentiment), dir_rank.get(r.direction, 1)),
        reverse=True,
    )


def _generate_matplotlib_charts(reports: List[TickerPredictionReport], charts_dir: Path) -> List[Path]:
    charts_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    # 1. Exchange Leaderboard (Mentions + Composite Sentiment)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), facecolor="#0f172a")
    for ax, ex in zip(axes, ("HKEX", "KRX")):
        ax.set_facecolor("#1e293b")
        ex_reports = sort_reports_for_exchange(reports, ex)[::-1]
        labels = [f"{r.ticker}\n({r.direction})" for r in ex_reports]
        mentions = [r.total_social_mentions for r in ex_reports]
        sents = [r.composite_sentiment for r in ex_reports]
        colors = ["#22c55e" if s > 0.05 else ("#ef4444" if s < -0.05 else "#94a3b8") for s in sents]

        bars = ax.barh(labels, mentions, color=colors, alpha=0.88, edgecolor="#e2e8f0", linewidth=0.5)
        for bar, r in zip(bars, ex_reports):
            ax.text(
                bar.get_width() + max(mentions, default=1) * 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"Sent: {r.composite_sentiment:+.2f} | n+1: {r.predicted_return_pct:+.2f}%",
                va="center",
                ha="left",
                color="#f8fafc",
                fontsize=8.5,
            )
        ax.set_title(f"{ex} — Sorted by Mentions & Sentiment", color="#f8fafc", fontsize=11, pad=10)
        ax.set_xlabel("10-Day Social Mentions", color="#cbd5e1", fontsize=9)
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        ax.set_xlim(0, max(mentions, default=10) * 1.48)
        ax.grid(axis="x", color="#334155", linestyle="--", alpha=0.5)

    plt.tight_layout()
    p1 = charts_dir / "exchange_leaderboard.png"
    fig.savefig(p1, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    saved.append(p1)

    # 2. OOS Walk-Forward Actual vs Predicted Grid
    n = len(reports)
    cols = 2
    rows = (n + 1) // 2
    fig2, axes2 = plt.subplots(rows, cols, figsize=(14, 3.0 * rows), facecolor="#0f172a")
    axes_flat = axes2.flatten() if hasattr(axes2, "flatten") else [axes2]
    for ax, r in zip(axes_flat, reports):
        ax.set_facecolor("#1e293b")
        x = list(range(len(r.oos_actual_prices)))
        ax.plot(x, r.oos_actual_prices, label="Actual Close", color="#38bdf8", linewidth=1.8)
        ax.plot(x, r.oos_predicted_prices, label=f"{r.best_model_name} OOS", color="#f59e0b", linestyle="--", linewidth=1.6)
        ax.axhline(r.predicted_next_price, color="#22c55e", linestyle=":", linewidth=1.2, label=f"n+1={r.predicted_next_price:,.2f}")
        ax.set_title(
            f"{r.ticker} ({r.asset_name}) | DirAcc: {r.validation.directional_accuracy_pct:.1f}% | RMSE: {r.validation.rmse:.2f}",
            color="#f8fafc",
            fontsize=9.5,
        )
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        ax.grid(color="#334155", linestyle="--", alpha=0.45)
        ax.legend(loc="upper left", fontsize=7.5, facecolor="#0f172a", labelcolor="#f8fafc")

    for extra_ax in axes_flat[len(reports) :]:
        extra_ax.set_visible(False)

    plt.tight_layout()
    p2 = charts_dir / "oos_predictions_grid.png"
    fig2.savefig(p2, dpi=160, facecolor=fig2.get_facecolor())
    plt.close(fig2)
    saved.append(p2)

    return saved


def _build_plotly_dashboard_div(reports: List[TickerPredictionReport]) -> str:
    hk = sort_reports_for_exchange(reports, "HKEX")
    kr = sort_reports_for_exchange(reports, "KRX")
    ordered = hk + kr

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "HKEX Mentions vs. Sentiment (Bubble = Engagement)",
            "KRX Mentions vs. Sentiment (Bubble = Engagement)",
            "Retail Social (Apify) vs. Exa News Sentiment",
            "Predicted n+1 Return (%) vs. OOS Directional Accuracy (%)",
        ),
        vertical_spacing=0.16,
        horizontal_spacing=0.10,
    )

    for col_idx, group in ((1, hk), (2, kr)):
        if not group:
            continue
        max_eng = max((r.total_engagement for r in group), default=1) or 1
        fig.add_trace(
            go.Scatter(
                x=[r.total_social_mentions for r in group],
                y=[r.composite_sentiment for r in group],
                mode="markers+text",
                text=[r.ticker for r in group],
                textposition="top center",
                marker=dict(
                    size=[14 + 26 * (r.total_engagement / max_eng) for r in group],
                    color=[
                        "#22c55e" if r.direction == "BULLISH" else ("#ef4444" if r.direction == "BEARISH" else "#94a3b8")
                        for r in group
                    ],
                    line=dict(width=1.5, color="#f8fafc"),
                ),
                hovertemplate=(
                    "<b>%{text}</b><br>Mentions: %{x}<br>Composite Sentiment: %{y:.3f}<extra></extra>"
                ),
                showlegend=False,
            ),
            row=1,
            col=col_idx,
        )

    tickers = [r.ticker for r in ordered]
    fig.add_trace(
        go.Bar(name="Apify Social", x=tickers, y=[r.social_sentiment for r in ordered], marker_color="#38bdf8"),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Bar(name="Exa News", x=tickers, y=[r.news_sentiment for r in ordered], marker_color="#a855f7"),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            name="Predicted n+1 %",
            x=tickers,
            y=[r.predicted_return_pct for r in ordered],
            marker_color=["#22c55e" if r.predicted_return_pct >= 0 else "#ef4444" for r in ordered],
        ),
        row=2,
        col=2,
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#1e293b",
        height=740,
        margin=dict(l=40, r=30, t=60, b=40),
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1.0),
    )
    return fig.to_html(full_html=False, include_plotlyjs="cdn")


def _render_exchange_table(title: str, ex_reports: List[TickerPredictionReport]) -> str:
    rows_html = []
    for rank, r in enumerate(ex_reports, start=1):
        dir_cls = "bull" if r.direction == "BULLISH" else ("bear" if r.direction == "BEARISH" else "neut")
        pos_cls = "bull" if r.position == "LONG" else ("bear" if r.position == "SHORT" else "neut")
        sr = r.support_resistance
        src_str = ", ".join(
            f"{k}: {v['sentiment']:+.2f} ({int(v['mentions'])})"
            for k, v in r.source_breakdown.items()
        )
        top_news = r.top_news_headlines[0]["title"] if r.top_news_headlines else "No news fetched"
        rows_html.append(
            f"""
            <tr>
              <td>#{rank}</td>
              <td><b>{html.escape(r.ticker)}</b><br><span class="sub">{html.escape(r.asset_name)} ({html.escape(r.local_name)})</span></td>
              <td>{r.current_price:,.2f} {r.currency}</td>
              <td><b>{r.predicted_next_price:,.2f}</b><br><span class="{ 'pos-txt' if r.predicted_return_pct >= 0 else 'neg-txt' }">{r.predicted_return_pct:+.2f}%</span><br><span class="sub">CI: [{r.prediction_ci_low:,.1f}, {r.prediction_ci_high:,.1f}]</span></td>
              <td><b>{r.total_social_mentions}</b><br><span class="sub">Eng: {r.total_engagement:,}</span></td>
              <td><b>{r.composite_sentiment:+.3f}</b><br><span class="sub">Div: {r.retail_news_divergence:+.2f} | Hype: {r.hype_fomo_index:+.2f}</span></td>
              <td><span class="badge {dir_cls}">{r.direction}</span></td>
              <td><span class="badge {pos_cls}">{r.position} ({r.position_size_pct:.1f}%)</span><br><span class="sub">Conf: {r.confidence_score:.2f}</span></td>
              <td>S1: {sr.s1:,.2f} | S2: {sr.s2:,.2f}<br>R1: {sr.r1:,.2f} | R2: {sr.r2:,.2f}<br><span class="sub">R/R: {sr.risk_reward_ratio:.2f}x | RSI: {r.rsi_14:.1f}</span></td>
              <td><b>{html.escape(r.best_model_name)}</b><br><span class="sub">DirAcc: {r.validation.directional_accuracy_pct:.1f}% | RMSE: {r.validation.rmse:.2f} (Naive {r.validation.naive_rmse:.2f})</span></td>
              <td class="sub">{html.escape(src_str)}<br><i>News:</i> {html.escape(top_news[:95])}</td>
            </tr>
            """
        )

    return f"""
    <section class="card">
      <h2>{html.escape(title)} — Sorted by Social Mentions &amp; Sentiment</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Rank</th><th>Asset</th><th>Current</th><th>Predicted n+1</th>
              <th>Mentions</th><th>Sentiment</th><th>Direction</th><th>Position</th>
              <th>Support / Resistance</th><th>OOS Validation</th><th>Sources &amp; Exa News</th>
            </tr>
          </thead>
          <tbody>{''.join(rows_html)}</tbody>
        </table>
      </div>
    </section>
    """


def export_all_reports(
    reports: List[TickerPredictionReport],
    output_dir: Path,
    actor_audit_log: List[Dict[str, str]],
    mode: str = "live",
) -> Dict[str, Path]:
    """Write HTML dashboard, PNG charts, CSV table, and JSON prediction payload."""
    output_dir.mkdir(parents=True, exist_ok=True)
    charts_dir = output_dir / "charts"
    chart_paths = _generate_matplotlib_charts(reports, charts_dir)

    hk_sorted = sort_reports_for_exchange(reports, "HKEX")
    kr_sorted = sort_reports_for_exchange(reports, "KRX")
    ordered = hk_sorted + kr_sorted

    # CSV export
    csv_rows = []
    for r in ordered:
        sr = r.support_resistance
        csv_rows.append(
            {
                "exchange": r.exchange,
                "ticker": r.ticker,
                "asset_name": r.asset_name,
                "currency": r.currency,
                "current_price": r.current_price,
                "predicted_next_price": r.predicted_next_price,
                "predicted_return_pct": r.predicted_return_pct,
                "social_mentions": r.total_social_mentions,
                "news_articles": r.total_news_articles,
                "composite_sentiment": r.composite_sentiment,
                "social_sentiment": r.social_sentiment,
                "news_sentiment": r.news_sentiment,
                "retail_news_divergence": r.retail_news_divergence,
                "direction": r.direction,
                "position": r.position,
                "position_size_pct": r.position_size_pct,
                "nearest_support": sr.nearest_support,
                "nearest_resistance": sr.nearest_resistance,
                "risk_reward_ratio": sr.risk_reward_ratio,
                "best_model": r.best_model_name,
                "oos_rmse": r.validation.rmse,
                "naive_rmse": r.validation.naive_rmse,
                "oos_dir_acc_pct": r.validation.directional_accuracy_pct,
                "oos_strategy_ret_pct": r.validation.oos_strategy_return_pct,
            }
        )
    csv_path = output_dir / "ticker_summary.csv"
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)

    # JSON export (used by `main.py verify` to check actual n+1 realized closes)
    json_path = output_dir / "predictions.json"
    payload: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "apify_actor_audit_log": actor_audit_log,
        "reports": [r.model_dump(mode="json") for r in ordered],
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Interactive HTML Dashboard
    plotly_div = _build_plotly_dashboard_div(ordered)
    avg_dir_acc = sum(r.validation.directional_accuracy_pct for r in ordered) / max(len(ordered), 1)
    total_mentions = sum(r.total_social_mentions for r in ordered)
    total_news = sum(r.total_news_articles for r in ordered)
    actor_badges = " | ".join(sorted({f"{a['source']}: {a['actor_id']}" for a in actor_audit_log})) or "demo/synthetic"

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>HKEX &amp; KRX Sentiment Price Prediction Report</title>
  <style>
    body {{ font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:#0b1120; color:#e2e8f0; margin:0; padding:24px; }}
    .container {{ max-width: 1460px; margin: 0 auto; }}
    header {{ display:flex; justify-content:space-between; align-items:flex-end; flex-wrap:wrap; gap:16px; margin-bottom:20px; border-bottom:1px solid #1e293b; padding-bottom:16px; }}
    h1 {{ margin:0; font-size:1.75rem; color:#f8fafc; }}
    .meta {{ font-size:0.85rem; color:#94a3b8; }}
    .kpis {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(210px, 1fr)); gap:14px; margin-bottom:20px; }}
    .kpi {{ background:#111827; border:1px solid #1f2937; border-radius:12px; padding:14px 18px; }}
    .kpi .lbl {{ font-size:0.78rem; color:#94a3b8; text-transform:uppercase; letter-spacing:0.05em; }}
    .kpi .val {{ font-size:1.45rem; font-weight:700; color:#f8fafc; margin-top:4px; }}
    .card {{ background:#111827; border:1px solid #1f2937; border-radius:12px; padding:18px; margin-bottom:20px; }}
    h2 {{ margin-top:0; font-size:1.15rem; color:#f8fafc; }}
    .table-wrap {{ overflow-x:auto; }}
    table {{ width:100%; border-collapse:collapse; font-size:0.86rem; }}
    th, td {{ padding:10px 9px; border-bottom:1px solid #1e293b; text-align:left; vertical-align:top; }}
    th {{ color:#94a3b8; font-weight:600; font-size:0.76rem; text-transform:uppercase; }}
    .sub {{ font-size:0.76rem; color:#94a3b8; }}
    .badge {{ display:inline-block; padding:3px 8px; border-radius:999px; font-size:0.74rem; font-weight:700; }}
    .bull {{ background:rgba(34,197,94,0.18); color:#4ade80; border:1px solid rgba(34,197,94,0.35); }}
    .bear {{ background:rgba(239,68,68,0.18); color:#f87171; border:1px solid rgba(239,68,68,0.35); }}
    .neut {{ background:rgba(148,163,184,0.18); color:#cbd5e1; border:1px solid rgba(148,163,184,0.35); }}
    .pos-txt {{ color:#4ade80; font-weight:600; }}
    .neg-txt {{ color:#f87171; font-weight:600; }}
    img.static-chart {{ width:100%; border-radius:10px; border:1px solid #1e293b; margin-top:10px; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>Hang Seng (HKEX) &amp; KOSPI (KRX) Sentiment Price Prediction Agent</h1>
        <div class="meta">Mode: <b>{html.escape(mode.upper())}</b> | Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} | Actors: {html.escape(actor_badges)}</div>
      </div>
    </header>

    <div class="kpis">
      <div class="kpi"><div class="lbl">Assets Tracked</div><div class="val">{len(ordered)} (5 HKEX + 5 KRX)</div></div>
      <div class="kpi"><div class="lbl">10-Day Social Posts</div><div class="val">{total_mentions:,}</div></div>
      <div class="kpi"><div class="lbl">Exa News Articles</div><div class="val">{total_news:,}</div></div>
      <div class="kpi"><div class="lbl">Mean OOS Dir. Accuracy</div><div class="val">{avg_dir_acc:.1f}%</div></div>
    </div>

    <section class="card">
      <h2>Interactive Multi-Exchange Sentiment &amp; Forecast Analytics</h2>
      {plotly_div}
    </section>

    {_render_exchange_table("HKEX (Hang Seng — LIHKG & AAStocks/ETNet + Exa)", hk_sorted)}
    {_render_exchange_table("KRX (KOSPI — Naver Finance & Daum Finance + Exa)", kr_sorted)}

    <section class="card">
      <h2>Walk-Forward Out-of-Sample Price Verification (Actual vs. Predicted)</h2>
      <img class="static-chart" src="charts/oos_predictions_grid.png" alt="OOS Predictions Grid" />
    </section>
  </div>
</body>
</html>
"""
    html_path = output_dir / "sentiment_report.html"
    html_path.write_text(html_content, encoding="utf-8")

    return {
        "html": html_path,
        "csv": csv_path,
        "json": json_path,
        "leaderboard_png": chart_paths[0],
        "oos_grid_png": chart_paths[1],
    }
