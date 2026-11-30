"""Walk-forward out-of-sample predictive modeling for n+1 asset price forecasting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src.schemas import ValidationMetrics

FEATURE_COLUMNS: List[str] = [
    # Price & technical momentum features
    "ret_1d",
    "ret_3d",
    "ret_5d",
    "ret_10d",
    "vol_10d",
    "rsi_14",
    "macd_hist",
    "dist_sma20",
    "bb_zscore",
    "vol_ratio_10d",
    # Alternative-data social & Exa news sentiment features
    "social_sent_ema3",
    "news_sent_ema3",
    "composite_sentiment",
    "retail_news_divergence",
    "sentiment_momentum_1d",
    "mention_zscore",
    "hype_fomo_index",
    "bull_ratio",
]


@dataclass
class ForecastBundle:
    """Output of rigorous walk-forward validation and n+1 prediction."""

    best_model_name: str
    predicted_next_price: float
    predicted_return_pct: float
    prediction_ci_low: float
    prediction_ci_high: float
    validation: ValidationMetrics
    oos_dates: List[str]
    oos_actual_prices: List[float]
    oos_predicted_prices: List[float]


def _build_candidate_models() -> Dict[str, Pipeline]:
    return {
        "Ridge": Pipeline(
            [
                ("scaler", RobustScaler()),
                ("model", Ridge(alpha=5.0, random_state=42)),
            ]
        ),
        "ElasticNet": Pipeline(
            [
                ("scaler", RobustScaler()),
                ("model", ElasticNet(alpha=0.002, l1_ratio=0.4, max_iter=3000, random_state=42)),
            ]
        ),
        "RandomForest": Pipeline(
            [
                ("scaler", RobustScaler()),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=120,
                        max_depth=4,
                        min_samples_leaf=4,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "HistGBR": Pipeline(
            [
                ("scaler", RobustScaler()),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=80,
                        max_depth=3,
                        learning_rate=0.05,
                        min_samples_leaf=5,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def walk_forward_validate_and_predict(
    df: pd.DataFrame,
    min_train_bars: int = 35,
    max_oos_bars: int = 25,
) -> ForecastBundle:
    """Train & validate n+1 price prediction strictly out-of-sample (expanding window).

    No look-ahead leakage:
      For each OOS step t in [split_start .. N-2], the model is fit ONLY on rows
      [0 .. t-1] (where target_ret[i] = close[i+1]/close[i] - 1 uses close[i+1],
      so training rows up to t-1 only see closes up to t!). It then predicts
      close[t+1] from features at row t.
    """
    work = df.copy().reset_index(drop=True)
    for col in FEATURE_COLUMNS:
        if col not in work.columns:
            work[col] = 0.0

    work["target_next_ret"] = work["close"].shift(-1) / work["close"] - 1.0
    work["target_next_close"] = work["close"].shift(-1)

    labeled = work.iloc[:-1].copy()  # last row N-1 has no realized N close yet
    n_labeled = len(labeled)
    if n_labeled < min_train_bars + 5:
        min_train_bars = max(15, n_labeled // 2)

    oos_start = max(min_train_bars, n_labeled - max_oos_bars)
    X_all = labeled[FEATURE_COLUMNS].astype(float).fillna(0.0).to_numpy()
    y_ret_all = labeled["target_next_ret"].astype(float).to_numpy()
    base_close_all = labeled["close"].astype(float).to_numpy()
    actual_close_all = labeled["target_next_close"].astype(float).to_numpy()
    oos_dates = labeled["trading_date"].iloc[oos_start:].astype(str).tolist()

    candidates = _build_candidate_models()
    results_by_model: Dict[str, Tuple[ValidationMetrics, np.ndarray]] = {}

    y_actual_oos = actual_close_all[oos_start:]
    y_ret_actual_oos = y_ret_all[oos_start:]
    naive_pred_oos = base_close_all[oos_start:]  # P_{t+1} = P_t persistence
    naive_rmse = float(root_mean_squared_error(y_actual_oos, naive_pred_oos))
    # Naive directional baseline: yesterday's return sign
    prev_rets = labeled["ret_1d"].iloc[oos_start:].to_numpy()
    naive_dir_acc = float(np.mean(np.sign(prev_rets) == np.sign(y_ret_actual_oos)) * 100.0)

    for name, template in candidates.items():
        pred_rets = []
        pred_closes = []
        for idx in range(oos_start, n_labeled):
            # Strict causal boundary: train only on rows [0 .. idx - 1]
            # because row idx-1's target_next_close is close[idx], already realized at idx!
            X_train = X_all[:idx]
            y_train = y_ret_all[:idx]
            template.fit(X_train, y_train)
            r_hat = float(template.predict(X_all[idx : idx + 1])[0])
            # Clip extreme outlier daily predictions to +-12%
            r_hat = float(np.clip(r_hat, -0.12, 0.12))
            pred_rets.append(r_hat)
            pred_closes.append(base_close_all[idx] * (1.0 + r_hat))

        pred_rets_arr = np.array(pred_rets, dtype=float)
        pred_closes_arr = np.array(pred_closes, dtype=float)

        rmse = float(root_mean_squared_error(y_actual_oos, pred_closes_arr))
        mae = float(mean_absolute_error(y_actual_oos, pred_closes_arr))
        mape = float(np.mean(np.abs((y_actual_oos - pred_closes_arr) / np.maximum(y_actual_oos, 1e-8))) * 100.0)
        dir_acc = float(np.mean(np.sign(pred_rets_arr) == np.sign(y_ret_actual_oos)) * 100.0)

        mse_model = rmse ** 2
        mse_naive = max(naive_rmse ** 2, 1e-12)
        skill = float(1.0 - (mse_model / mse_naive))

        if np.std(pred_rets_arr) > 1e-10 and np.std(y_ret_actual_oos) > 1e-10:
            ic_val = float(spearmanr(pred_rets_arr, y_ret_actual_oos).statistic)
            if np.isnan(ic_val):
                ic_val = 0.0
        else:
            ic_val = 0.0

        # Out-of-sample long/short strategy simulation (5 bps one-way friction)
        positions = np.where(pred_rets_arr > 0.001, 1.0, np.where(pred_rets_arr < -0.001, -1.0, 0.0))
        strat_rets = positions * y_ret_actual_oos - 0.0005 * np.abs(np.diff(np.insert(positions, 0, 0.0)))
        cum_ret_pct = float((np.prod(1.0 + strat_rets) - 1.0) * 100.0)
        sharpe = (
            float((np.mean(strat_rets) / np.std(strat_rets, ddof=0)) * np.sqrt(252.0))
            if np.std(strat_rets, ddof=0) > 1e-8
            else 0.0
        )

        metrics = ValidationMetrics(
            model_name=name,
            n_oos_samples=len(y_actual_oos),
            rmse=round(rmse, 4),
            mae=round(mae, 4),
            mape_pct=round(mape, 3),
            directional_accuracy_pct=round(dir_acc, 2),
            naive_rmse=round(naive_rmse, 4),
            naive_directional_accuracy_pct=round(naive_dir_acc, 2),
            skill_score_vs_naive=round(skill, 4),
            spearman_ic=round(ic_val, 4),
            oos_strategy_return_pct=round(cum_ret_pct, 2),
            oos_sharpe_ratio=round(sharpe, 2),
        )
        results_by_model[name] = (metrics, pred_closes_arr)

    # Select best model balancing OOS RMSE & directional accuracy
    best_name = min(
        results_by_model.keys(),
        key=lambda k: (
            results_by_model[k][0].rmse / max(naive_rmse, 1e-8)
            - 0.002 * results_by_model[k][0].directional_accuracy_pct
        ),
    )
    best_metrics, best_oos_preds = results_by_model[best_name]

    # Refit winning model on ALL labeled bars (0 .. N-2) and predict n+1 from row N-1
    final_model = _build_candidate_models()[best_name]
    final_model.fit(X_all, y_ret_all)
    X_latest = work[FEATURE_COLUMNS].iloc[-1:].astype(float).fillna(0.0).to_numpy()
    pred_next_ret = float(np.clip(final_model.predict(X_latest)[0], -0.10, 0.10))

    current_price = float(work["close"].iloc[-1])
    pred_next_price = current_price * (1.0 + pred_next_ret)

    # 90% prediction interval from OOS residual std
    resid_pct = np.std((y_actual_oos - best_oos_preds) / np.maximum(y_actual_oos, 1e-8), ddof=1)
    resid_pct = float(max(resid_pct, 0.008))
    ci_low = pred_next_price * (1.0 - 1.645 * resid_pct)
    ci_high = pred_next_price * (1.0 + 1.645 * resid_pct)

    return ForecastBundle(
        best_model_name=best_name,
        predicted_next_price=round(pred_next_price, 2),
        predicted_return_pct=round(pred_next_ret * 100.0, 3),
        prediction_ci_low=round(ci_low, 2),
        prediction_ci_high=round(ci_high, 2),
        validation=best_metrics,
        oos_dates=oos_dates,
        oos_actual_prices=[round(float(x), 2) for x in y_actual_oos.tolist()],
        oos_predicted_prices=[round(float(x), 2) for x in best_oos_preds.tolist()],
    )
