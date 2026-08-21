"""Evaluation metrics and statistical diagnostics."""

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_regression_backtest(
    backtest: pd.DataFrame,
    model_name: str,
) -> Dict[str, float]:
    """Compute directional and magnitude metrics for a regression backtest."""
    actual = backtest["actual"].values
    predicted = backtest["predicted"].values
    return {
        "model": model_name,
        "n_preds": len(backtest),
        "DA": backtest["correct_direction"].mean(),
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
    }


def evaluate_classifier_backtest(
    backtest: pd.DataFrame,
    model_name: str,
) -> Dict[str, float]:
    """Compute classification metrics for a directional backtest."""
    y_true = backtest["actual_direction"].astype(int).values
    y_pred = backtest["pred_direction"].astype(int).values
    y_prob = backtest.get("pred_prob_up")

    out = {
        "model": model_name,
        "n_preds": len(backtest),
        "DA": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_buy": precision_score(y_true, y_pred, zero_division=0),
        "recall_buy": recall_score(y_true, y_pred, zero_division=0),
        "f1_buy": f1_score(y_true, y_pred, zero_division=0),
    }

    if y_prob is not None and len(np.unique(y_true)) == 2:
        out["roc_auc"] = roc_auc_score(y_true, y_prob.astype(float).values)
    else:
        out["roc_auc"] = np.nan

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out.update({"TN": tn, "FP": fp, "FN": fn, "TP": tp})
    return out


def build_regression_comparison(
    results_with_scfm: dict,
    results_without_scfm: dict,
    labels: dict,
    baseline: float,
) -> pd.DataFrame:
    """Build a comparison table for regression backtests."""
    rows = [
        {
            "model": "Majority-class baseline",
            "type": "Baseline",
            "da_with": baseline,
            "da_without": baseline,
            "scfm_improvement": 0.0,
            "rmse_with": np.nan,
            "rmse_without": np.nan,
        }
    ]
    for model_key, result in results_with_scfm.items():
        no_scfm_result = results_without_scfm[model_key]
        rows.append(
            {
                "model": labels[model_key],
                "type": "Model",
                "da_with": result["correct_direction"].mean(),
                "da_without": no_scfm_result["correct_direction"].mean(),
                "scfm_improvement": result["correct_direction"].mean()
                - no_scfm_result["correct_direction"].mean(),
                "rmse_with": np.sqrt(
                    mean_squared_error(result["actual"], result["predicted"])
                ),
                "rmse_without": np.sqrt(
                    mean_squared_error(
                        no_scfm_result["actual"],
                        no_scfm_result["predicted"],
                    )
                ),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values("da_without", ascending=False)
        .reset_index(drop=True)
    )


def block_bootstrap_da(
    correct_direction: pd.Series,
    n_boot: int = 10000,
    block_size: int = 6,
    baseline_da: float | None = None,
    seed: int = 42,
) -> tuple:
    """Estimate a block-bootstrap confidence interval and p-value for DA."""
    rng = np.random.default_rng(seed)
    arr = correct_direction.values.astype(float)
    n_obs = len(arr)
    observed = arr.mean()

    if baseline_da is None:
        baseline_da = max(observed, 1 - observed)

    boot = []
    for _ in range(n_boot):
        idx = []
        while len(idx) < n_obs:
            start = rng.integers(0, n_obs)
            idx.extend(arr[start:start + block_size].tolist())
        boot.append(np.array(idx[:n_obs]).mean())

    boot = np.array(boot)
    p_value = ((boot - observed + baseline_da) >= observed).mean()
    return (
        observed,
        baseline_da,
        np.percentile(boot, 2.5),
        np.percentile(boot, 97.5),
        p_value,
    )
