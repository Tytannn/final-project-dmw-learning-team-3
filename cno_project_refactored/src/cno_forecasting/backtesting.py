"""Rolling-window backtesting utilities."""

from typing import List

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import StandardScaler

from .models import get_classifier, get_regression_model


def rolling_window_backtest(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: List[str],
    model_type: str,
    train_size: int,
    seed: int,
    test_size: int = 1,
    step: int = 1,
    scale_features: bool = True,
) -> pd.DataFrame:
    """Run a leakage-safe rolling-window regression backtest."""
    rows = []
    for start in range(0, len(df) - train_size - test_size + 1, step):
        train = df.iloc[start:start + train_size].copy()
        test = df.iloc[
            start + train_size:start + train_size + test_size
        ].copy()

        x_train = train[feature_cols].values
        x_test = test[feature_cols].values
        y_train = train[target_col].values

        if scale_features:
            scaler = StandardScaler()
            x_train = scaler.fit_transform(x_train)
            x_test = scaler.transform(x_test)

        model = get_regression_model(model_type, seed=seed)
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)

        for row_idx, prediction in enumerate(predictions):
            actual = test[target_col].iloc[row_idx]
            actual_direction = int(actual > 0)
            pred_direction = int(prediction > 0)
            rows.append(
                {
                    "date": test["date"].iloc[row_idx],
                    "actual": actual,
                    "predicted": prediction,
                    "actual_direction": actual_direction,
                    "pred_direction": pred_direction,
                    "correct_direction": pred_direction == actual_direction,
                }
            )

    out = pd.DataFrame(rows)
    out["error"] = out["predicted"] - out["actual"]
    out["abs_error"] = out["error"].abs()
    out["squared_error"] = out["error"] ** 2
    return out


def rolling_window_classification_backtest(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: List[str],
    model_type: str,
    train_size: int,
    seed: int,
    return_col: str = "target_next_cno_log_return",
    test_size: int = 1,
    step: int = 1,
    scale_features: bool = True,
) -> pd.DataFrame:
    """Run a leakage-safe rolling-window binary classification backtest."""
    rows = []
    for start in range(0, len(df) - train_size - test_size + 1, step):
        train = df.iloc[start:start + train_size].copy()
        test = df.iloc[
            start + train_size:start + train_size + test_size
        ].copy()

        x_train = train[feature_cols].values
        x_test = test[feature_cols].values
        y_train = train[target_col].values.astype(int)
        y_test = test[target_col].values.astype(int)

        if scale_features:
            scaler = StandardScaler()
            x_train = scaler.fit_transform(x_train)
            x_test = scaler.transform(x_test)

        model = get_classifier(model_type, y_train, seed=seed)
        model.fit(x_train, y_train)
        pred_class = model.predict(x_test).astype(int)

        if hasattr(model, "predict_proba"):
            pred_prob = model.predict_proba(x_test)[:, 1]
        elif hasattr(model, "decision_function"):
            raw_score = model.decision_function(x_test)
            pred_prob = 1 / (1 + np.exp(-raw_score))
        else:
            pred_prob = pred_class.astype(float)

        for row_idx, predicted_class in enumerate(pred_class):
            rows.append(
                {
                    "date": test["date"].iloc[row_idx],
                    "actual": test[return_col].iloc[row_idx],
                    "actual_direction": int(y_test[row_idx]),
                    "pred_direction": int(predicted_class),
                    "pred_prob_up": float(pred_prob[row_idx]),
                    "predicted": 1 if int(predicted_class) == 1 else -1,
                    "signal": "BUY" if int(predicted_class) == 1 else "SELL",
                    "correct_direction": int(predicted_class)
                    == int(y_test[row_idx]),
                }
            )
    return pd.DataFrame(rows)


def rolling_window_backtest_with_reduction(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: List[str],
    model_type: str,
    train_size: int,
    seed: int,
    n_components: int,
    use_svd: bool = False,
    test_size: int = 1,
    step: int = 1,
) -> pd.DataFrame:
    """Run a rolling backtest with PCA or SVD fitted inside each fold."""
    rows = []
    for start in range(0, len(df) - train_size - test_size + 1, step):
        train = df.iloc[start:start + train_size].copy()
        test = df.iloc[
            start + train_size:start + train_size + test_size
        ].copy()

        scaler = StandardScaler()
        x_train_scaled = scaler.fit_transform(train[feature_cols].values)
        x_test_scaled = scaler.transform(test[feature_cols].values)

        max_components = min(
            n_components,
            x_train_scaled.shape[0],
            x_train_scaled.shape[1],
        )
        reducer_cls = TruncatedSVD if use_svd else PCA
        reducer = reducer_cls(n_components=max_components, random_state=seed)
        x_train = reducer.fit_transform(x_train_scaled)
        x_test = reducer.transform(x_test_scaled)

        model = get_regression_model(model_type, seed=seed)
        model.fit(x_train, train[target_col].values)
        predictions = model.predict(x_test)

        for row_idx, prediction in enumerate(predictions):
            actual = test[target_col].iloc[row_idx]
            rows.append(
                {
                    "date": test["date"].iloc[row_idx],
                    "actual": actual,
                    "predicted": prediction,
                    "actual_direction": int(actual > 0),
                    "pred_direction": int(prediction > 0),
                    "correct_direction": int(prediction > 0) == int(actual > 0),
                }
            )

    out = pd.DataFrame(rows)
    out["error"] = out["predicted"] - out["actual"]
    out["abs_error"] = out["error"].abs()
    out["squared_error"] = out["error"] ** 2
    return out


def create_naive_persistence_baseline(
    df: pd.DataFrame,
    train_size: int,
    target_col: str,
    date_col: str = "date",
) -> pd.DataFrame:
    """Create an out-of-sample naive persistence baseline."""
    baseline_df = df[[date_col, target_col]].copy()
    baseline_df["predicted"] = baseline_df[target_col].shift(1)
    baseline_df = (
        baseline_df.iloc[train_size:]
        .rename(columns={target_col: "actual"})
        .dropna(subset=["actual", "predicted"])
        .reset_index(drop=True)
    )
    baseline_df["correct_direction"] = (
        np.sign(baseline_df["actual"])
        == np.sign(baseline_df["predicted"])
    )

    expected_n = len(df) - train_size
    if len(baseline_df) != expected_n:
        raise ValueError(
            f"Naive baseline has {len(baseline_df)} rows; expected "
            f"{expected_n}. Check missing targets or train_size."
        )
    return baseline_df
