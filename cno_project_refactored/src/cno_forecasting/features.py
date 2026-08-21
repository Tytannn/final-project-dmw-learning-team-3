"""Feature engineering for the CNO forecasting project."""

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .config import ProjectConfig


def make_monthly_lags(
    df: pd.DataFrame,
    value_col: str,
    date_col: str = "date",
    lags: int = 4,
    agg: str = "mean",
) -> pd.DataFrame:
    """Aggregate a series by month and create lagged columns."""
    temp = df[[date_col, value_col]].copy()
    temp[date_col] = pd.to_datetime(temp[date_col], errors="coerce")
    temp[value_col] = pd.to_numeric(temp[value_col], errors="coerce")
    temp["date"] = temp[date_col].dt.to_period("M").dt.to_timestamp()

    monthly = (
        temp.groupby("date", as_index=False)[value_col]
        .agg(agg)
        .sort_values("date")
        .reset_index(drop=True)
    )
    for lag in range(1, lags + 1):
        monthly[f"{value_col}_lag{lag}"] = monthly[value_col].shift(lag)

    lag_cols = [f"{value_col}_lag{lag}" for lag in range(1, lags + 1)]
    return monthly[["date"] + lag_cols]


def build_model_frame(cleaned: dict, config: ProjectConfig) -> pd.DataFrame:
    """Build the modeling DataFrame, including lagged features and targets."""
    target = cleaned["cno_export_prices"].copy()
    cpo_lags = make_monthly_lags(
        cleaned["cpo_futures"], "cpo_price", lags=config.n_lags
    )
    usd_lags = make_monthly_lags(
        cleaned["usd_php"], "usd_php", lags=config.n_lags
    )
    oni_lags = make_monthly_lags(cleaned["oni_monthly"], "oni", lags=1)
    copra_lags = make_monthly_lags(
        cleaned["copra_farmgate"], "copra_farmgate", lags=config.n_lags
    )
    prod_all = make_monthly_lags(
        cleaned["prod_monthly"], "coconut_prod", lags=6
    )
    prod_lags = prod_all[
        ["date", "coconut_prod_lag5", "coconut_prod_lag6"]
    ]

    df_model = target.copy()
    for feature_df in [cpo_lags, usd_lags, prod_lags, oni_lags, copra_lags]:
        df_model = df_model.merge(feature_df, on="date", how="left")

    df_model["copra_usd_mt"] = (
        df_model["copra_farmgate_lag1"] * 1000 / df_model["usd_php_lag1"]
    )
    df_model["scfm"] = (
        df_model["cno_price"].shift(1)
        - df_model["copra_usd_mt"] / config.kappa
    )
    df_model["scfm_lag1"] = df_model["scfm"].shift(1)
    df_model["scfm_mean6"] = df_model["scfm"].shift(1).rolling(6).mean()
    df_model["scfm_dev"] = df_model["scfm"] - df_model["scfm_mean6"]
    df_model = df_model.drop(columns=["copra_usd_mt"])

    df_model[config.target_col] = np.log(
        df_model["cno_price"].shift(-1) / df_model["cno_price"]
    )
    df_model[config.direction_col] = (
        df_model[config.target_col] > 0
    ).astype(int)

    return df_model.dropna().sort_values("date").reset_index(drop=True)


def get_feature_columns(
    df_model: pd.DataFrame,
    config: ProjectConfig,
) -> Tuple[List[str], List[str]]:
    """Return feature columns with and without explicit SCFM variables."""
    drop_cols = [
        "date",
        "cno_price",
        config.target_col,
        config.direction_col,
    ]
    feature_cols = [col for col in df_model.columns if col not in drop_cols]
    no_scfm_cols = [col for col in feature_cols if "scfm" not in col]
    return feature_cols, no_scfm_cols


def save_scaled_feature_matrix(
    df_model: pd.DataFrame,
    feature_cols: List[str],
    config: ProjectConfig,
) -> pd.DataFrame:
    """Save a full-sample standardized feature table for inspection only."""
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(df_model[feature_cols])
    scaled_cols = [f"{col}_z" for col in feature_cols]
    scaled_df = pd.concat(
        [
            df_model[["date", "cno_price", config.target_col]].reset_index(
                drop=True
            ),
            pd.DataFrame(x_scaled, columns=scaled_cols),
        ],
        axis=1,
    )
    scaled_df.to_csv(
        config.output_dir / "df_model_standard_scaled_full_sample.csv",
        index=False,
    )
    return scaled_df
