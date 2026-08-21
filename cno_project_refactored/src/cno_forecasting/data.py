"""Data loading and cleaning utilities for the CNO forecasting project."""

from pathlib import Path
from typing import Dict

import pandas as pd

from .config import ProjectConfig


RAW_FILENAMES = {
    "cno_export_prices": "cno_export_prices.csv",
    "coconut_production": "coconut_production.csv",
    "copra_farmgate": "copra_farmgate.csv",
    "cpo_futures": "cpo_futures.csv",
    "oni_monthly": "oni_monthly.csv",
    "usd_php": "usd_php.csv",
}


def load_raw_datasets(data_dir: Path) -> Dict[str, pd.DataFrame]:
    """Load all raw CSV files required by the pipeline.

    Parameters
    ----------
    data_dir:
        Directory containing the raw CSV files.

    Returns
    -------
    dict[str, pandas.DataFrame]
        Mapping from logical dataset name to loaded DataFrame.
    """
    datasets = {}
    for name, filename in RAW_FILENAMES.items():
        path = data_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"Missing required dataset: {path}. "
                "Place the CSV files in the datasets/ directory."
            )
        datasets[name] = pd.read_csv(path)
    return datasets


def clean_price_df(
    raw_df: pd.DataFrame,
    value_name: str,
    date_col: str = "Date",
    price_col: str = "Price",
    start_date: str = "2010-05-01",
) -> pd.DataFrame:
    """Clean a two-column date/price dataset into a monthly-ready format."""
    df = raw_df.copy()
    df.columns = df.columns.astype(str).str.strip()
    df = df[[date_col, price_col]].rename(
        columns={date_col: "date", price_col: value_name}
    )
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df[value_name] = pd.to_numeric(df[value_name], errors="coerce")
    return (
        df.dropna(subset=["date", value_name])
        .query("date >= @start_date")
        .sort_values("date")
        .reset_index(drop=True)
    )


def month_start(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Convert dates to month-start timestamps."""
    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col], errors="coerce")
    out[date_col] = out[date_col].dt.to_period("M").dt.to_timestamp()
    return out


def clean_coconut_production(
    raw_df: pd.DataFrame,
    start_date: str,
    end_date: pd.Timestamp,
) -> pd.DataFrame:
    """Convert quarterly coconut production to a forward-filled monthly series."""
    df = raw_df[["Year", "Quarter", "Volume"]].copy()
    df = df.dropna(subset=["Quarter", "Volume"])
    df["Year"] = df["Year"].ffill().astype(int)

    quarter_to_month = {
        "Quarter1": 1,
        "Quarter2": 4,
        "Quarter3": 7,
        "Quarter4": 10,
    }
    df["month"] = df["Quarter"].map(quarter_to_month)
    df["date"] = pd.to_datetime(
        df["Year"].astype(str)
        + "-"
        + df["month"].astype(str).str.zfill(2)
        + "-01",
        errors="coerce",
    )
    df["coconut_prod"] = pd.to_numeric(df["Volume"], errors="coerce")

    quarterly = (
        df[["date", "coconut_prod"]]
        .dropna(subset=["date", "coconut_prod"])
        .sort_values("date")
        .reset_index(drop=True)
    )
    full_spine = pd.date_range(quarterly["date"].min(), end_date, freq="MS")
    monthly = (
        quarterly.set_index("date")
        .reindex(full_spine)
        .ffill()
        .bfill()
        .reset_index()
        .rename(columns={"index": "date"})
    )
    return monthly[monthly["date"] >= start_date].reset_index(drop=True)


def clean_copra_farmgate(raw_df: pd.DataFrame, start_date: str) -> pd.DataFrame:
    """Convert wide copra farmgate data to a monthly long-format series."""
    df = raw_df.copy()
    df.columns = df.columns.astype(str).str.strip()
    df = df.melt(var_name="date_raw", value_name="copra_farmgate")
    df["date"] = pd.to_datetime(
        df["date_raw"]
        .astype(str)
        .str.replace(" Copra Corriente", "", regex=False)
        .str.strip(),
        format="%Y %B",
        errors="coerce",
    )
    df["copra_farmgate"] = pd.to_numeric(
        df["copra_farmgate"], errors="coerce"
    )
    df = (
        df[["date", "copra_farmgate"]]
        .dropna()
        .sort_values("date")
        .reset_index(drop=True)
    )
    return df[df["date"] >= start_date].reset_index(drop=True)


def clean_oni_monthly(raw_df: pd.DataFrame, start_date: str) -> pd.DataFrame:
    """Clean ONI monthly data and standardize its value column to ``oni``."""
    df = raw_df.copy()
    df.columns = df.columns.astype(str).str.strip()
    lower_map = {col.lower(): col for col in df.columns}
    value_col = [
        col for col in df.columns if col.lower() in {"oni", "value", "price"}
    ][0]
    df = df[[lower_map["date"], value_col]].copy()
    df.columns = ["date", "oni"]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["oni"] = pd.to_numeric(df["oni"], errors="coerce")
    return (
        df.dropna()
        .pipe(month_start)
        .query("date >= @start_date")
        .groupby("date", as_index=False)["oni"]
        .mean()
        .sort_values("date")
        .reset_index(drop=True)
    )


def clean_all_datasets(
    raw: Dict[str, pd.DataFrame],
    config: ProjectConfig,
) -> Dict[str, pd.DataFrame]:
    """Clean all raw datasets into standardized DataFrames."""
    cno_prices = clean_price_df(
        raw["cno_export_prices"],
        "cno_price",
        start_date=config.start_date,
    )
    cno_prices = (
        month_start(cno_prices)
        .groupby("date", as_index=False)["cno_price"]
        .mean()
        .sort_values("date")
        .reset_index(drop=True)
    )

    return {
        "cno_export_prices": cno_prices,
        "prod_monthly": clean_coconut_production(
            raw["coconut_production"],
            config.start_date,
            cno_prices["date"].max(),
        ),
        "copra_farmgate": clean_copra_farmgate(
            raw["copra_farmgate"], config.start_date
        ),
        "cpo_futures": clean_price_df(
            raw["cpo_futures"], "cpo_price", start_date=config.start_date
        ),
        "oni_monthly": clean_oni_monthly(
            raw["oni_monthly"], config.start_date
        ),
        "usd_php": clean_price_df(
            raw["usd_php"], "usd_php", start_date=config.start_date
        ),
    }
