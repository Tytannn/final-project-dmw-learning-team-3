"""Sanity checks for the CNO forecasting pipeline.

The checks in this module fail fast on conditions that make the modeling
results invalid, while reporting non-fatal issues as warnings. They are meant
for command-line runs where silent data problems are harder to notice than in a
notebook.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .config import ProjectConfig
from .data import RAW_FILENAMES


@dataclass
class SanityCheckReport:
    """Collect validation errors and warnings from pipeline sanity checks."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def add_error(self, message: str) -> None:
        """Add a fatal validation error."""
        self.errors.append(message)

    def add_warning(self, message: str) -> None:
        """Add a non-fatal validation warning."""
        self.warnings.append(message)

    def extend(self, other: "SanityCheckReport") -> None:
        """Merge another report into this report."""
        self.errors.extend(other.errors)
        self.warnings.extend(other.warnings)

    def raise_if_errors(self) -> None:
        """Raise a ValueError if any fatal validation errors were recorded."""
        if not self.errors:
            return

        formatted = "\n".join(f"- {error}" for error in self.errors)
        raise ValueError(f"Sanity checks failed:\n{formatted}")

    def print_warnings(self) -> None:
        """Print non-fatal warnings in a consistent format."""
        if not self.warnings:
            return

        print("\nSanity check warnings:")
        for warning in self.warnings:
            print(f"- {warning}")


REQUIRED_RAW_COLUMNS = {
    "cno_export_prices": {"Date", "Price"},
    "coconut_production": {"Year", "Quarter", "Volume"},
    "copra_farmgate": None,
    "cpo_futures": {"Date", "Price"},
    "oni_monthly": {"date"},
    "usd_php": {"Date", "Price"},
}


def validate_project_paths(config: ProjectConfig) -> SanityCheckReport:
    """Validate required folders and raw input files before loading data."""
    report = SanityCheckReport()

    if not config.data_dir.exists():
        report.add_error(
            f"Data directory does not exist: {config.data_dir.resolve()}"
        )
        return report

    if not config.data_dir.is_dir():
        report.add_error(f"Data path is not a directory: {config.data_dir}")
        return report

    for filename in RAW_FILENAMES.values():
        path = config.data_dir / filename
        if not path.exists():
            report.add_error(f"Missing required dataset: {path}")
        elif path.stat().st_size == 0:
            report.add_error(f"Dataset is empty: {path}")

    try:
        config.output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        report.add_error(
            f"Cannot create output directory {config.output_dir}: {exc}"
        )

    return report


def validate_raw_datasets(
    raw: Mapping[str, pd.DataFrame],
) -> SanityCheckReport:
    """Validate raw loaded CSV files before cleaning."""
    report = SanityCheckReport()

    for name in RAW_FILENAMES:
        if name not in raw:
            report.add_error(f"Raw dataset was not loaded: {name}")
            continue

        df = raw[name]
        if df.empty:
            report.add_error(f"Raw dataset has no rows: {name}")
            continue

        required = REQUIRED_RAW_COLUMNS.get(name)
        normalized_columns = {str(col).strip() for col in df.columns}

        if required is not None and not required.issubset(normalized_columns):
            missing = sorted(required - normalized_columns)
            report.add_error(
                f"Raw dataset {name} is missing required columns: {missing}"
            )

        if name == "oni_monthly":
            lower_columns = {str(col).strip().lower() for col in df.columns}
            if not {"oni", "value", "price"}.intersection(lower_columns):
                report.add_error(
                    "Raw dataset oni_monthly needs an ONI value column named "
                    "one of: oni, value, or price."
                )

        if len(df) < 12:
            report.add_warning(
                f"Raw dataset {name} has fewer than 12 rows; check coverage."
            )

    return report


def _validate_date_series(
    df: pd.DataFrame,
    dataset_name: str,
    report: SanityCheckReport,
) -> None:
    """Validate the date column for a cleaned dataset."""
    if "date" not in df.columns:
        report.add_error(f"Cleaned dataset {dataset_name} has no date column.")
        return

    dates = pd.to_datetime(df["date"], errors="coerce")
    if dates.isna().any():
        report.add_error(
            f"Cleaned dataset {dataset_name} contains invalid dates."
        )
        return

    if not dates.is_monotonic_increasing:
        report.add_warning(
            f"Cleaned dataset {dataset_name} is not sorted by date."
        )

    duplicate_count = int(dates.duplicated().sum())
    if duplicate_count:
        report.add_warning(
            f"Cleaned dataset {dataset_name} has {duplicate_count} duplicate dates."
        )


def validate_cleaned_datasets(
    cleaned: Mapping[str, pd.DataFrame],
    config: ProjectConfig,
) -> SanityCheckReport:
    """Validate cleaned datasets before feature engineering."""
    report = SanityCheckReport()
    expected = {
        "cno_export_prices",
        "prod_monthly",
        "copra_farmgate",
        "cpo_futures",
        "oni_monthly",
        "usd_php",
    }

    for name in expected:
        if name not in cleaned:
            report.add_error(f"Cleaned dataset is missing: {name}")
            continue

        df = cleaned[name]
        if df.empty:
            report.add_error(f"Cleaned dataset has no usable rows: {name}")
            continue

        _validate_date_series(df, name, report)

        value_cols = [col for col in df.columns if col != "date"]
        if not value_cols:
            report.add_error(f"Cleaned dataset {name} has no value columns.")
            continue

        for col in value_cols:
            numeric = pd.to_numeric(df[col], errors="coerce")
            if numeric.isna().all():
                report.add_error(
                    f"Cleaned dataset {name}.{col} has no numeric values."
                )
            elif numeric.isna().mean() > 0.25:
                report.add_warning(
                    f"Cleaned dataset {name}.{col} has more than 25% missing values."
                )

        dates = pd.to_datetime(df.get("date"), errors="coerce")
        if not dates.isna().all() and dates.min() > pd.Timestamp(config.start_date):
            report.add_warning(
                f"Cleaned dataset {name} starts after configured start date "
                f"{config.start_date}: {dates.min().date()}"
            )

    return report


def validate_model_frame(
    df_model: pd.DataFrame,
    feature_cols: Sequence[str],
    feature_cols_no_scfm: Sequence[str],
    config: ProjectConfig,
) -> SanityCheckReport:
    """Validate the final modeling frame before model training."""
    report = SanityCheckReport()

    required_cols = {
        "date",
        "cno_price",
        config.target_col,
        config.direction_col,
    }
    missing = sorted(required_cols - set(df_model.columns))
    if missing:
        report.add_error(f"Model frame is missing required columns: {missing}")
        return report

    if df_model.empty:
        report.add_error("Model frame has no rows after cleaning and lag creation.")
        return report

    minimum_rows = config.train_size + 12
    if len(df_model) < minimum_rows:
        report.add_error(
            "Model frame is too small for rolling backtests: "
            f"{len(df_model)} rows found, at least {minimum_rows} required."
        )

    dates = pd.to_datetime(df_model["date"], errors="coerce")
    if dates.isna().any():
        report.add_error("Model frame contains invalid dates.")
    elif not dates.is_monotonic_increasing:
        report.add_error("Model frame dates are not sorted ascending.")

    if dates.duplicated().any():
        report.add_error("Model frame contains duplicate monthly dates.")

    if not feature_cols:
        report.add_error("No feature columns were generated.")
    if not feature_cols_no_scfm:
        report.add_error("No non-SCFM feature columns were generated.")

    missing_features = sorted(set(feature_cols) - set(df_model.columns))
    if missing_features:
        report.add_error(
            "Feature columns missing from model frame: "
            f"{missing_features}"
        )

    numeric_cols = list(feature_cols) + ["cno_price", config.target_col]
    numeric = df_model[numeric_cols].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        bad_cols = sorted(numeric.columns[numeric.isna().any()].tolist())
        report.add_error(f"Model frame contains NaN values in: {bad_cols}")

    finite_values = np.isfinite(numeric.to_numpy(dtype=float, na_value=np.nan))
    if not finite_values.all():
        report.add_error("Model frame contains infinite or non-finite numeric values.")

    constant_features = [
        col for col in feature_cols if df_model[col].nunique(dropna=True) <= 1
    ]
    if constant_features:
        report.add_warning(
            "Constant feature columns detected and may add no predictive value: "
            f"{constant_features}"
        )

    directions = set(df_model[config.direction_col].dropna().unique().tolist())
    if not directions.issubset({0, 1}):
        report.add_error(
            f"Direction target must be binary 0/1, found values: {sorted(directions)}"
        )
    if len(directions) < 2:
        report.add_error(
            "Direction target contains only one class; classifiers cannot be trained."
        )

    return report


def validate_backtest_results(
    results: Mapping[str, pd.DataFrame],
    label: str,
) -> SanityCheckReport:
    """Validate model backtest outputs."""
    report = SanityCheckReport()
    required = {"actual", "predicted", "correct_direction"}

    for name, df in results.items():
        if df.empty:
            report.add_error(f"{label} backtest result is empty: {name}")
            continue

        missing = sorted(required - set(df.columns))
        if missing:
            report.add_error(
                f"{label} backtest {name} is missing columns: {missing}"
            )
            continue

        score = pd.to_numeric(df["correct_direction"], errors="coerce")
        if score.isna().any():
            report.add_error(
                f"{label} backtest {name} has invalid direction scores."
            )
        elif not score.between(0, 1).all():
            report.add_error(
                f"{label} backtest {name} has direction scores outside [0, 1]."
            )

        predicted = pd.to_numeric(df["predicted"], errors="coerce")
        if predicted.isna().any() or not np.isfinite(predicted).all():
            report.add_error(
                f"{label} backtest {name} contains invalid predictions."
            )

    return report


def validate_output_files(
    output_dir: Path,
    required_files: Sequence[str],
) -> SanityCheckReport:
    """Validate that expected output files were written and are non-empty."""
    report = SanityCheckReport()

    for filename in required_files:
        path = output_dir / filename
        if not path.exists():
            report.add_error(f"Expected output file was not created: {path}")
        elif path.stat().st_size == 0:
            report.add_error(f"Expected output file is empty: {path}")

    return report
