"""Executable pipeline for the CNO forecasting project."""

from pathlib import Path

import pandas as pd

from .backtesting import (
    create_naive_persistence_baseline,
    rolling_window_backtest,
    rolling_window_backtest_with_reduction,
    rolling_window_classification_backtest,
)
from .config import (
    CLASSIFIER_LABELS,
    CLASSIFIER_MODELS,
    REGRESSION_LABELS,
    REGRESSION_MODELS,
    ProjectConfig,
)
from .data import clean_all_datasets, load_raw_datasets
from .dimensionality import fit_dimensionality_models
from .evaluation import (
    block_bootstrap_da,
    build_regression_comparison,
    evaluate_classifier_backtest,
    evaluate_regression_backtest,
)
from .features import (
    build_model_frame,
    get_feature_columns,
    save_scaled_feature_matrix,
)
from .strategy import simulate_strategy
from .visualization import save_all_figures
from .validation import (
    SanityCheckReport,
    validate_backtest_results,
    validate_cleaned_datasets,
    validate_model_frame,
    validate_output_files,
    validate_project_paths,
    validate_raw_datasets,
)


def run_pipeline(config: ProjectConfig) -> dict:
    """Run the full CNO modeling pipeline and save outputs.

    Parameters
    ----------
    config:
        Project configuration object.

    Returns
    -------
    dict
        Important in-memory artifacts from the run.
    """
    sanity_report = SanityCheckReport()
    sanity_report.extend(validate_project_paths(config))
    sanity_report.raise_if_errors()

    raw = load_raw_datasets(config.data_dir)
    sanity_report.extend(validate_raw_datasets(raw))
    sanity_report.raise_if_errors()

    cleaned = clean_all_datasets(raw, config)
    sanity_report.extend(validate_cleaned_datasets(cleaned, config))
    sanity_report.raise_if_errors()

    df_model = build_model_frame(cleaned, config)
    feature_cols, feature_cols_no_scfm = get_feature_columns(df_model, config)
    sanity_report.extend(
        validate_model_frame(
            df_model,
            feature_cols,
            feature_cols_no_scfm,
            config,
        )
    )
    sanity_report.raise_if_errors()

    save_scaled_feature_matrix(df_model, feature_cols, config)
    df_model.to_csv(config.output_dir / "df_model_final.csv", index=False)

    up_freq = df_model[config.direction_col].mean()
    majority_baseline = max(up_freq, 1 - up_freq)

    results = {}
    results_no_scfm = {}
    for model_key in REGRESSION_MODELS:
        results[model_key] = rolling_window_backtest(
            df_model,
            config.target_col,
            feature_cols,
            model_key,
            config.train_size,
            config.seed,
        )
        results_no_scfm[model_key] = rolling_window_backtest(
            df_model,
            config.target_col,
            feature_cols_no_scfm,
            model_key,
            config.train_size,
            config.seed,
        )

    sanity_report.extend(validate_backtest_results(results, "Regression with SCFM"))
    sanity_report.extend(
        validate_backtest_results(results_no_scfm, "Regression without SCFM")
    )
    sanity_report.raise_if_errors()

    comparison = build_regression_comparison(
        results,
        results_no_scfm,
        REGRESSION_LABELS,
        majority_baseline,
    )
    comparison.to_csv(config.output_dir / "model_comparison.csv", index=False)

    for model_key, result in results.items():
        result.to_csv(
            config.output_dir / f"backtest_with_scfm_{model_key}.csv",
            index=False,
        )
    for model_key, result in results_no_scfm.items():
        result.to_csv(
            config.output_dir / f"backtest_no_scfm_{model_key}.csv",
            index=False,
        )

    naive_baseline = create_naive_persistence_baseline(
        df_model,
        config.train_size,
        config.target_col,
    )
    evaluation_rows = [
        evaluate_regression_backtest(
            results_no_scfm[model_key],
            REGRESSION_LABELS[model_key],
        )
        for model_key in REGRESSION_MODELS
    ]
    evaluation_rows.append(
        evaluate_regression_backtest(naive_baseline, "Naive persistence baseline")
    )
    evaluation_df = (
        pd.DataFrame(evaluation_rows)
        .sort_values(["DA", "RMSE"], ascending=[False, True])
        .reset_index(drop=True)
    )
    evaluation_df.to_csv(
        config.output_dir / "direction_only_model_ranking.csv",
        index=False,
    )

    classification_results = {}
    classification_results_no_scfm = {}
    for model_key in CLASSIFIER_MODELS:
        classification_results[model_key] = rolling_window_classification_backtest(
            df_model,
            config.direction_col,
            feature_cols,
            model_key,
            config.train_size,
            config.seed,
            return_col=config.target_col,
        )
        classification_results_no_scfm[model_key] = (
            rolling_window_classification_backtest(
                df_model,
                config.direction_col,
                feature_cols_no_scfm,
                model_key,
                config.train_size,
                config.seed,
                return_col=config.target_col,
            )
        )

    sanity_report.extend(
        validate_backtest_results(classification_results, "Classification with SCFM")
    )
    sanity_report.extend(
        validate_backtest_results(
            classification_results_no_scfm, "Classification without SCFM"
        )
    )
    sanity_report.raise_if_errors()

    classifier_rows = [
        {
            "model": "Majority-class baseline",
            "family": "Baseline",
            "features": "constant",
            "n_preds": len(df_model) - config.train_size,
            "DA": majority_baseline,
            "balanced_accuracy": 0.5,
        }
    ]
    for model_key in CLASSIFIER_MODELS:
        row_with = evaluate_classifier_backtest(
            classification_results[model_key],
            CLASSIFIER_LABELS[model_key],
        )
        row_with.update({"family": "Classifier", "features": "with SCFM"})
        classifier_rows.append(row_with)

        row_without = evaluate_classifier_backtest(
            classification_results_no_scfm[model_key],
            CLASSIFIER_LABELS[model_key],
        )
        row_without.update(
            {"family": "Classifier", "features": "without SCFM"}
        )
        classifier_rows.append(row_without)

    classifier_df = (
        pd.DataFrame(classifier_rows)
        .sort_values(
            ["DA", "balanced_accuracy"],
            ascending=[False, False],
            na_position="last",
        )
        .reset_index(drop=True)
    )
    classifier_df.to_csv(
        config.output_dir / "classification_model_comparison.csv",
        index=False,
    )

    dimensionality = fit_dimensionality_models(
        df_model,
        feature_cols,
        config.output_dir,
        config.seed,
    )
    results_pca = {}
    results_svd = {}
    for model_key in REGRESSION_MODELS:
        results_pca[model_key] = rolling_window_backtest_with_reduction(
            df_model,
            config.target_col,
            feature_cols,
            model_key,
            config.train_size,
            config.seed,
            dimensionality["n_components"],
            use_svd=False,
        )
        results_svd[model_key] = rolling_window_backtest_with_reduction(
            df_model,
            config.target_col,
            feature_cols,
            model_key,
            config.train_size,
            config.seed,
            dimensionality["n_components"],
            use_svd=True,
        )

    sanity_report.extend(validate_backtest_results(results_pca, "PCA regression"))
    sanity_report.extend(validate_backtest_results(results_svd, "SVD regression"))
    sanity_report.raise_if_errors()

    dim_rows = []
    for model_key in REGRESSION_MODELS:
        raw_metrics = evaluate_regression_backtest(
            results[model_key], REGRESSION_LABELS[model_key]
        )
        pca_metrics = evaluate_regression_backtest(
            results_pca[model_key], REGRESSION_LABELS[model_key]
        )
        svd_metrics = evaluate_regression_backtest(
            results_svd[model_key], REGRESSION_LABELS[model_key]
        )
        dim_rows.append(
            {
                "model": REGRESSION_LABELS[model_key],
                "DA Raw": raw_metrics["DA"],
                "DA PCA": pca_metrics["DA"],
                "DA SVD": svd_metrics["DA"],
                "RMSE Raw": raw_metrics["RMSE"],
                "RMSE PCA": pca_metrics["RMSE"],
                "RMSE SVD": svd_metrics["RMSE"],
                "MAE Raw": raw_metrics["MAE"],
                "MAE PCA": pca_metrics["MAE"],
                "MAE SVD": svd_metrics["MAE"],
            }
        )
    dimensionality_comparison = pd.DataFrame(dim_rows)
    dimensionality_comparison.to_csv(
        config.output_dir / "pca_svd_model_comparison.csv",
        index=False,
    )

    best_key = max(
        REGRESSION_MODELS,
        key=lambda key: results_no_scfm[key]["correct_direction"].mean(),
    )
    best_name = REGRESSION_LABELS[best_key]
    best_backtest = results_no_scfm[best_key]

    bootstrap = block_bootstrap_da(
        best_backtest["correct_direction"],
        baseline_da=majority_baseline,
        block_size=6,
        seed=config.seed,
    )
    pd.DataFrame(
        [
            {
                "model": best_name,
                "da": bootstrap[0],
                "baseline_da": bootstrap[1],
                "ci_low": bootstrap[2],
                "ci_high": bootstrap[3],
                "p_value": bootstrap[4],
            }
        ]
    ).to_csv(config.output_dir / "bootstrap_results.csv", index=False)

    strategy_df, performance_df = simulate_strategy(
        best_backtest,
        best_name,
        df_model,
        config.train_size,
        config.target_col,
        config.transaction_cost,
    )
    strategy_df.to_csv(config.output_dir / "trading_strategy.csv", index=False)
    performance_df.to_csv(
        config.output_dir / "trading_performance.csv",
        index=False,
    )

    figure_paths = save_all_figures(
        output_dir=config.output_dir,
        comparison=comparison,
        df_model=df_model,
        majority_baseline=majority_baseline,
        train_size=config.train_size,
        target_col=config.target_col,
        best_backtest=best_backtest,
        best_model_name=best_name,
        classifier_comparison=classifier_df,
        classification_results=classification_results,
        classification_results_no_scfm=classification_results_no_scfm,
        classifier_labels=CLASSIFIER_LABELS,
        pca_diagnostics=dimensionality,
        feature_cols=feature_cols,
        strategy_df=strategy_df,
    )

    sanity_report.extend(
        validate_output_files(
            config.output_dir,
            [
                "df_model_final.csv",
                "df_model_standard_scaled_full_sample.csv",
                "model_comparison.csv",
                "direction_only_model_ranking.csv",
                "classification_model_comparison.csv",
                "pca_svd_model_comparison.csv",
                "bootstrap_results.csv",
                "trading_strategy.csv",
                "trading_performance.csv",
            ],
        )
    )
    sanity_report.raise_if_errors()
    sanity_report.print_warnings()

    return {
        "df_model": df_model,
        "feature_cols": feature_cols,
        "feature_cols_no_scfm": feature_cols_no_scfm,
        "baseline": majority_baseline,
        "regression_comparison": comparison,
        "classification_comparison": classifier_df,
        "best_model": best_name,
        "best_backtest": best_backtest,
        "figure_paths": figure_paths,
        "strategy": strategy_df,
        "trading_performance": performance_df,
    }


def main() -> None:
    """Run the pipeline using default folders."""
    config = ProjectConfig(
        data_dir=Path("datasets"),
        output_dir=Path("outputs"),
    )
    artifacts = run_pipeline(config)
    df_model = artifacts["df_model"]
    print("Pipeline complete.")
    print(
        f"Study period: {df_model['date'].min().date()} to "
        f"{df_model['date'].max().date()}"
    )
    print(f"Best model: {artifacts['best_model']}")
    print(f"Outputs written to: {config.output_dir.resolve()}")


if __name__ == "__main__":
    main()
