"""Plotting utilities for the CNO forecasting pipeline."""

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .backtesting import create_naive_persistence_baseline


def _prepare_figure_dir(output_dir: Path) -> Path:
    """Create and return the figure output directory."""
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    return figure_dir


def _save_current_figure(path: Path, dpi: int = 150) -> Path:
    """Save the active Matplotlib figure and close it."""
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()
    return path


def plot_directional_accuracy_comparison(
    comparison: pd.DataFrame,
    df_model: pd.DataFrame,
    majority_baseline: float,
    train_size: int,
    target_col: str,
    output_dir: Path,
) -> Path:
    """Save the with-SCFM versus without-SCFM DA comparison plot."""
    figure_dir = _prepare_figure_dir(output_dir)
    naive_backtest = create_naive_persistence_baseline(
        df_model,
        train_size=train_size,
        target_col=target_col,
    )
    naive_baseline_da = naive_backtest["correct_direction"].mean()

    plot_df = comparison[
        ~comparison["model"].isin(
            ["Naive baseline", "Majority-class baseline"]
        )
    ].copy()

    fig, ax = plt.subplots(figsize=(13, 8))
    x_values = np.arange(len(plot_df))
    bar_width = 0.38

    bars_with = ax.barh(
        x_values + bar_width / 2,
        plot_df["da_with"],
        bar_width,
        label="With SCFM",
        color="#2E75B6",
        alpha=0.85,
    )
    bars_without = ax.barh(
        x_values - bar_width / 2,
        plot_df["da_without"],
        bar_width,
        label="Without SCFM",
        color="#C55A11",
        alpha=0.85,
    )

    ax.axvline(
        majority_baseline,
        color="black",
        linestyle="--",
        linewidth=2.5,
        alpha=0.85,
        label=f"Majority baseline ({majority_baseline:.1%})",
    )
    ax.axvline(
        naive_baseline_da,
        color="gray",
        linestyle=":",
        linewidth=2.0,
        alpha=0.85,
        label=f"Naive persistence ({naive_baseline_da:.1%})",
    )

    ax.set_yticks(x_values)
    ax.set_yticklabels(plot_df["model"], fontsize=10)
    ax.set_xlabel("Directional Accuracy", fontsize=11)
    ax.set_title(
        "Figure 1: Rolling-Window Directional Accuracy — "
        "All Models With vs Without Explicit SCFM Features",
        fontsize=13,
        fontweight="bold",
    )
    ax.legend(fontsize=10)
    ax.set_xlim(0.38, 0.82)

    for bar, da_value in zip(bars_with, plot_df["da_with"]):
        ax.text(
            bar.get_width() + 0.003,
            bar.get_y() + bar.get_height() / 2,
            f"{da_value:.1%}",
            va="center",
            fontsize=8,
            color="#2E75B6",
        )
    for bar, da_value in zip(bars_without, plot_df["da_without"]):
        ax.text(
            bar.get_width() + 0.003,
            bar.get_y() + bar.get_height() / 2,
            f"{da_value:.1%}",
            va="center",
            fontsize=8,
            color="#C55A11",
        )

    return _save_current_figure(figure_dir / "figure1_da_comparison.png")


def plot_actual_vs_predicted(
    best_backtest: pd.DataFrame,
    best_model_name: str,
    output_dir: Path,
) -> Path:
    """Save the best model actual-versus-predicted return plot."""
    figure_dir = _prepare_figure_dir(output_dir)
    best_da = best_backtest["correct_direction"].mean()

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    axes[0].plot(
        best_backtest["date"],
        best_backtest["actual"],
        label="Actual",
        color="#2E75B6",
        linewidth=1.8,
    )
    axes[0].plot(
        best_backtest["date"],
        best_backtest["predicted"],
        label="Predicted",
        color="#C55A11",
        linewidth=1.8,
        alpha=0.85,
    )
    axes[0].axhline(0, color="gray", linestyle="--", linewidth=0.8)
    axes[0].set_title(
        "Figure 2: Actual vs Predicted CNO Log Returns — "
        f"{best_model_name} (DA={best_da:.2%})",
        fontsize=12,
        fontweight="bold",
    )
    axes[0].set_ylabel("Next-month CNO log return")
    axes[0].legend()

    correct_colors = [
        "#1a9850" if is_correct else "#d73027"
        for is_correct in best_backtest["correct_direction"]
    ]
    axes[1].bar(
        best_backtest["date"],
        best_backtest["actual"],
        color=correct_colors,
        alpha=0.7,
        width=20,
    )
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_title(
        "Figure 3: Monthly Actual Returns "
        "(green = correctly predicted direction)",
        fontsize=12,
        fontweight="bold",
    )
    axes[1].set_ylabel("Actual log return")
    axes[1].set_xlabel("Date")

    return _save_current_figure(
        figure_dir / "figure2_actual_vs_predicted.png"
    )


def plot_best_classifier_probabilities(
    classifier_comparison: pd.DataFrame,
    classification_results: Mapping[str, pd.DataFrame],
    classification_results_no_scfm: Mapping[str, pd.DataFrame],
    classifier_labels: Mapping[str, str],
    output_dir: Path,
) -> Path | None:
    """Save the best classifier probability plot, if classifiers exist."""
    classifier_rows = classifier_comparison[
        classifier_comparison["family"] == "Classifier"
    ]
    if classifier_rows.empty:
        return None

    figure_dir = _prepare_figure_dir(output_dir)
    best_row = classifier_rows.iloc[0]
    label_to_key = {label: key for key, label in classifier_labels.items()}
    best_key = label_to_key[best_row["model"]]
    if best_row["features"] == "with SCFM":
        best_backtest = classification_results[best_key]
    else:
        best_backtest = classification_results_no_scfm[best_key]

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(
        best_backtest["date"],
        best_backtest["pred_prob_up"],
        linewidth=1.8,
        label="Predicted probability of BUY",
    )
    ax.axhline(
        0.5,
        color="gray",
        linestyle="--",
        linewidth=1.0,
        label="Decision threshold",
    )

    correct = best_backtest["correct_direction"].astype(bool)
    ax.scatter(
        best_backtest.loc[correct, "date"],
        best_backtest.loc[correct, "pred_prob_up"],
        s=20,
        label="Correct direction",
    )
    ax.scatter(
        best_backtest.loc[~correct, "date"],
        best_backtest.loc[~correct, "pred_prob_up"],
        s=20,
        marker="x",
        label="Wrong direction",
    )

    ax.set_title(
        "Best Classification Model — "
        f"{best_row['model']} ({best_row['features']})"
    )
    ax.set_ylabel("P(BUY)")
    ax.set_xlabel("Date")
    ax.legend()

    return _save_current_figure(
        figure_dir / "figure_classification_best_model_probabilities.png"
    )


def plot_pca_diagnostics(
    pca_var: Sequence[float],
    pca_cumvar: Sequence[float],
    pca_components: np.ndarray,
    feature_cols: Sequence[str],
    output_dir: Path,
) -> list[Path]:
    """Save PCA scree and loadings heatmap figures."""
    figure_dir = _prepare_figure_dir(output_dir)
    paths = []
    n_show = min(len(pca_var), 20)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].bar(
        range(1, n_show + 1),
        np.asarray(pca_var[:n_show]) * 100,
        color="#2E75B6",
        alpha=0.85,
        edgecolor="white",
    )
    axes[0].set_xlabel("Component")
    axes[0].set_ylabel("Variance explained (%)")
    axes[0].set_title("Scree Plot — PCA (with SCFM)")

    axes[1].plot(
        range(1, n_show + 1),
        np.asarray(pca_cumvar[:n_show]) * 100,
        marker="o",
        color="#2E75B6",
        linewidth=2,
    )
    for threshold, linestyle, label in [
        (0.80, "--", "80%"),
        (0.90, ":", "90%"),
        (0.95, "-.", "95%"),
    ]:
        axes[1].axhline(
            threshold * 100,
            linestyle=linestyle,
            color="gray",
            linewidth=1,
            label=label,
        )
    axes[1].set_xlabel("Number of components")
    axes[1].set_ylabel("Cumulative variance (%)")
    axes[1].set_title("Cumulative Variance — PCA (with SCFM)")
    axes[1].legend(title="Threshold")
    paths.append(_save_current_figure(figure_dir / "pca_scree_plot.png", dpi=300))

    n_loadings = min(5, pca_components.shape[0])
    loadings = pd.DataFrame(
        pca_components[:n_loadings],
        columns=feature_cols,
        index=[f"PC{i + 1}" for i in range(n_loadings)],
    )

    fig, ax = plt.subplots(figsize=(14, 3))
    heatmap = ax.imshow(
        loadings.values,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
    )
    ax.set_xticks(range(len(feature_cols)))
    ax.set_xticklabels(feature_cols, rotation=90, fontsize=8)
    ax.set_yticks(range(n_loadings))
    ax.set_yticklabels([f"PC{i + 1}" for i in range(n_loadings)])
    ax.set_title("PCA Component Loadings (PC1-PC5) — With SCFM")
    plt.colorbar(heatmap, ax=ax, shrink=0.8)
    paths.append(
        _save_current_figure(figure_dir / "pca_loadings_heatmap.png", dpi=300)
    )

    return paths


def plot_trading_strategy(
    strategy_df: pd.DataFrame,
    best_model_name: str,
    output_dir: Path,
) -> Path:
    """Save cumulative and monthly return plots for the strategy."""
    figure_dir = _prepare_figure_dir(output_dir)
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    axes[0].plot(
        strategy_df["date"],
        strategy_df["model_eq"],
        label=f"{best_model_name} Signal (net TC)",
        color="#2E75B6",
        linewidth=2,
    )
    axes[0].plot(
        strategy_df["date"],
        strategy_df["naive_eq"],
        label="Naive Persistence Signal (net TC)",
        color="#F39C12",
        linewidth=2,
        linestyle="--",
    )
    axes[0].plot(
        strategy_df["date"],
        strategy_df["bah_eq"],
        label="Buy and Hold",
        color="gray",
        linewidth=1.5,
        linestyle=":",
    )
    axes[0].axhline(1, color="black", linewidth=0.8, linestyle="--")
    axes[0].set_title(
        "Figure 5: Cumulative Returns — "
        f"{best_model_name} Signal vs Naive Baseline",
        fontsize=12,
        fontweight="bold",
    )
    axes[0].set_ylabel("Growth of $1")
    axes[0].legend()

    bar_colors = [
        "#1a9850" if value > 0 else "#d73027"
        for value in strategy_df["model_net_ret"]
    ]
    axes[1].bar(
        strategy_df["date"],
        strategy_df["model_net_ret"],
        color=bar_colors,
        alpha=0.7,
        width=20,
    )
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_title(
        f"Figure 6: Monthly Net Returns — {best_model_name} Signal",
        fontsize=12,
        fontweight="bold",
    )
    axes[1].set_ylabel("Log Return")
    axes[1].set_xlabel("Date")

    return _save_current_figure(figure_dir / "figure5_trading_strategy.png")


def save_all_figures(
    *,
    output_dir: Path,
    comparison: pd.DataFrame,
    df_model: pd.DataFrame,
    majority_baseline: float,
    train_size: int,
    target_col: str,
    best_backtest: pd.DataFrame,
    best_model_name: str,
    classifier_comparison: pd.DataFrame,
    classification_results: Mapping[str, pd.DataFrame],
    classification_results_no_scfm: Mapping[str, pd.DataFrame],
    classifier_labels: Mapping[str, str],
    pca_diagnostics: Mapping[str, object],
    feature_cols: Sequence[str],
    strategy_df: pd.DataFrame,
) -> list[Path]:
    """Save every figure produced by the original notebook workflow."""
    figure_paths: list[Path] = []
    figure_paths.append(
        plot_directional_accuracy_comparison(
            comparison,
            df_model,
            majority_baseline,
            train_size,
            target_col,
            output_dir,
        )
    )
    figure_paths.append(
        plot_actual_vs_predicted(best_backtest, best_model_name, output_dir)
    )
    classifier_path = plot_best_classifier_probabilities(
        classifier_comparison,
        classification_results,
        classification_results_no_scfm,
        classifier_labels,
        output_dir,
    )
    if classifier_path is not None:
        figure_paths.append(classifier_path)

    pca = pca_diagnostics["pca"]
    figure_paths.extend(
        plot_pca_diagnostics(
            pca_diagnostics["pca_var"],
            pca_diagnostics["pca_cumvar"],
            pca.components_,
            feature_cols,
            output_dir,
        )
    )
    figure_paths.append(
        plot_trading_strategy(strategy_df, best_model_name, output_dir)
    )
    return figure_paths
