"""Command-line entry point for the CNO forecasting pipeline."""

from pathlib import Path

from cno_forecasting import ProjectConfig, run_pipeline


def main() -> None:
    """Run the forecasting pipeline with the default project folders."""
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
    print(f"Figures written to: {(config.output_dir / 'figures').resolve()}")
    print(f"Figures exported: {len(artifacts.get('figure_paths', []))}")


if __name__ == "__main__":
    main()
