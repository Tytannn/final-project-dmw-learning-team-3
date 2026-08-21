````markdown
# CNO Forecasting Refactor

This project converts the original notebooks into a modular, documented Python script package.
The refactor targets the rubric items for PEP 8 compliance, documentation, modularization, and minimal redundancy. Please find the original notebooks in the notebooks folder.

## Directory layout

```text
cno_project_refactored/
├── README.md
├── requirements.txt
├── environment.yml
├── pyproject.toml
├── datasets/
│   └── .gitkeep
├── outputs/
│   └── .gitkeep
├── notebooks/
│   ├── CNO_Report_original.ipynb
│   └── api_original.ipynb
├── scripts/
│   ├── run_pipeline.py
│   └── scrape_oni.py
└── src/
    └── cno_forecasting/
        ├── __init__.py
        ├── backtesting.py
        ├── config.py
        ├── data.py
        ├── dimensionality.py
        ├── evaluation.py
        ├── features.py
        ├── models.py
        ├── oni_scraper.py
        ├── pipeline.py
        ├── strategy.py
        ├── validation.py
        └── visualization.py
````

## First run

From the repository root, move into the refactored project folder:

```bash
cd cno_project_refactored
```

Install the project in editable mode:

```bash
python -m pip install -e .
```

This lets Python find the `cno_forecasting` package without manually setting `PYTHONPATH`.

## Where to put files

Place the required raw CSV files in `datasets/`:

```text
datasets/
├── cno_export_prices.csv
├── coconut_production.csv
├── copra_farmgate.csv
├── cpo_futures.csv
├── oni_monthly.csv
└── usd_php.csv
```

## Optional: Generate ONI data

Run this only if `datasets/oni_monthly.csv` is missing:

```bash
python scripts/scrape_oni.py
```

This creates:

```text
datasets/oni_monthly.csv
```

## Run the full modeling pipeline

After the required CSV files are inside `datasets/`, run:

```bash
python scripts/run_pipeline.py
```

Generated CSV result tables are written to:

```text
outputs/
```

Generated figures are written to:

```text
outputs/figures/
```

## Conda environment option

If using Conda, create and activate the environment with:

```bash
conda env create -f environment.yml
conda activate cno-forecasting
python scripts/run_pipeline.py
```

The environment file installs the project in editable mode, so `PYTHONPATH=src` is not required.

## Git Bash note

If you already ran:

```bash
python -m pip install -e .
```

then run scripts normally:

```bash
python scripts/run_pipeline.py
```

Only use this form if you did **not** install the project in editable mode:

```bash
PYTHONPATH=src python scripts/run_pipeline.py
```

## PowerShell note

PowerShell does not support this syntax:

```bash
PYTHONPATH=src python scripts/run_pipeline.py
```

If the project has not been installed with `python -m pip install -e .`, use:

```powershell
$env:PYTHONPATH="src"
python scripts/run_pipeline.py
```

or:

```powershell
$env:PYTHONPATH="src"; python scripts/run_pipeline.py
```

The preferred PowerShell method is still:

```powershell
python -m pip install -e .
python scripts/run_pipeline.py
```

## Common path errors

If you see:

```text
ModuleNotFoundError: No module named 'cno_forecasting'
```

then Python cannot find the package inside `src/`.

Fix it by running from the project root and installing the project:

```bash
cd cno_project_refactored
python -m pip install -e .
python scripts/run_pipeline.py
```

If you see:

```text
can't open file '.../scripts/run_pipeline.py': [Errno 2] No such file or directory
```

then your current folder does not contain `scripts/run_pipeline.py`.

Find the file with:

```bash
find . -name run_pipeline.py
```

Then move into the folder that contains:

```text
pyproject.toml
src/
scripts/
datasets/
outputs/
```

## Module responsibilities

* `config.py`: constants, labels, and centralized project configuration.
* `data.py`: raw CSV loading and cleaning.
* `features.py`: lag construction, SCFM construction, targets, and feature lists.
* `models.py`: model factory functions for regressors and classifiers.
* `backtesting.py`: rolling-window backtests and naive baseline logic.
* `evaluation.py`: regression, classification, and bootstrap metrics.
* `dimensionality.py`: PCA/SVD diagnostics and component export.
* `strategy.py`: trading strategy simulation.
* `oni_scraper.py`: NOAA ONI scraping from the smaller API notebook.
* `validation.py`: input, modeling-frame, backtest, and output-file sanity checks.
* `visualization.py`: figure generation and export.
* `pipeline.py`: orchestration layer that ties the modules together.

## Figure outputs

Running `scripts/run_pipeline.py` recreates the notebook figures and writes them to:

```text
outputs/figures/
├── figure1_da_comparison.png
├── figure2_actual_vs_predicted.png
├── figure_classification_best_model_probabilities.png
├── pca_scree_plot.png
├── pca_loadings_heatmap.png
└── figure5_trading_strategy.png
```

The CSV result tables are written directly under `outputs/`.

## Sanity checks

The pipeline runs sanity checks before and after the main modeling stages.

Fatal problems stop the run with a clear message:

```text
Sanity checks failed:
```

Non-fatal issues are printed as:

```text
Sanity check warnings:
```

The checks cover:

* Required folders and CSV files.
* Required raw columns for each dataset.
* Empty datasets and invalid dates.
* Cleaned dataset numeric validity and coverage.
* Final modeling frame size.
* Duplicate dates.
* Missing values.
* Infinite values.
* Feature availability.
* Binary target validity.
* Backtest result validity.
* Expected CSV output file creation.

The validation logic lives in:

```text
src/cno_forecasting/validation.py
```

## Refactor notes

* Notebook cells were split by responsibility instead of execution order.
* Repeated model evaluation and backtest logic was moved into reusable functions.
* Paths and modeling constants were centralized in `ProjectConfig`.
* Each public function has a docstring.
* The notebooks are retained in `notebooks/` only as source references.
* Figures are exported as image files instead of being displayed inline like in Jupyter.
* Result tables are exported as CSV files instead of relying on notebook display behavior.
