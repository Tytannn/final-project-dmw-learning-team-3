"""Project configuration for the CNO forecasting pipeline."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectConfig:
    """Centralized configuration values used across the project."""

    start_date: str = "2010-05-01"
    kappa: float = 0.63
    n_lags: int = 4
    train_size: int = 48
    seed: int = 42
    data_dir: Path = Path("datasets")
    output_dir: Path = Path("outputs")
    target_col: str = "target_next_cno_log_return"
    direction_col: str = "target_next_cno_direction"
    transaction_cost: float = 0.002


REGRESSION_MODELS = [
    "linear",
    "ridge",
    "lasso",
    "knn_reg",
    "svm_reg",
    "dt_reg",
    "rf_reg",
    "gbm_reg",
    "xgb",
]

REGRESSION_LABELS = {
    "linear": "Linear Regression",
    "ridge": "Ridge Regression",
    "lasso": "Lasso Regression",
    "knn_reg": "KNN Regressor",
    "svm_reg": "SVM Regressor",
    "dt_reg": "Decision Tree Regressor",
    "rf_reg": "Random Forest Regressor",
    "gbm_reg": "GBM Regressor",
    "xgb": "XGBoost Regressor",
}

CLASSIFIER_MODELS = [
    "logit",
    "knn_clf",
    "svm_clf",
    "dt_clf",
    "rf_clf",
    "gbm_clf",
    "xgb_clf",
]

CLASSIFIER_LABELS = {
    "logit": "Logistic Regression",
    "knn_clf": "KNN Classifier",
    "svm_clf": "SVM Classifier",
    "dt_clf": "Decision Tree Classifier",
    "rf_clf": "Random Forest Classifier",
    "gbm_clf": "GBM Classifier",
    "xgb_clf": "XGBoost Classifier",
}
