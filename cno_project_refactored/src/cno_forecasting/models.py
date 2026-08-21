"""Model factories for regression and classification experiments."""

from typing import Any

import xgboost as xgb
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def get_regression_model(model_type: str, seed: int = 42) -> Any:
    """Return a configured regression model by key."""
    models = {
        "xgb": xgb.XGBRegressor(
            n_estimators=150,
            max_depth=2,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            min_child_weight=5,
            objective="reg:squarederror",
            random_state=seed,
            verbosity=0,
        ),
        "linear": LinearRegression(),
        "ridge": Ridge(alpha=1.0),
        "lasso": Lasso(alpha=0.01, max_iter=10000),
        "knn_reg": KNeighborsRegressor(n_neighbors=5, weights="distance"),
        "svm_reg": SVR(kernel="rbf", C=1.0, epsilon=0.01),
        "dt_reg": DecisionTreeRegressor(
            max_depth=3,
            min_samples_leaf=5,
            random_state=seed,
        ),
        "rf_reg": RandomForestRegressor(
            n_estimators=100,
            max_depth=3,
            min_samples_leaf=5,
            random_state=seed,
        ),
        "gbm_reg": GradientBoostingRegressor(
            n_estimators=100,
            max_depth=2,
            learning_rate=0.05,
            subsample=0.8,
            random_state=seed,
        ),
    }
    if model_type not in models:
        raise ValueError(f"Unknown regression model type: {model_type!r}")
    return models[model_type]


def get_classifier(model_type: str, y_train, seed: int = 42) -> Any:
    """Return a configured binary classifier by key."""
    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    scale_pos_weight = neg / pos if pos > 0 else 1.0

    models = {
        "logit": LogisticRegression(
            penalty="l2",
            C=1.0,
            solver="liblinear",
            class_weight="balanced",
            random_state=seed,
        ),
        "knn_clf": KNeighborsClassifier(n_neighbors=5, weights="distance"),
        "svm_clf": SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=seed,
        ),
        "dt_clf": DecisionTreeClassifier(
            max_depth=3,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=seed,
        ),
        "rf_clf": RandomForestClassifier(
            n_estimators=300,
            max_depth=3,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        ),
        "gbm_clf": GradientBoostingClassifier(
            n_estimators=100,
            max_depth=2,
            learning_rate=0.05,
            subsample=0.8,
            random_state=seed,
        ),
        "xgb_clf": xgb.XGBClassifier(
            n_estimators=150,
            max_depth=2,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            min_child_weight=5,
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=scale_pos_weight,
            random_state=seed,
            verbosity=0,
        ),
    }
    if model_type not in models:
        raise ValueError(f"Unknown classifier model type: {model_type!r}")
    return models[model_type]
