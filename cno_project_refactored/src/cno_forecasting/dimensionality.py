"""PCA and SVD analysis utilities."""

from typing import List

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.utils.extmath import randomized_svd


def fit_dimensionality_models(
    df_model: pd.DataFrame,
    feature_cols: List[str],
    output_dir,
    seed: int = 42,
) -> dict:
    """Fit full-sample PCA/SVD diagnostics and save component tables."""
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(df_model[feature_cols].values)
    n_features = x_scaled.shape[1]
    n_svd_show = min(n_features, 20)

    svd = TruncatedSVD(n_components=n_svd_show, random_state=seed)
    svd.fit(x_scaled)

    _, sigma, _ = randomized_svd(
        x_scaled,
        n_components=n_svd_show,
        random_state=seed,
    )

    pca = PCA(random_state=seed)
    pca.fit(x_scaled)
    pca_var = pca.explained_variance_ratio_
    pca_cumvar = np.cumsum(pca_var)
    n_components = int(np.searchsorted(pca_cumvar, 0.95)) + 1

    pd.DataFrame(
        pca.components_,
        columns=feature_cols,
        index=[f"PC{i + 1}" for i in range(len(pca.components_))],
    ).to_csv(output_dir / "pca_component_loadings.csv")

    pd.DataFrame(
        {
            "component": range(1, len(pca_var) + 1),
            "explained_variance_ratio": pca_var,
            "cumulative_variance": pca_cumvar,
            "singular_value": np.append(
                sigma,
                [np.nan] * (len(pca_var) - len(sigma)),
            ),
        }
    ).to_csv(output_dir / "pca_variance_table.csv", index=False)

    return {
        "pca": pca,
        "svd": svd,
        "pca_var": pca_var,
        "pca_cumvar": pca_cumvar,
        "n_components": n_components,
    }
