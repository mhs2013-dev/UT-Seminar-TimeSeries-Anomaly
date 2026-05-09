"""Density-based TSAD model: PCA representation followed by Gaussian Mixture."""

from __future__ import annotations

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline

from src.config import MODELS_DIR, RANDOM_STATE
from src.data_utils import make_window_dataset, normalize_score_by_train


MODEL_DIR = MODELS_DIR / "density"


def run(prepared, lookback: int):
    """Train PCA+GMM and score each window by negative log likelihood."""

    x, meta = make_window_dataset(prepared, lookback)
    train_mask = meta["Split"].eq("train").to_numpy()

    n_components = min(10, x.shape[1], max(1, train_mask.sum() - 1))
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    gmm = GaussianMixture(
        n_components=4,
        covariance_type="full",
        reg_covar=1e-5,
        random_state=RANDOM_STATE,
        n_init=3,
    )

    z_train = pca.fit_transform(x[train_mask])
    gmm.fit(z_train)
    z_all = pca.transform(x)
    scores = -gmm.score_samples(z_all)

    score_frame = meta.copy()
    score_frame["Model"] = "density_pca_gmm"
    score_frame["score"] = scores
    score_frame = normalize_score_by_train(score_frame)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(Pipeline([("pca", pca), ("gmm", gmm)]), MODEL_DIR / f"{prepared.asset}_pca_gmm.joblib")
    score_frame.to_csv(MODEL_DIR / f"{prepared.asset}_scores.csv", index=False)

    return score_frame
