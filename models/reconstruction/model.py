"""Reconstruction-based TSAD model: MLP autoencoder."""

from __future__ import annotations

import joblib
import numpy as np
from sklearn.neural_network import MLPRegressor

from src.config import MODELS_DIR, RANDOM_STATE
from src.data_utils import make_window_dataset, normalize_score_by_train


MODEL_DIR = MODELS_DIR / "reconstruction"


def run(prepared, lookback: int):
    """Train an MLP to reconstruct each window and score reconstruction error."""

    x, meta = make_window_dataset(prepared, lookback)
    train_mask = meta["Split"].eq("train").to_numpy()

    # The network is deliberately compact so it runs on a normal laptop while
    # still forcing a low-dimensional bottleneck representation.
    model = MLPRegressor(
        hidden_layer_sizes=(64, 16, 64),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=128,
        learning_rate_init=1e-3,
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=20,
        random_state=RANDOM_STATE,
        verbose=False,
    )
    model.fit(x[train_mask], x[train_mask])

    recon = model.predict(x)
    scores = np.mean((x - recon) ** 2, axis=1)

    score_frame = meta.copy()
    score_frame["Model"] = "reconstruction_mlp_ae"
    score_frame["score"] = scores
    score_frame = normalize_score_by_train(score_frame)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_DIR / f"{prepared.asset}_mlp_autoencoder.joblib")
    score_frame.to_csv(MODEL_DIR / f"{prepared.asset}_scores.csv", index=False)

    return score_frame
