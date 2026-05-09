"""Prediction-based TSAD model: linear forecasting with Ridge regression."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import Ridge

from src.config import MODELS_DIR, RANDOM_STATE
from src.data_utils import make_prediction_dataset, normalize_score_by_train


MODEL_DIR = MODELS_DIR / "prediction"


def run(prepared, lookback: int):
    """Train a forecaster and return point-wise prediction error scores."""

    x, y, meta = make_prediction_dataset(prepared, lookback)
    train_mask = meta["Split"].eq("train").to_numpy()

    model = Ridge(alpha=1.0, random_state=RANDOM_STATE)
    model.fit(x[train_mask], y[train_mask])

    pred = model.predict(x)
    scores = np.mean((y - pred) ** 2, axis=1)

    score_frame = meta.copy()
    score_frame["Model"] = "prediction_ridge"
    score_frame["score"] = scores
    score_frame = normalize_score_by_train(score_frame)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_DIR / f"{prepared.asset}_ridge_forecaster.joblib")
    score_frame.to_csv(MODEL_DIR / f"{prepared.asset}_scores.csv", index=False)

    return score_frame
