"""Data loading, feature engineering, and time-window helpers.

This project does not use Regime as a training target. Regime is kept only as
an analysis label for comparing anomaly score distributions after scoring.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import DATA_DIR, FEATURE_COLUMNS, SPLIT_DATES


@dataclass
class PreparedAsset:
    """Container for one asset after feature engineering and scaling."""

    asset: str
    frame: pd.DataFrame
    scaled_features: np.ndarray
    scaler: StandardScaler


def load_asset(asset: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load an OHLCV CSV and enforce the expected column order/types."""

    path = data_dir / f"{asset}.csv"
    df = pd.read_csv(path, parse_dates=["Date"])
    required = {"Date", "Open", "High", "Low", "Close", "Volume", "Regime"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

    return df.sort_values("Date").reset_index(drop=True)


def add_market_features(df: pd.DataFrame, volatility_window: int = 20) -> pd.DataFrame:
    """Create return/volatility features suitable for financial time series.

    Raw price levels are intentionally not used because their long-term trend
    can dominate anomaly scores. The features below focus on daily movement,
    intraday range, volume shift, and recent volatility.
    """

    out = df.copy()
    close = out["Close"].astype(float)
    open_ = out["Open"].astype(float)
    volume = out["Volume"].astype(float).clip(lower=1.0)

    out["log_return"] = np.log(close / close.shift(1))
    out["high_low_range"] = (out["High"] - out["Low"]) / close
    out["open_close_return"] = (close - open_) / open_
    out["volume_change"] = np.log(volume / volume.shift(1))
    out["rolling_volatility"] = out["log_return"].rolling(volatility_window).std()

    feature_df = out.dropna(subset=list(FEATURE_COLUMNS)).reset_index(drop=True)
    return feature_df


def assign_time_split(dates: pd.Series) -> pd.Series:
    """Assign train/validation/test by chronological date."""

    train_end = pd.Timestamp(SPLIT_DATES["train_end"])
    valid_end = pd.Timestamp(SPLIT_DATES["valid_end"])
    split = np.where(dates <= train_end, "train", np.where(dates <= valid_end, "valid", "test"))
    return pd.Series(split, index=dates.index, name="Split")


def prepare_asset(asset: str, lookback: int) -> PreparedAsset:
    """Load, featurize, split, and scale one asset.

    The scaler is fit only on train dates and then applied to all dates to avoid
    future leakage into validation/test scores.
    """

    df = add_market_features(load_asset(asset))
    df["Split"] = assign_time_split(df["Date"])

    train_mask = df["Split"].eq("train")
    scaler = StandardScaler()
    scaler.fit(df.loc[train_mask, FEATURE_COLUMNS])
    scaled = scaler.transform(df.loc[:, FEATURE_COLUMNS])

    if len(df) <= lookback:
        raise ValueError(f"{asset} has too few rows for lookback={lookback}")

    return PreparedAsset(asset=asset, frame=df, scaled_features=scaled, scaler=scaler)


def make_prediction_dataset(prepared: PreparedAsset, lookback: int) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Build windows X[t-lookback:t] -> x[t] for forecasting-based scoring."""

    values = prepared.scaled_features
    rows, targets, meta = [], [], []

    for target_idx in range(lookback, len(values)):
        rows.append(values[target_idx - lookback : target_idx].reshape(-1))
        targets.append(values[target_idx])
        meta.append(_meta_row(prepared, target_idx))

    return np.asarray(rows), np.asarray(targets), pd.DataFrame(meta)


def make_window_dataset(prepared: PreparedAsset, lookback: int) -> tuple[np.ndarray, pd.DataFrame]:
    """Build windows X[t-lookback+1:t] for reconstruction/density scoring."""

    values = prepared.scaled_features
    rows, meta = [], []

    for end_idx in range(lookback - 1, len(values)):
        rows.append(values[end_idx - lookback + 1 : end_idx + 1].reshape(-1))
        meta.append(_meta_row(prepared, end_idx))

    return np.asarray(rows), pd.DataFrame(meta)


def _meta_row(prepared: PreparedAsset, row_idx: int) -> dict:
    """Metadata attached to each score so plots and summaries can align dates."""

    row = prepared.frame.iloc[row_idx]
    return {
        "Asset": prepared.asset,
        "Date": row["Date"],
        "Regime": int(row["Regime"]),
        "Split": row["Split"],
    }


def normalize_score_by_train(score_frame: pd.DataFrame) -> pd.DataFrame:
    """Add train-based z-score normalization for cross-model comparison."""

    out = score_frame.copy()
    train_scores = out.loc[out["Split"].eq("train"), "score"]
    mean = float(train_scores.mean())
    std = float(train_scores.std(ddof=0))
    if not np.isfinite(std) or std == 0.0:
        std = 1.0

    out["score_z"] = (out["score"] - mean) / std
    out["train_score_mean"] = mean
    out["train_score_std"] = std
    return out
