"""Project-wide configuration for the TSAD regime score analysis."""

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = ROOT_DIR / "models"


ASSETS = ("SPY", "QQQ")
FEATURE_COLUMNS = (
    "log_return",
    "high_low_range",
    "open_close_return",
    "volume_change",
    "rolling_volatility",
)

REGIME_NAMES = {
    0: "Bull / Uptrend",
    1: "Choppy / Correction",
    2: "Crisis / Bear Market",
}

SPLIT_DATES = {
    "train_end": "2015-12-31",
    "valid_end": "2019-12-31",
}

DEFAULT_LOOKBACK = 20
RANDOM_STATE = 42
