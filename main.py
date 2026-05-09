"""Run the SPY/QQQ regime-wise TSAD anomaly score analysis.

Usage:
    python main.py

Outputs:
    models/<model_name>/*.joblib          trained model weights/artifacts
    models/<model_name>/*_scores.csv      model-level score files
    results/all_model_scores.csv          combined scores
    results/regime_score_summary.csv      descriptive statistics by regime
    results/regime_score_deltas.csv       Regime 1/2 score increases vs Regime 0
    results/figures/*.png                 boxplots, bar chart, time-series plots
"""

from __future__ import annotations

import argparse
import os
import warnings

# Avoid a noisy Windows/joblib physical-core probe in paths with non-ASCII text.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from models.density.model import run as run_density
from models.prediction.model import run as run_prediction
from models.reconstruction.model import run as run_reconstruction
from src.analysis import save_outputs
from src.config import ASSETS, DEFAULT_LOOKBACK
from src.data_utils import prepare_asset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SPY/QQQ TSAD regime score comparison")
    parser.add_argument("--lookback", type=int, default=DEFAULT_LOOKBACK, help="Sliding window length")
    parser.add_argument(
        "--skip-reconstruction",
        action="store_true",
        help="Skip the MLP autoencoder if a faster smoke run is needed",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    all_scores = []
    for asset in ASSETS:
        print(f"[{asset}] loading data and building features")
        prepared = prepare_asset(asset=asset, lookback=args.lookback)

        print(f"[{asset}] training prediction model")
        all_scores.append(run_prediction(prepared, lookback=args.lookback))

        if not args.skip_reconstruction:
            print(f"[{asset}] training reconstruction model")
            all_scores.append(run_reconstruction(prepared, lookback=args.lookback))

        print(f"[{asset}] training density model")
        all_scores.append(run_density(prepared, lookback=args.lookback))

    combined = pd.concat(all_scores, ignore_index=True)
    save_outputs(combined)
    print("Done. Results saved under results/ and model artifacts saved under models/.")


if __name__ == "__main__":
    main()
