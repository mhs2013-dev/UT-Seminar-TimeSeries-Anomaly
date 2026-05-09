"""Summary tables and figures for regime-wise anomaly score comparison."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, REGIME_NAMES, RESULTS_DIR


def save_outputs(scores: pd.DataFrame) -> None:
    """Persist combined scores, summary tables, and core comparison figures."""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    scores = scores.copy()
    scores["RegimeName"] = scores["Regime"].map(REGIME_NAMES)
    scores.to_csv(RESULTS_DIR / "all_model_scores.csv", index=False)

    summary = make_regime_summary(scores)
    deltas = make_regime_deltas(summary)
    summary.to_csv(RESULTS_DIR / "regime_score_summary.csv", index=False)
    deltas.to_csv(RESULTS_DIR / "regime_score_deltas.csv", index=False)

    save_boxplots(scores)
    save_mean_barplot(summary)
    save_delta_heatmap(deltas)
    save_asset_delta_comparison(deltas)
    save_timeseries_plots(scores)


def make_regime_summary(scores: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics by asset, model, split, and regime."""

    grouped = scores.groupby(["Asset", "Model", "Split", "Regime", "RegimeName"], observed=True)
    summary = grouped["score_z"].agg(
        count="count",
        mean="mean",
        median="median",
        std="std",
        q25=lambda s: s.quantile(0.25),
        q75=lambda s: s.quantile(0.75),
    )
    summary = summary.reset_index()
    summary["iqr"] = summary["q75"] - summary["q25"]
    return summary


def make_regime_deltas(summary: pd.DataFrame) -> pd.DataFrame:
    """Compare mean normalized score increases against Regime 0."""

    test_summary = summary[summary["Split"].eq("test")]
    pivot = test_summary.pivot_table(
        index=["Asset", "Model"],
        columns="Regime",
        values="mean",
        aggfunc="first",
    ).reset_index()

    for regime in (0, 1, 2):
        if regime not in pivot.columns:
            pivot[regime] = pd.NA

    pivot["delta_1_minus_0"] = pivot[1] - pivot[0]
    pivot["delta_2_minus_0"] = pivot[2] - pivot[0]
    return pivot.rename(columns={0: "regime_0_mean", 1: "regime_1_mean", 2: "regime_2_mean"})


def save_boxplots(scores: pd.DataFrame) -> None:
    """Save Regime-wise score distribution boxplots for each asset."""

    for asset, asset_scores in scores.groupby("Asset"):
        plt.figure(figsize=(12, 6))
        sns.boxplot(
            data=asset_scores,
            x="RegimeName",
            y="score_z",
            hue="Model",
            showfliers=False,
        )
        plt.title(f"{asset} normalized anomaly score by regime")
        plt.xlabel("Regime")
        plt.ylabel("Train-normalized anomaly score")
        plt.xticks(rotation=10)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"{asset}_regime_boxplot.png", dpi=180)
        plt.close()


def save_mean_barplot(summary: pd.DataFrame) -> None:
    """Save test-period mean score comparison across models/regimes."""

    test_summary = summary[summary["Split"].eq("test")]
    plt.figure(figsize=(13, 6))
    sns.barplot(
        data=test_summary,
        x="Model",
        y="mean",
        hue="RegimeName",
        errorbar=None,
    )
    plt.title("Test-period mean normalized anomaly score by model and regime")
    plt.xlabel("Model")
    plt.ylabel("Mean train-normalized anomaly score")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "test_mean_score_by_model_regime.png", dpi=180)
    plt.close()


def save_delta_heatmap(deltas: pd.DataFrame) -> None:
    """Save a compact heatmap of Regime 2 sensitivity by asset and model."""

    heatmap_data = deltas.pivot(index="Model", columns="Asset", values="delta_2_minus_0")
    plt.figure(figsize=(8, 4.8))
    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        linewidths=0.5,
        cbar_kws={"label": "Regime 2 mean score - Regime 0 mean score"},
    )
    plt.title("Crisis sensitivity: normalized score delta (Regime 2 - Regime 0)")
    plt.xlabel("Asset")
    plt.ylabel("Model")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "test_delta_2_minus_0_heatmap.png", dpi=180)
    plt.close()


def save_asset_delta_comparison(deltas: pd.DataFrame) -> None:
    """Save SPY vs QQQ comparison for Regime 1/2 score deltas."""

    plot_data = deltas.melt(
        id_vars=["Asset", "Model"],
        value_vars=["delta_1_minus_0", "delta_2_minus_0"],
        var_name="Delta",
        value_name="ScoreDelta",
    )
    plot_data["Delta"] = plot_data["Delta"].map(
        {
            "delta_1_minus_0": "Regime 1 - Regime 0",
            "delta_2_minus_0": "Regime 2 - Regime 0",
        }
    )

    grid = sns.catplot(
        data=plot_data,
        kind="bar",
        x="Model",
        y="ScoreDelta",
        hue="Asset",
        col="Delta",
        errorbar=None,
        height=4.8,
        aspect=1.15,
        sharey=False,
    )
    grid.set_axis_labels("Model", "Mean normalized score delta")
    grid.set_titles("{col_name}")
    for ax in grid.axes.flat:
        ax.tick_params(axis="x", rotation=18)
        ax.grid(axis="y", alpha=0.2)
    grid.figure.tight_layout()
    grid.figure.savefig(FIGURES_DIR / "asset_delta_comparison.png", dpi=180)
    plt.close(grid.figure)


def save_timeseries_plots(scores: pd.DataFrame) -> None:
    """Save date-wise score plots; Regime is encoded by background color."""

    colors = {0: "#e9f5e9", 1: "#fff3cf", 2: "#f7d7d7"}
    for asset, asset_scores in scores.groupby("Asset"):
        for model, model_scores in asset_scores.groupby("Model"):
            model_scores = model_scores.sort_values("Date")
            plt.figure(figsize=(14, 5))
            ax = plt.gca()

            # Shade consecutive same-regime spans to visually align score spikes
            # with market regimes without using Regime as a model input.
            span_start = None
            prev_regime = None
            prev_date = None
            for _, row in model_scores.iterrows():
                if prev_regime is None:
                    span_start = row["Date"]
                    prev_regime = row["Regime"]
                elif row["Regime"] != prev_regime:
                    ax.axvspan(span_start, prev_date, color=colors[prev_regime], alpha=0.55, linewidth=0)
                    span_start = row["Date"]
                    prev_regime = row["Regime"]
                prev_date = row["Date"]
            if prev_regime is not None:
                ax.axvspan(span_start, prev_date, color=colors[prev_regime], alpha=0.55, linewidth=0)

            ax.plot(model_scores["Date"], model_scores["score_z"], color="#1f2937", linewidth=0.9)
            ax.set_title(f"{asset} {model} anomaly score over time")
            ax.set_xlabel("Date")
            ax.set_ylabel("Train-normalized anomaly score")
            ax.grid(alpha=0.2)
            plt.tight_layout()
            plt.savefig(FIGURES_DIR / f"{asset}_{model}_timeseries.png", dpi=180)
            plt.close()
