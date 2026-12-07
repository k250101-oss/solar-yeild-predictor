import json
from pathlib import Path
import sys

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import SolarProjectService

FIG_DIR = ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def build_fig1_multisite_climatology(df: pd.DataFrame) -> None:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.month
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    palette = {
        "Karachi": "#D97706",
        "Lahore": "#2563EB",
        "Islamabad": "#059669",
        "Quetta": "#7C3AED",
        "Multan": "#DC2626",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.35, 1.0]})
    monthly = df.groupby(["city", "month"])["shortwave_radiation_sum"].mean().unstack(0)
    for city in ["Quetta", "Karachi", "Multan", "Lahore", "Islamabad"]:
        ls = "--" if city == "Multan" else "-"
        lw = 2.2 if city in ("Karachi", "Multan") else 1.7
        label = f"{city} (Held-out)" if city == "Multan" else city
        ax1.plot(range(1, 13), monthly[city], marker="o", markersize=4, linewidth=lw, linestyle=ls, color=palette[city], label=label)

    ax1.set_xticks(range(1, 13))
    ax1.set_xticklabels(month_names)
    ax1.set_ylabel("Mean Daily Shortwave Radiation (MJ/m²)")
    ax1.set_title("A. Monthly Solar Radiation Profile Across 5 Sites (2021-2025)")
    ax1.grid(True, alpha=0.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=8.3, loc="lower center", ncol=2)

    site_stats = (
        df.groupby("city")[["normalized_yield_kwh_kwp", "wind_speed_ms"]]
        .mean()
        .reindex(["Quetta", "Karachi", "Multan", "Islamabad", "Lahore"])
    )
    y_pos = np.arange(len(site_stats))
    bars = ax2.barh(
        y_pos,
        site_stats["normalized_yield_kwh_kwp"],
        color=[palette[c] for c in site_stats.index],
        height=0.55,
        alpha=0.9,
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f"{c}\n(Wind {site_stats.loc[c, 'wind_speed_ms']:.2f} m/s)" for c in site_stats.index], fontsize=8.5)
    ax2.set_xlabel("Mean Normalized PV Yield (kWh / kWp / day)")
    ax2.set_title("B. Mean Specific Yield & Cooling Wind Speed")
    ax2.set_xlim(0, 5.1)
    ax2.grid(True, axis="x", alpha=0.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for bar, val in zip(bars, site_stats["normalized_yield_kwh_kwp"]):
        ax2.text(val + 0.08, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=8.5, fontweight="bold", color="#1E293B")

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig1_multisite_climatology.png")
    plt.close(fig)


def build_fig2_karachi_forecast(metrics: dict) -> None:
    preds = pd.DataFrame(metrics["test_predictions"])
    preds["date"] = pd.to_datetime(preds["date"])
    preds["abs_err"] = (preds["actual_radiation"] - preds["predicted_radiation"]).abs()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.2, 5.0), sharex=True, gridspec_kw={"height_ratios": [2.4, 1.0]})
    ax1.plot(preds["date"], preds["actual_radiation"], color="#0F172A", linewidth=1.2, alpha=0.85, label="Actual Radiation (Open-Meteo)")
    ax1.plot(preds["date"], preds["predicted_radiation"], color="#EA580C", linewidth=1.3, alpha=0.92, label="Gradient Boosting Prediction (ClearSkyRatioRegressor)")
    ax1.fill_between(preds["date"], preds["actual_radiation"], preds["predicted_radiation"], color="#F97316", alpha=0.16)
    ax1.set_ylabel("Radiation (MJ/m²)")
    ax1.set_title("Karachi 2025 Hold-Out Test Year: Actual vs. Predicted Daily Solar Radiation")
    ax1.grid(True, alpha=0.75)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, loc="upper right", fontsize=8.8)

    kr_stats = next(item for item in metrics["residuals"]["by_site"] if item["group"] == "Karachi")
    ov = metrics["regression_models"]["Gradient Boosting"]
    ax1.text(
        0.015,
        0.08,
        f"4-City Test MAE: {ov['mae']:.4f} MJ/m² (R² = {ov['r2']:.4f})   |   Karachi 2025 MAE: {kr_stats['mae']:.3f} MJ/m² (R² = {kr_stats['r2']:.3f})",
        transform=ax1.transAxes,
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFF7ED", "edgecolor": "#FDBA74"},
    )

    ax2.bar(preds["date"], preds["abs_err"], width=1.1, color="#2563EB", alpha=0.72)
    ax2.axhline(kr_stats["mae"], color="#DC2626", linestyle="--", linewidth=1.1, label=f"Karachi Mean Abs Error ({kr_stats['mae']:.3f} MJ/m²)")
    ax2.set_ylabel("|Error| (MJ/m²)")
    ax2.xaxis.set_major_locator(mdates.MonthLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax2.grid(True, alpha=0.75)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, loc="upper right", fontsize=8.3)

    fig.tight_layout(pad=1.2)
    fig.savefig(FIG_DIR / "fig2_karachi_2025_forecast.png")
    plt.close(fig)


def build_fig3_models_and_confusion(metrics: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.25, 1.0]})

    reg_names = [
        "Day-of-Year Mean",
        "Persistence (t = t-1)",
        "Linear Regression",
        "Ridge (alpha=10)",
        "Gradient Boosting",
    ]
    test_mae = [
        metrics["baselines"]["regression"]["Day-of-Year Historical Mean"]["mae"],
        metrics["baselines"]["regression"]["Persistence (Tomorrow = Today)"]["mae"],
        metrics["regression_models"]["Linear Regression"]["mae"],
        metrics["regression_models"]["Ridge (alpha=10.0)"]["mae"],
        metrics["regression_models"]["Gradient Boosting"]["mae"],
    ]
    unseen_mae = [
        metrics["unseen_baselines"]["regression"]["Day-of-Year Historical Mean"]["mae"],
        metrics["unseen_baselines"]["regression"]["Persistence (Tomorrow = Today)"]["mae"],
        metrics["unseen_regression_models"]["Linear Regression"]["mae"],
        metrics["unseen_regression_models"]["Ridge (alpha=10.0)"]["mae"],
        metrics["unseen_regression_models"]["Gradient Boosting"]["mae"],
    ]
    x = np.arange(len(reg_names))
    w = 0.36
    b1 = ax1.bar(x - w / 2, test_mae, width=w, color="#2563EB", label="2025 4-City Test (n=1,460)")
    b2 = ax1.bar(x + w / 2, unseen_mae, width=w, color="#F59E0B", label="2025 Unseen Multan (n=365)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(reg_names, rotation=18, ha="right", fontsize=8.3)
    ax1.set_ylabel("Mean Absolute Error (MJ/m², lower is better)")
    ax1.set_title("A. Regression MAE: Models vs. Baselines")
    ax1.set_ylim(0, 3.35)
    ax1.grid(True, axis="y", alpha=0.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=8.2, loc="upper right")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.05, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)

    cm = np.array(metrics["classification_models"]["Gradient Boosting"]["confusion_matrix"], dtype=float)
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
    labels = ["Poor", "OK", "Good"]
    im = ax2.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    ax2.set_xticks(range(3))
    ax2.set_yticks(range(3))
    ax2.set_xticklabels(labels)
    ax2.set_yticklabels(labels)
    ax2.set_xlabel("Predicted Class (Calibrated HGB)")
    ax2.set_ylabel("Actual Seasonal Class")
    acc = metrics["classification_models"]["Gradient Boosting"]["accuracy"] * 100.0
    f1 = metrics["classification_models"]["Gradient Boosting"]["f1_macro"]
    ax2.set_title(f"B. Calibrated HGB Confusion Matrix\n(Accuracy = {acc:.2f}%, Macro F1 = {f1:.3f})")
    for i in range(3):
        for j in range(3):
            color = "#FFFFFF" if cm_pct[i, j] > 55 else "#0F172A"
            ax2.text(j, i, f"{int(cm[i, j])}\n({cm_pct[i, j]:.1f}%)", ha="center", va="center", color=color, fontsize=8.8, fontweight="bold")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="Row Recall (%)")

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig3_models_and_confusion.png")
    plt.close(fig)


def build_fig4_residual_diagnostics(metrics: dict) -> None:
    res = metrics["residuals"]
    panels = [
        ("by_season", "A. By Season (2025 All 5 Sites)", "#0284C7"),
        ("by_sky", "B. By Sky Regime (Today Cloud)", "#7C3AED"),
        ("by_site", "C. By City (Multan Held-Out)", "#059669"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.9))
    for ax, (key, title, col) in zip(axes, panels):
        rows = res[key]
        groups = [r["group"].replace(" (<25%)", "\n(<25%)").replace(" (>60%)", "\n(>60%)") for r in rows]
        maes = [r["mae"] for r in rows]
        biases = [r["bias"] for r in rows]
        r2s = [r["r2"] for r in rows]
        x = np.arange(len(groups))
        colors = ["#DC2626" if "Multan" in g or "Cloudy" in g or "Monsoon" in g else col for g in groups]
        bars = ax.bar(x, maes, width=0.55, color=colors, alpha=0.88)
        ax.set_xticks(x)
        ax.set_xticklabels(groups, fontsize=8.0)
        ax.set_ylabel("MAE (MJ/m²)")
        ax.set_title(title, fontsize=9.8)
        ax.set_ylim(0, max(maes) * 1.32)
        ax.grid(True, axis="y", alpha=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for bar, mae_v, bias_v, r2_v in zip(bars, maes, biases, r2s):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                mae_v + 0.04,
                f"{mae_v:.2f}\n(R² {r2_v:.2f})",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color="#1E293B",
            )
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                0.08,
                f"bias\n{bias_v:+.2f}",
                ha="center",
                va="bottom",
                fontsize=6.9,
                color="#FFFFFF",
                fontweight="bold",
            )

    fig.tight_layout(pad=1.4)
    fig.savefig(FIG_DIR / "fig4_residual_diagnostics.png")
    plt.close(fig)


def build_fig5_score_vision_attention(bootstrap: dict, df: pd.DataFrame) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.2, 4.0), gridspec_kw={"width_ratios": [1.15, 1.15, 1.0]})

    scatter = pd.DataFrame(bootstrap["score_validation"]["validation_scatter"])
    ax1.scatter(scatter["actual_score"], scatter["predicted_score"], c="#2563EB", alpha=0.78, s=26, edgecolors="#FFFFFF", linewidth=0.4)
    ax1.plot([0, 100], [0, 100], linestyle="--", color="#64748B", linewidth=1.1, label="Perfect Agreement (y = x)")
    sel = bootstrap["score_validation"]["selected"]
    ax1.set_xlim(0, 102)
    ax1.set_ylim(0, 102)
    ax1.set_xlabel("Actual Solar Day Score (0-100)")
    ax1.set_ylabel("Predicted Solar Day Score (0-100)")
    ax1.set_title("A. Solar Day Score Validation\n(Weather-Adjusted 0.50/0.35/0.15)")
    ax1.grid(True, alpha=0.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=8.0, loc="upper left")
    ax1.text(
        0.06,
        0.74,
        f"r = {sel['pred_vs_actual_score_corr']:.4f}\nScore MAE = {sel['score_mae']:.2f}",
        transform=ax1.transAxes,
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#EFF6FF", "edgecolor": "#93C5FD"},
    )

    kr = df[df["city"] == "Karachi"].copy()
    kr["date"] = pd.to_datetime(kr["date"])
    kr["year"] = kr["date"].dt.year
    kr["month"] = kr["date"].dt.month
    mat = kr.groupby(["year", "month"])["shortwave_radiation_sum"].mean().unstack()
    im2 = ax2.imshow(mat.values, cmap="turbo", aspect="auto")
    ax2.set_yticks(range(len(mat.index)))
    ax2.set_yticklabels(mat.index.astype(str), fontsize=8.2)
    ax2.set_xticks(range(12))
    ax2.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"], fontsize=8.0)
    ax2.set_xlabel("Month")
    ax2.set_title("B. OpenCV TURBO Solar Grid\n(Batch Tensor (5, 64, 64, 3))")
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04, label="MJ/m²")

    att = bootstrap["attention"]
    tokens = att["tokens"]
    weights = np.array(att["attention_weights"], dtype=float)
    im3 = ax3.imshow(weights, cmap="YlOrRd", vmin=0.0, vmax=float(weights.max()))
    ax3.set_xticks(range(len(tokens)))
    ax3.set_yticks(range(len(tokens)))
    ax3.set_xticklabels(tokens, rotation=40, ha="right", fontsize=7.5)
    ax3.set_yticklabels(tokens, fontsize=7.5)
    ax3.set_title("C. Self-Attention Matrix\n(d_model=16, d_k=8)")
    fig.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04, label="Weight")

    fig.tight_layout(pad=1.3)
    fig.savefig(FIG_DIR / "fig5_score_vision_attention.png")
    plt.close(fig)


def main() -> None:
    set_style()
    with (ROOT / "models" / "metrics.json").open("r", encoding="utf-8") as handle:
        metrics = json.load(handle)
    df = pd.read_csv(ROOT / "data" / "processed" / "multisite_weather_clean.csv")
    service = SolarProjectService()
    bootstrap = service.get_bootstrap_data()

    build_fig1_multisite_climatology(df)
    build_fig2_karachi_forecast(metrics)
    build_fig3_models_and_confusion(metrics)
    build_fig4_residual_diagnostics(metrics)
    build_fig5_score_vision_attention(bootstrap, df)
    print("Generated 5 figures in:", FIG_DIR)


if __name__ == "__main__":
    main()
