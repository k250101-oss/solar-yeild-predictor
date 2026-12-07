from dataclasses import dataclass
from typing import Any

import numpy as np


MJ_PER_KWH = 3.6


@dataclass(frozen=True)
class ScoreWeights:
    name: str
    radiation: float
    cloud: float
    thermal: float


WEIGHT_CANDIDATES = [
    ScoreWeights("Radiation-Focused", 0.70, 0.20, 0.10),
    ScoreWeights("Balanced", 0.60, 0.25, 0.15),
    ScoreWeights("Weather-Adjusted", 0.50, 0.35, 0.15),
]


class SolarScoreCalculator:
    def __init__(
        self,
        train_radiation: list[float] | np.ndarray,
        train_doy: list[int] | np.ndarray | None = None,
    ) -> None:
        self.train_radiation = np.asarray(train_radiation, dtype=float)
        self.train_radiation_sorted = np.sort(self.train_radiation)
        self.train_doy = np.asarray(train_doy, dtype=int) if train_doy is not None else None

    def _seasonal_reference(self, target_doy: int | None) -> np.ndarray:
        if target_doy is None or self.train_doy is None or len(self.train_doy) != len(self.train_radiation):
            return self.train_radiation_sorted
        diff = np.abs(self.train_doy - int(target_doy))
        circular_diff = np.minimum(diff, 365 - diff)
        subset = self.train_radiation[circular_diff <= 15]
        if len(subset) < 20:
            return self.train_radiation_sorted
        return np.sort(subset)

    def compute_components(
        self,
        radiation_mj: float,
        cloud_cover: float,
        temperature_mean: float,
        target_doy: int | None = None,
    ) -> dict[str, float]:
        if radiation_mj < 0:
            raise ValueError("Radiation cannot be negative.")
        clipped_cloud = float(np.clip(cloud_cover, 0.0, 100.0))
        ref = self._seasonal_reference(target_doy)
        idx = int(np.searchsorted(ref, radiation_mj, side="right"))
        rad_pct = 100.0 * idx / max(len(ref), 1)
        cloud_score = 100.0 - clipped_cloud
        heat_penalty = float(np.clip((temperature_mean - 25.0) * 3.5, 0.0, 100.0))
        thermal_score = 100.0 - heat_penalty
        return {
            "radiation_percentile": round(rad_pct, 2),
            "cloud_clarity": round(cloud_score, 2),
            "thermal_comfort": round(thermal_score, 2),
            "heat_penalty": round(heat_penalty, 2),
        }

    def compute_score(
        self,
        radiation_mj: float,
        cloud_cover: float,
        temperature_mean: float,
        weights: ScoreWeights = WEIGHT_CANDIDATES[1],
        target_doy: int | None = None,
    ) -> dict[str, Any]:
        components = self.compute_components(
            radiation_mj,
            cloud_cover,
            temperature_mean,
            target_doy=target_doy,
        )
        score = (
            weights.radiation * components["radiation_percentile"]
            + weights.cloud * components["cloud_clarity"]
            + weights.thermal * components["thermal_comfort"]
        )
        score = round(float(np.clip(score, 0.0, 100.0)), 1)
        return {
            "score": score,
            "grade": self.score_to_grade(score),
            "weights": {
                "name": weights.name,
                "radiation": weights.radiation,
                "cloud": weights.cloud,
                "thermal": weights.thermal,
            },
            "components": components,
        }

    @staticmethod
    def score_to_grade(score: float) -> str:
        if score >= 70.0:
            return "Good"
        if score >= 45.0:
            return "OK"
        return "Poor"

    def evaluate_weight_candidates(
        self,
        actual_radiation: np.ndarray,
        predicted_radiation: np.ndarray,
        cloud_cover: np.ndarray,
        temperature_mean: np.ndarray,
        panel_kw: float = 5.0,
        performance_ratio: float = 0.78,
        dates: list[str] | None = None,
        day_of_year: np.ndarray | None = None,
    ) -> dict[str, Any]:
        actual_energy = np.array(
            [
                estimate_daily_kwh(float(r), panel_kw=panel_kw, performance_ratio=performance_ratio)
                for r in actual_radiation
            ],
            dtype=float,
        )

        doys = (
            [int(d) for d in day_of_year]
            if day_of_year is not None
            else [None for _ in range(len(actual_radiation))]
        )

        comparisons: list[dict[str, Any]] = []
        best_entry: dict[str, Any] | None = None
        best_scatter: list[dict[str, Any]] = []

        for weights in WEIGHT_CANDIDATES:
            pred_scores = np.array(
                [
                    self.compute_score(float(pr), float(cl), float(tm), weights, target_doy=doy)["score"]
                    for pr, cl, tm, doy in zip(predicted_radiation, cloud_cover, temperature_mean, doys)
                ],
                dtype=float,
            )
            act_scores = np.array(
                [
                    self.compute_score(float(ar), float(cl), float(tm), weights, target_doy=doy)["score"]
                    for ar, cl, tm, doy in zip(actual_radiation, cloud_cover, temperature_mean, doys)
                ],
                dtype=float,
            )

            energy_corr = float(np.corrcoef(pred_scores, actual_energy)[0, 1])
            score_corr = float(np.corrcoef(pred_scores, act_scores)[0, 1])
            score_mae = float(np.mean(np.abs(pred_scores - act_scores)))

            entry = {
                "name": weights.name,
                "weights": {
                    "radiation": weights.radiation,
                    "cloud": weights.cloud,
                    "thermal": weights.thermal,
                },
                "energy_correlation": round(energy_corr, 4),
                "pred_vs_actual_score_corr": round(score_corr, 4),
                "score_mae": round(score_mae, 2),
            }
            comparisons.append(entry)

            if best_entry is None or entry["energy_correlation"] > best_entry["energy_correlation"]:
                best_entry = entry
                step = max(1, len(pred_scores) // 120)
                best_scatter = [
                    {
                        "date": dates[i] if dates else str(i),
                        "predicted_score": round(float(pred_scores[i]), 1),
                        "actual_score": round(float(act_scores[i]), 1),
                        "actual_energy_kwh": round(float(actual_energy[i]), 2),
                    }
                    for i in range(0, len(pred_scores), step)
                ]

        return {
            "candidates": comparisons,
            "selected": best_entry,
            "validation_scatter": best_scatter,
        }


def estimate_daily_kwh(
    radiation_mj: float,
    panel_kw: float,
    performance_ratio: float = 0.78,
) -> float:
    if radiation_mj < 0:
        raise ValueError("Radiation must be non-negative.")
    if panel_kw <= 0:
        raise ValueError("Panel capacity (kW) must be positive.")
    if not (0.0 < performance_ratio <= 1.0):
        raise ValueError("Performance ratio must be between 0 and 1.")
    peak_sun_hours = radiation_mj / MJ_PER_KWH
    return peak_sun_hours * panel_kw * performance_ratio


def calculate_energy_and_payback(
    predicted_radiation_mj: float,
    historical_mean_radiation_mj: float,
    panel_kw: float,
    system_cost: float,
    electricity_price: float,
    performance_ratio: float = 0.78,
    predicted_class: str = "OK",
    score: float = 60.0,
    currency: str = "PKR",
    cloud_cover: float = 25.0,
    temperature_mean: float = 25.0,
    daily_kwh_override: float | None = None,
) -> dict[str, Any]:
    if system_cost <= 0:
        raise ValueError("System cost must be positive.")
    if electricity_price <= 0:
        raise ValueError("Electricity price must be positive.")

    daily_kwh = (
        daily_kwh_override
        if daily_kwh_override is not None
        else estimate_daily_kwh(predicted_radiation_mj, panel_kw, performance_ratio)
    )
    daily_savings = daily_kwh * electricity_price

    mean_daily_kwh = estimate_daily_kwh(historical_mean_radiation_mj, panel_kw, performance_ratio * 0.96)
    annual_kwh = mean_daily_kwh * 365.0
    annual_savings = annual_kwh * electricity_price
    payback_years = system_cost / annual_savings
    annual_roi_pct = (annual_savings / system_cost) * 100.0

    recommendation = _build_recommendation(
        predicted_class=predicted_class,
        score=score,
        daily_kwh=daily_kwh,
        payback_years=payback_years,
        cloud_cover=cloud_cover,
        temperature_mean=temperature_mean,
    )

    return {
        "peak_sun_hours": round(predicted_radiation_mj / MJ_PER_KWH, 2),
        "tomorrow_kwh": round(daily_kwh, 2),
        "tomorrow_savings": round(daily_savings, 2),
        "annual_kwh": round(annual_kwh, 1),
        "annual_savings": round(annual_savings, 2),
        "payback_years": round(payback_years, 2),
        "annual_roi_percent": round(annual_roi_pct, 1),
        "currency": currency,
        "recommendation": recommendation,
    }


def _build_recommendation(
    predicted_class: str,
    score: float,
    daily_kwh: float,
    payback_years: float,
    cloud_cover: float = 25.0,
    temperature_mean: float = 25.0,
) -> str:
    if predicted_class == "Good" or score >= 70.0:
        outlook = (
            f"Strong solar conditions tomorrow ({daily_kwh:.1f} kWh expected). "
            "Ideal for running high-load appliances during peak midday hours."
        )
    elif predicted_class == "OK" or score >= 45.0:
        if cloud_cover >= 50.0:
            cause = "with moderate cloud cover"
        elif temperature_mean >= 34.0:
            cause = "with warm ambient temperatures"
        else:
            cause = "with light haze or seasonal sun angle"
        outlook = (
            f"Moderate solar yield expected tomorrow ({daily_kwh:.1f} kWh, {cause}). "
            "Shift heavy loads to peak noon hours to maximize self-consumption."
        )
    else:
        if cloud_cover >= 50.0:
            cause = "heavy cloud cover"
        elif temperature_mean >= 35.0:
            cause = "high thermal losses and atmospheric haze"
        else:
            cause = "atmospheric haze, dust, or low winter sun angle"
        outlook = (
            f"Low solar yield expected tomorrow ({daily_kwh:.1f} kWh) due to {cause}. "
            "Conserve battery reserve and defer heavy discretionary loads."
        )

    economics = (
        f"Long-term system outlook: based on this location's multi-year archive, "
        f"estimated break-even is {payback_years:.1f} years."
    )
    return f"{outlook} {economics}"
