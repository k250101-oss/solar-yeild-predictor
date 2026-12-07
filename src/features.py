from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score

from src.config import SiteConfig
from src.data_pipeline import (
    compute_clear_sky_radiation_mj,
    compute_normalized_specific_yield,
    compute_solar_geometry,
)


BASE_FEATURE_VARS = [
    "shortwave_radiation_sum",
    "cloud_cover_mean",
    "temperature_2m_mean",
    "temperature_2m_max",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "clear_sky_index",
    "wind_speed_ms",
    "normalized_yield_kwh_kwp",
    "clr_ratio",
    "yield_clr_ratio",
]

SITE_META_COLS = [
    "latitude",
    "longitude",
    "elevation_m",
    "optimal_tilt_deg",
]

CLASS_LABELS = ["Poor", "OK", "Good"]


@dataclass
class PreparedMultisiteDataset:
    feature_columns: list[str]
    X_train: pd.DataFrame
    y_reg_train: pd.Series
    y_yield_train: pd.Series
    y_cls_train: pd.Series
    X_test: pd.DataFrame
    y_reg_test: pd.Series
    y_yield_test: pd.Series
    y_cls_test: pd.Series
    test_meta: pd.DataFrame
    X_unseen: pd.DataFrame
    y_reg_unseen: pd.Series
    y_yield_unseen: pd.Series
    y_cls_unseen: pd.Series
    unseen_meta: pd.DataFrame
    train_dates: pd.DatetimeIndex
    test_dates: pd.DatetimeIndex
    unseen_dates: pd.DatetimeIndex
    train_doy: np.ndarray
    thresholds: tuple[float, float]
    doy_means: dict[int, float]
    doy_yield_means: dict[int, float]
    baselines: dict[str, Any]
    unseen_baselines: dict[str, Any]


class FeatureEngineer:
    def __init__(self, n_lags: int = 3, roll_window: int = 7) -> None:
        self.n_lags = n_lags
        self.roll_window = roll_window

    def build_site_feature_matrix(self, site_df: pd.DataFrame) -> pd.DataFrame:
        df = site_df.copy()
        if "date" in df.columns:
            df = df.set_index("date")
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()

        lat = float(df["latitude"].iloc[0])
        elev = float(df["elevation_m"].iloc[0])
        astro_clr = compute_clear_sky_radiation_mj(pd.DatetimeIndex(df.index), lat, elev)
        astro_clr_yield = np.maximum((astro_clr / 3.6) * 0.78 * 0.96, 0.2)
        df["clr_ratio"] = np.clip(df["shortwave_radiation_sum"] / np.maximum(astro_clr, 0.5), 0.0, 1.25)
        df["yield_clr_ratio"] = np.clip(df["normalized_yield_kwh_kwp"] / astro_clr_yield, 0.0, 1.25)

        features = pd.DataFrame(index=df.index)
        for lag in range(self.n_lags):
            suffix = f"lag_{lag}"
            for var in BASE_FEATURE_VARS:
                features[f"{var}_{suffix}"] = df[var].shift(lag)

        features["radiation_roll_mean"] = features[
            [f"shortwave_radiation_sum_lag_{i}" for i in range(self.n_lags)]
        ].mean(axis=1)
        features["cloud_roll_mean"] = features[
            [f"cloud_cover_mean_lag_{i}" for i in range(self.n_lags)]
        ].mean(axis=1)
        features["yield_roll_mean"] = features[
            [f"normalized_yield_kwh_kwp_lag_{i}" for i in range(self.n_lags)]
        ].mean(axis=1)
        features["kt_roll_mean"] = features[
            [f"clear_sky_index_lag_{i}" for i in range(self.n_lags)]
        ].mean(axis=1)

        features["cloud_delta_1"] = df["cloud_cover_mean"] - df["cloud_cover_mean"].shift(1)
        features["kt_delta_1"] = df["clear_sky_index"] - df["clear_sky_index"].shift(1)
        features["hum_delta_1"] = df["relative_humidity_2m_mean"] - df["relative_humidity_2m_mean"].shift(1)
        features["temp_delta_1"] = df["temperature_2m_mean"] - df["temperature_2m_mean"].shift(1)

        features["rad_roll7"] = df["shortwave_radiation_sum"].rolling(self.roll_window).mean()
        features["cloud_roll7"] = df["cloud_cover_mean"].rolling(self.roll_window).mean()
        features["kt_roll7"] = df["clear_sky_index"].rolling(self.roll_window).mean()
        features["yield_roll7"] = df["normalized_yield_kwh_kwp"].rolling(self.roll_window).mean()

        target_dates = df.index + pd.Timedelta(days=1)
        doy = target_dates.dayofyear.to_numpy(dtype=float)
        angle = 2.0 * np.pi * doy / 365.25
        features["target_sin_doy"] = np.sin(angle)
        features["target_cos_doy"] = np.cos(angle)

        geom = compute_solar_geometry(pd.DatetimeIndex(target_dates), lat)
        features["target_solar_elevation"] = geom["solar_elevation_noon_deg"].to_numpy()
        features["target_daylight_hours"] = geom["daylight_hours"].to_numpy()

        t_clr = compute_clear_sky_radiation_mj(pd.DatetimeIndex(target_dates), lat, elev)
        features["target_clear_sky_mj"] = t_clr
        features["target_clear_sky_yield"] = np.maximum((t_clr / 3.6) * 0.78 * 0.96, 0.2)

        features["nwp_cloud_t1"] = df["nwp_cloud"].shift(-1)
        features["nwp_temp_t1"] = df["nwp_temp"].shift(-1)
        features["nwp_precip_t1"] = df["nwp_precip"].shift(-1)
        features["nwp_wind_t1"] = df["nwp_wind"].shift(-1)

        for col in SITE_META_COLS:
            features[col] = df[col].astype(float)

        features["city"] = df["city"].astype(str)
        features["held_out"] = df["held_out"].astype(bool)
        features["today_cloud"] = df["cloud_cover_mean"].astype(float)
        features["today_temp"] = df["temperature_2m_mean"].astype(float)
        features["target_doy"] = target_dates.dayofyear
        features["target_date"] = target_dates
        features["target_radiation"] = df["shortwave_radiation_sum"].shift(-1)
        features["target_normalized_yield"] = df["normalized_yield_kwh_kwp"].shift(-1)
        return features

    def build_single_inference_row(
        self,
        recent_three_days: list[dict[str, float]],
        target_date: pd.Timestamp,
        feature_columns: list[str],
        site: SiteConfig | None = None,
        tomorrow_nwp: dict[str, float] | None = None,
    ) -> pd.DataFrame:
        ordered = list(recent_three_days)[-self.roll_window :]
        if len(ordered) < self.roll_window:
            pad = [ordered[0]] * (self.roll_window - len(ordered))
            ordered = pad + ordered

        lat = site.latitude if site else 24.8607
        lon = site.longitude if site else 67.0011
        elev = site.elevation_m if site else 8.0
        tilt = site.optimal_tilt_deg if site else 25.0

        day_dates = pd.DatetimeIndex(
            [target_date - pd.Timedelta(days=self.roll_window - i) for i in range(self.roll_window)]
        )
        day_clrs = compute_clear_sky_radiation_mj(day_dates, lat, elev)
        day_clr_yields = np.maximum((day_clrs / 3.6) * 0.78 * 0.96, 0.2)

        enriched_days: list[dict[str, float]] = []
        for idx, day in enumerate(ordered):
            item = dict(day)
            rad_mj = float(item["shortwave_radiation_sum"])
            psh = rad_mj / 3.6
            wind = float(item.get("wind_speed_ms", 3.5))
            if "clear_sky_index" not in item:
                cloud = float(item["cloud_cover_mean"])
                item["clear_sky_index"] = float(np.clip(1.0 - 0.72 * (cloud / 100.0), 0.1, 1.0))
            if "normalized_yield_kwh_kwp" not in item:
                item["normalized_yield_kwh_kwp"] = float(
                    compute_normalized_specific_yield(
                        peak_sun_hours=np.array([psh]),
                        air_temp_c=np.array([float(item["temperature_2m_mean"])]),
                        wind_speed_ms=np.array([wind]),
                    )[0]
                )
            item["wind_speed_ms"] = wind
            item["clr_ratio"] = float(np.clip(rad_mj / max(float(day_clrs[idx]), 0.5), 0.0, 1.25))
            item["yield_clr_ratio"] = float(
                np.clip(item["normalized_yield_kwh_kwp"] / float(day_clr_yields[idx]), 0.0, 1.25)
            )
            enriched_days.append(item)

        row: dict[str, float] = {}
        for lag in range(self.n_lags):
            day_data = enriched_days[-1 - lag]
            for var in BASE_FEATURE_VARS:
                row[f"{var}_lag_{lag}"] = float(day_data[var])

        row["radiation_roll_mean"] = float(
            np.mean([row[f"shortwave_radiation_sum_lag_{i}"] for i in range(self.n_lags)])
        )
        row["cloud_roll_mean"] = float(
            np.mean([row[f"cloud_cover_mean_lag_{i}"] for i in range(self.n_lags)])
        )
        row["yield_roll_mean"] = float(
            np.mean([row[f"normalized_yield_kwh_kwp_lag_{i}"] for i in range(self.n_lags)])
        )
        row["kt_roll_mean"] = float(
            np.mean([row[f"clear_sky_index_lag_{i}"] for i in range(self.n_lags)])
        )

        today = enriched_days[-1]
        yesterday = enriched_days[-2]
        row["cloud_delta_1"] = float(today["cloud_cover_mean"]) - float(yesterday["cloud_cover_mean"])
        row["kt_delta_1"] = float(today["clear_sky_index"]) - float(yesterday["clear_sky_index"])
        row["hum_delta_1"] = float(today["relative_humidity_2m_mean"]) - float(
            yesterday["relative_humidity_2m_mean"]
        )
        row["temp_delta_1"] = float(today["temperature_2m_mean"]) - float(yesterday["temperature_2m_mean"])

        row["rad_roll7"] = float(np.mean([d["shortwave_radiation_sum"] for d in enriched_days]))
        row["cloud_roll7"] = float(np.mean([d["cloud_cover_mean"] for d in enriched_days]))
        row["kt_roll7"] = float(np.mean([d["clear_sky_index"] for d in enriched_days]))
        row["yield_roll7"] = float(np.mean([d["normalized_yield_kwh_kwp"] for d in enriched_days]))

        doy = float(target_date.dayofyear)
        angle = 2.0 * np.pi * doy / 365.25
        row["target_sin_doy"] = float(np.sin(angle))
        row["target_cos_doy"] = float(np.cos(angle))

        geom = compute_solar_geometry(pd.DatetimeIndex([target_date]), lat)
        row["target_solar_elevation"] = float(geom["solar_elevation_noon_deg"].iloc[0])
        row["target_daylight_hours"] = float(geom["daylight_hours"].iloc[0])

        t_clr = float(compute_clear_sky_radiation_mj(pd.DatetimeIndex([target_date]), lat, elev)[0])
        row["target_clear_sky_mj"] = t_clr
        row["target_clear_sky_yield"] = float(max((t_clr / 3.6) * 0.78 * 0.96, 0.2))

        nwp = tomorrow_nwp or {}
        row["nwp_cloud_t1"] = float(nwp.get("cloud_cover_mean", today["cloud_cover_mean"]))
        row["nwp_temp_t1"] = float(nwp.get("temperature_2m_mean", today["temperature_2m_mean"]))
        row["nwp_precip_t1"] = float(nwp.get("precipitation_sum", today["precipitation_sum"]))
        row["nwp_wind_t1"] = float(nwp.get("wind_speed_10m_max", today["wind_speed_ms"] * 1.4))

        row["latitude"] = float(lat)
        row["longitude"] = float(lon)
        row["elevation_m"] = float(elev)
        row["optimal_tilt_deg"] = float(tilt)

        return pd.DataFrame([[row[col] for col in feature_columns]], columns=feature_columns)

    def prepare_multisite_train_test(
        self,
        multisite_df: pd.DataFrame,
        test_year: int,
    ) -> PreparedMultisiteDataset:
        site_matrices = [
            self.build_site_feature_matrix(group)
            for _, group in multisite_df.groupby("city", sort=False)
        ]
        full = pd.concat(site_matrices, axis=0).dropna().copy()

        non_feature = {
            "city",
            "held_out",
            "today_cloud",
            "today_temp",
            "target_doy",
            "target_date",
            "target_radiation",
            "target_normalized_yield",
        }
        feature_columns = [col for col in full.columns if col not in non_feature]

        target_years = pd.DatetimeIndex(full["target_date"]).year
        in_site = ~full["held_out"]
        out_site = full["held_out"]

        train_df = full.loc[in_site & (target_years < test_year)].sort_values("target_date").copy()
        test_df = full.loc[in_site & (target_years == test_year)].sort_values("target_date").copy()
        unseen_df = full.loc[out_site & (target_years == test_year)].sort_values("target_date").copy()

        train_ratio = np.clip(
            train_df["target_radiation"].to_numpy() / np.maximum(train_df["target_clear_sky_mj"].to_numpy(), 0.5),
            0.0,
            1.25,
        )
        test_ratio = np.clip(
            test_df["target_radiation"].to_numpy() / np.maximum(test_df["target_clear_sky_mj"].to_numpy(), 0.5),
            0.0,
            1.25,
        )
        unseen_ratio = np.clip(
            unseen_df["target_radiation"].to_numpy() / np.maximum(unseen_df["target_clear_sky_mj"].to_numpy(), 0.5),
            0.0,
            1.25,
        )

        q33 = float(np.quantile(train_ratio, 1.0 / 3.0))
        q67 = float(np.quantile(train_ratio, 2.0 / 3.0))
        thresholds = (round(q33, 4), round(q67, 4))

        y_cls_train = self.assign_classes(pd.Series(train_ratio, index=train_df.index), thresholds)
        y_cls_test = self.assign_classes(pd.Series(test_ratio, index=test_df.index), thresholds)
        y_cls_unseen = self.assign_classes(pd.Series(unseen_ratio, index=unseen_df.index), thresholds)

        doy_rad_series = train_df.groupby("target_doy")["target_radiation"].mean()
        doy_yield_series = train_df.groupby("target_doy")["target_normalized_yield"].mean()
        global_rad_mean = float(train_df["target_radiation"].mean())
        global_yield_mean = float(train_df["target_normalized_yield"].mean())
        doy_means = {int(k): float(v) for k, v in doy_rad_series.items()}
        doy_yield_means = {int(k): float(v) for k, v in doy_yield_series.items()}

        baselines = self._compute_baselines(
            train_y_cls=y_cls_train,
            eval_df=test_df,
            eval_y_cls=y_cls_test,
            doy_means=doy_means,
            doy_yield_means=doy_yield_means,
            global_rad_mean=global_rad_mean,
            global_yield_mean=global_yield_mean,
        )
        unseen_baselines = self._compute_baselines(
            train_y_cls=y_cls_train,
            eval_df=unseen_df,
            eval_y_cls=y_cls_unseen,
            doy_means=doy_means,
            doy_yield_means=doy_yield_means,
            global_rad_mean=global_rad_mean,
            global_yield_mean=global_yield_mean,
        )

        meta_cols = ["target_date", "city", "today_cloud", "today_temp"]

        return PreparedMultisiteDataset(
            feature_columns=feature_columns,
            X_train=train_df[feature_columns].reset_index(drop=True),
            y_reg_train=train_df["target_radiation"].reset_index(drop=True),
            y_yield_train=train_df["target_normalized_yield"].reset_index(drop=True),
            y_cls_train=y_cls_train.reset_index(drop=True),
            X_test=test_df[feature_columns].reset_index(drop=True),
            y_reg_test=test_df["target_radiation"].reset_index(drop=True),
            y_yield_test=test_df["target_normalized_yield"].reset_index(drop=True),
            y_cls_test=y_cls_test.reset_index(drop=True),
            test_meta=test_df[meta_cols].reset_index(drop=True),
            X_unseen=unseen_df[feature_columns].reset_index(drop=True),
            y_reg_unseen=unseen_df["target_radiation"].reset_index(drop=True),
            y_yield_unseen=unseen_df["target_normalized_yield"].reset_index(drop=True),
            y_cls_unseen=y_cls_unseen.reset_index(drop=True),
            unseen_meta=unseen_df[meta_cols].reset_index(drop=True),
            train_dates=pd.DatetimeIndex(train_df["target_date"]),
            test_dates=pd.DatetimeIndex(test_df["target_date"]),
            unseen_dates=pd.DatetimeIndex(unseen_df["target_date"]),
            train_doy=train_df["target_doy"].to_numpy(dtype=int),
            thresholds=thresholds,
            doy_means=doy_means,
            doy_yield_means=doy_yield_means,
            baselines=baselines,
            unseen_baselines=unseen_baselines,
        )

    @staticmethod
    def assign_classes(radiation: pd.Series, thresholds: tuple[float, float]) -> pd.Series:
        low, high = thresholds
        labels = np.where(
            radiation <= low,
            "Poor",
            np.where(radiation <= high, "OK", "Good"),
        )
        return pd.Series(labels, index=radiation.index, dtype=object)

    @staticmethod
    def _compute_baselines(
        train_y_cls: pd.Series,
        eval_df: pd.DataFrame,
        eval_y_cls: pd.Series,
        doy_means: dict[int, float],
        doy_yield_means: dict[int, float],
        global_rad_mean: float,
        global_yield_mean: float,
    ) -> dict[str, Any]:
        y_true_reg = eval_df["target_radiation"].to_numpy()
        pers_reg = eval_df["shortwave_radiation_sum_lag_0"].to_numpy()
        doy_reg = np.array(
            [doy_means.get(int(doy), global_rad_mean) for doy in eval_df["target_doy"]],
            dtype=float,
        )

        y_true_yield = eval_df["target_normalized_yield"].to_numpy()
        pers_yield = eval_df["normalized_yield_kwh_kwp_lag_0"].to_numpy()
        doy_yield = np.array(
            [doy_yield_means.get(int(doy), global_yield_mean) for doy in eval_df["target_doy"]],
            dtype=float,
        )

        majority_class = str(train_y_cls.mode().iloc[0])
        majority_pred = np.full(len(eval_y_cls), majority_class, dtype=object)

        return {
            "regression": {
                "Persistence (Tomorrow = Today)": _regression_metrics(y_true_reg, pers_reg),
                "Day-of-Year Historical Mean": _regression_metrics(y_true_reg, doy_reg),
            },
            "normalized_yield": {
                "Persistence (Tomorrow = Today)": _regression_metrics(y_true_yield, pers_yield),
                "Day-of-Year Historical Mean": _regression_metrics(y_true_yield, doy_yield),
            },
            "classification": {
                f"Majority Class ({majority_class})": {
                    "accuracy": round(float(accuracy_score(eval_y_cls, majority_pred)), 4),
                    "f1_macro": round(
                        float(f1_score(eval_y_cls, majority_pred, average="macro", zero_division=0)),
                        4,
                    ),
                }
            },
        }


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }
