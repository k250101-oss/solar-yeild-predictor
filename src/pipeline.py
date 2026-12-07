from typing import Any

import numpy as np
import pandas as pd

from src.config import AppConfig, ConfigManager, SiteConfig
from src.data_pipeline import WeatherDataPipeline
from src.features import CLASS_LABELS, FeatureEngineer
from src.models import SolarModelTrainer
from src.solar_score import (
    WEIGHT_CANDIDATES,
    SolarScoreCalculator,
    calculate_energy_and_payback,
)
from src.vision_attention import SelfAttentionDemo, SolarHeatmapProcessor
from src.weather_client import NasaPowerClient, WeatherClient, WeatherDataError


class SolarProjectService:
    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or ConfigManager().load()
        self.client = WeatherClient(self.config)
        self.nasa_client = NasaPowerClient(self.config)
        self.data_pipeline = WeatherDataPipeline()
        self.feature_engineer = FeatureEngineer(n_lags=3)
        self.trainer = SolarModelTrainer(random_state=self.config.model.random_state)
        self.heatmap_processor = SolarHeatmapProcessor(tile_size=(64, 64))
        self.attention_demo = SelfAttentionDemo(d_model=16, d_k=8, seed=42)

        self.multi_df: pd.DataFrame | None = None
        self.df: pd.DataFrame | None = None
        self.custom_site_dfs: dict[str, pd.DataFrame] = {}
        self.exploration: dict[str, Any] | None = None
        self.artifacts: dict[str, Any] | None = None
        self.metrics: dict[str, Any] | None = None
        self.score_validation: dict[str, Any] | None = None
        self.vision_payload: dict[str, Any] | None = None

    def ensure_ready(self, force_retrain: bool = False, force_refresh: bool = False) -> None:
        if (
            not force_retrain
            and not force_refresh
            and self.multi_df is not None
            and self.artifacts is not None
            and self.metrics is not None
        ):
            return

        if not force_refresh and self.config.data.multisite_csv_path.exists():
            loaded_multi = self.data_pipeline.load_multisite_csv(self.config.data.multisite_csv_path)
            if "nwp_cloud" in loaded_multi.columns:
                self.multi_df = loaded_multi
            else:
                force_refresh = True

        if force_refresh or self.multi_df is None:
            site_frames: list[pd.DataFrame] = []
            for site in self.config.sites:
                om_payload = self.client.fetch_site_historical(site, force_refresh=force_refresh)
                nasa_payload = self.nasa_client.fetch_site_daily(site, force_refresh=force_refresh)
                nwp_payload = self.client.fetch_site_nwp_forecast(site, force_refresh=force_refresh)
                om_df = self.data_pipeline.payload_to_dataframe(om_payload)
                nasa_df = self.data_pipeline.nasa_payload_to_dataframe(nasa_payload)
                nwp_df = self.data_pipeline.nwp_payload_to_dataframe(nwp_payload)
                fused = self.data_pipeline.fuse_site_sources(om_df, nasa_df, site, nwp_df=nwp_df)
                site_frames.append(fused)
                if site.city == self.config.location.city:
                    self.data_pipeline.save_clean_csv(om_df, self.config.data.clean_csv_path)
            self.multi_df = self.data_pipeline.build_multisite_dataframe(site_frames)
            self.data_pipeline.save_multisite_csv(self.multi_df, self.config.data.multisite_csv_path)

        self.df = self._site_df(self.config.location.city)
        self.exploration = self.data_pipeline.explore(self.df)

        if (
            not force_retrain
            and not force_refresh
            and self.config.model.artifacts_path.exists()
            and self.config.model.metrics_path.exists()
        ):
            loaded_artifacts = self.trainer.load_artifacts(self.config.model.artifacts_path)
            loaded_metrics = self.trainer.load_metrics(self.config.model.metrics_path)
            if (
                "yield_regressors" in loaded_artifacts
                and "nwp_cloud_t1" in loaded_artifacts.get("feature_columns", [])
                and "train_doy" in loaded_artifacts
                and "class_thresholds_ratio" in loaded_metrics.get("split", {})
            ):
                self.artifacts = loaded_artifacts
                self.metrics = loaded_metrics
            else:
                force_retrain = True

        if force_retrain or self.artifacts is None or self.metrics is None:
            dataset = self.feature_engineer.prepare_multisite_train_test(
                self.multi_df,
                test_year=self.config.data.test_year,
            )
            self.artifacts, self.metrics = self.trainer.train_and_evaluate(dataset)
            self.trainer.save_artifacts(
                self.artifacts,
                self.metrics,
                self.config.model.artifacts_path,
                self.config.model.metrics_path,
            )

        self._compute_derived_views()

    def _resolve_site(self, params: dict[str, Any]) -> SiteConfig:
        lat = params.get("latitude")
        lon = params.get("longitude")
        if lat is not None and lon is not None:
            lat_f = float(lat)
            lon_f = float(lon)
            if not (-90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0):
                raise ValueError("Latitude must be in [-90, 90] and longitude in [-180, 180].")
            city_name = str(params.get("city") or f"Custom ({lat_f:.2f}, {lon_f:.2f})").strip()
            for site in self.config.sites:
                if (
                    abs(site.latitude - lat_f) < 1e-4
                    and abs(site.longitude - lon_f) < 1e-4
                ):
                    return site
            elev = float(params.get("elevation_m") if params.get("elevation_m") is not None else 0.0)
            default_tilt = round(min(max(abs(lat_f), 10.0), 45.0), 1)
            tilt = float(
                params.get("optimal_tilt_deg")
                if params.get("optimal_tilt_deg") is not None
                else default_tilt
            )
            tz = str(params.get("timezone") or "auto")
            return SiteConfig(
                city=city_name,
                latitude=lat_f,
                longitude=lon_f,
                elevation_m=elev,
                optimal_tilt_deg=tilt,
                climate_zone="Custom Location",
                timezone=tz,
                held_out=True,
            )

        target = str(params.get("city") or self.config.location.city).strip().lower()
        for site in self.config.sites:
            if site.city.lower() == target:
                return site
        return self.config.sites[0]

    def _is_preset_site(self, site: SiteConfig) -> bool:
        return any(
            s.city == site.city
            and abs(s.latitude - site.latitude) < 1e-4
            and abs(s.longitude - site.longitude) < 1e-4
            for s in self.config.sites
        )

    def _custom_cache_key(self, site: SiteConfig) -> str:
        return f"lat_{site.latitude:.4f}_lon_{site.longitude:.4f}".replace("-", "m").replace(".", "_")

    def _get_site_df(self, site: SiteConfig) -> pd.DataFrame:
        if self._is_preset_site(site):
            return self._site_df(site.city)

        key = self._custom_cache_key(site)
        if key in self.custom_site_dfs:
            return self.custom_site_dfs[key]

        custom_dir = self.config.data.raw_sites_dir / "custom"
        om_cache = custom_dir / f"{key}_openmeteo.json"
        nasa_cache = custom_dir / f"{key}_nasa_power.json"

        om_payload = self.client.fetch_historical(
            latitude=site.latitude,
            longitude=site.longitude,
            timezone=site.timezone,
            cache_path=om_cache,
        )
        nasa_payload = self.nasa_client.fetch_site_daily(
            site,
            cache_path=nasa_cache,
        )
        om_df = self.data_pipeline.payload_to_dataframe(om_payload)
        nasa_df = self.data_pipeline.nasa_payload_to_dataframe(nasa_payload)
        fused = self.data_pipeline.fuse_site_sources(om_df, nasa_df, site)
        self.custom_site_dfs[key] = fused
        return fused

    def _site_df(self, city: str) -> pd.DataFrame:
        assert self.multi_df is not None
        sub = self.multi_df[self.multi_df["city"] == city].copy()
        if len(sub) == 0:
            sub = self.multi_df[self.multi_df["city"] == self.config.location.city].copy()
        sub = sub.set_index("date")
        sub.index = pd.to_datetime(sub.index)
        return sub.sort_index()

    def _compute_derived_views(self) -> None:
        assert self.df is not None
        assert self.exploration is not None
        assert self.artifacts is not None
        assert self.metrics is not None

        test_preds = self.metrics["test_predictions"]
        test_dates = pd.to_datetime([row["date"] for row in test_preds])
        actual_rad = np.array([row["actual_radiation"] for row in test_preds], dtype=float)
        pred_rad = np.array([row["predicted_radiation"] for row in test_preds], dtype=float)
        cloud = self.df.reindex(test_dates)["cloud_cover_mean"].ffill().to_numpy()
        temp = self.df.reindex(test_dates)["temperature_2m_mean"].ffill().to_numpy()

        calc = SolarScoreCalculator(
            self.artifacts.get("train_radiation", self.artifacts["train_radiation_sorted"]),
            train_doy=self.artifacts.get("train_doy"),
        )
        self.score_validation = calc.evaluate_weight_candidates(
            actual_radiation=actual_rad,
            predicted_radiation=pred_rad,
            cloud_cover=cloud,
            temperature_mean=temp,
            panel_kw=self.config.solar_system.panel_kw,
            performance_ratio=self.config.solar_system.performance_ratio,
            dates=[row["date"] for row in test_preds],
            day_of_year=test_dates.dayofyear.to_numpy(),
        )

        matrix = self.exploration["month_year_matrix"]
        raw_vision = self.heatmap_processor.build_batch(matrix["values"], matrix["years"])
        self.vision_payload = {
            key: value for key, value in raw_vision.items() if key != "batch_array"
        }

    def get_site_exploration(
        self,
        city: str | None = None,
        latitude: float | None = None,
        longitude: float | None = None,
        elevation_m: float | None = None,
        timezone: str | None = None,
    ) -> dict[str, Any]:
        self.ensure_ready()
        site = self._resolve_site(
            {
                "city": city,
                "latitude": latitude,
                "longitude": longitude,
                "elevation_m": elevation_m,
                "timezone": timezone,
            }
        )
        site_df = self._get_site_df(site)
        return {
            "site": {
                "city": site.city,
                "latitude": site.latitude,
                "longitude": site.longitude,
                "elevation_m": site.elevation_m,
                "optimal_tilt_deg": site.optimal_tilt_deg,
                "climate_zone": site.climate_zone,
                "held_out": site.held_out,
            },
            "exploration": self.data_pipeline.explore(site_df),
        }

    def geocode(self, query: str) -> list[dict[str, Any]]:
        return self.client.geocode_locations(query=query)

    def get_bootstrap_data(self) -> dict[str, Any]:
        self.ensure_ready()
        assert self.exploration is not None
        assert self.metrics is not None
        assert self.score_validation is not None
        assert self.vision_payload is not None

        initial_prediction = self.predict_tomorrow({})
        initial_attention = self.attention_demo.compute(
            "Clear sunny sky boosts solar panel yield"
        )

        return {
            "location": {
                "city": self.config.location.city,
                "latitude": self.config.location.latitude,
                "longitude": self.config.location.longitude,
                "timezone": self.config.location.timezone,
            },
            "sites": [
                {
                    "city": s.city,
                    "latitude": s.latitude,
                    "longitude": s.longitude,
                    "elevation_m": s.elevation_m,
                    "optimal_tilt_deg": s.optimal_tilt_deg,
                    "climate_zone": s.climate_zone,
                    "held_out": s.held_out,
                }
                for s in self.config.sites
            ],
            "defaults": {
                "panel_kw": self.config.solar_system.panel_kw,
                "performance_ratio": self.config.solar_system.performance_ratio,
                "system_cost": self.config.solar_system.system_cost,
                "electricity_price": self.config.solar_system.electricity_price,
                "currency": self.config.solar_system.currency,
            },
            "exploration": self.exploration,
            "models": self.metrics,
            "score_validation": self.score_validation,
            "vision": self.vision_payload,
            "prediction": initial_prediction,
            "attention": initial_attention,
        }

    def predict_tomorrow(self, params: dict[str, Any]) -> dict[str, Any]:
        self.ensure_ready()
        assert self.artifacts is not None

        site = self._resolve_site(params)
        site_df = self._get_site_df(site)

        mode = str(params.get("mode", "live"))
        classifier_name = str(params.get("classifier", self.artifacts["best_classifier"]))
        if classifier_name not in self.artifacts["classifiers"]:
            classifier_name = self.artifacts["best_classifier"]

        regressor_name = str(params.get("regressor", self.artifacts["default_regressor"]))
        if regressor_name not in self.artifacts["regressors"]:
            regressor_name = self.artifacts["default_regressor"]

        panel_kw = float(params.get("panel_kw", self.config.solar_system.panel_kw))
        performance_ratio = float(
            params.get("performance_ratio", self.config.solar_system.performance_ratio)
        )
        system_cost = float(params.get("system_cost", self.config.solar_system.system_cost))
        electricity_price = float(
            params.get("electricity_price", self.config.solar_system.electricity_price)
        )

        tomorrow_nwp: dict[str, float] | None = None
        if mode == "custom":
            rad = float(params.get("radiation_mj", 20.0))
            cloud = float(params.get("cloud_cover", 18.0))
            temp = float(params.get("temperature_mean", 28.0))
            humidity = float(params.get("humidity", 55.0))
            precip = float(params.get("precipitation", 0.0))
            wind = float(params.get("wind_speed_ms", 3.5))
            day_dict = {
                "shortwave_radiation_sum": rad,
                "cloud_cover_mean": cloud,
                "temperature_2m_mean": temp,
                "temperature_2m_max": temp + 4.5,
                "relative_humidity_2m_mean": humidity,
                "precipitation_sum": precip,
                "wind_speed_ms": wind,
            }
            recent_three = [day_dict] * 7
            tomorrow_nwp = {
                "cloud_cover_mean": cloud,
                "temperature_2m_mean": temp,
                "precipitation_sum": precip,
                "wind_speed_10m_max": wind * 1.4,
            }
            target_date = pd.Timestamp.today().normalize() + pd.Timedelta(days=1)
            source_label = "Custom Weather Scenario"
        else:
            recent_three, tomorrow_nwp, target_date, source_label = self._get_live_recent_window(site, site_df)

        row = self.feature_engineer.build_single_inference_row(
            recent_three_days=recent_three,
            target_date=target_date,
            feature_columns=self.artifacts["feature_columns"],
            site=site,
            tomorrow_nwp=tomorrow_nwp,
        )

        reg_model = self.artifacts["regressors"][regressor_name]
        yield_model_name = self.artifacts["best_yield_regressor"]
        yield_model = self.artifacts["yield_regressors"][yield_model_name]
        cls_model = self.artifacts["classifiers"][classifier_name]

        pred_rad = float(np.clip(reg_model.predict(row)[0], 0.0, None))
        pred_norm_yield = float(np.clip(yield_model.predict(row)[0], 0.0, None))
        pred_class = str(cls_model.predict(row)[0])

        probabilities: dict[str, float] = {}
        if hasattr(cls_model, "predict_proba"):
            raw_probs = cls_model.predict_proba(row)[0]
            model_classes = [str(c) for c in cls_model.classes_]
            prob_map = {c: float(p) for c, p in zip(model_classes, raw_probs)}
            probabilities = {label: round(prob_map.get(label, 0.0) * 100.0, 1) for label in CLASS_LABELS}
        else:
            probabilities = {label: (100.0 if label == pred_class else 0.0) for label in CLASS_LABELS}

        latest_day = recent_three[-1]
        selected_weights = WEIGHT_CANDIDATES[1]
        if self.score_validation and self.score_validation.get("selected"):
            sel_name = self.score_validation["selected"]["name"]
            for w in WEIGHT_CANDIDATES:
                if w.name == sel_name:
                    selected_weights = w
                    break

        score_cloud = float(
            tomorrow_nwp["cloud_cover_mean"] if tomorrow_nwp else latest_day["cloud_cover_mean"]
        )
        score_temp = float(
            tomorrow_nwp["temperature_2m_mean"] if tomorrow_nwp else latest_day["temperature_2m_mean"]
        )
        score_calc = SolarScoreCalculator(
            self.artifacts.get("train_radiation", self.artifacts["train_radiation_sorted"]),
            train_doy=self.artifacts.get("train_doy"),
        )
        score_info = score_calc.compute_score(
            radiation_mj=pred_rad,
            cloud_cover=score_cloud,
            temperature_mean=score_temp,
            weights=selected_weights,
            target_doy=int(target_date.dayofyear),
        )

        scaled_norm_yield = pred_norm_yield * (performance_ratio / 0.78)
        daily_kwh = scaled_norm_yield * panel_kw
        psh_pred = pred_rad / 3.6
        effective_pr = (scaled_norm_yield / psh_pred) if psh_pred > 0.1 else (performance_ratio * 0.96)

        historical_mean_rad = float(site_df["shortwave_radiation_sum"].mean())
        payback_info = calculate_energy_and_payback(
            predicted_radiation_mj=pred_rad,
            historical_mean_radiation_mj=historical_mean_rad,
            panel_kw=panel_kw,
            system_cost=system_cost,
            electricity_price=electricity_price,
            performance_ratio=performance_ratio,
            predicted_class=pred_class,
            score=score_info["score"],
            currency=self.config.solar_system.currency,
            cloud_cover=score_cloud,
            temperature_mean=score_temp,
            daily_kwh_override=daily_kwh,
        )

        payback_info["specific_yield_kwh_kwp"] = round(scaled_norm_yield, 2)
        payback_info["effective_pr"] = round(effective_pr, 2)

        return {
            "city": site.city,
            "site_meta": {
                "city": site.city,
                "latitude": site.latitude,
                "longitude": site.longitude,
                "elevation_m": site.elevation_m,
                "optimal_tilt_deg": site.optimal_tilt_deg,
                "climate_zone": site.climate_zone,
                "held_out": site.held_out,
            },
            "target_date": target_date.strftime("%Y-%m-%d"),
            "source": source_label,
            "mode": mode,
            "regressor_used": regressor_name,
            "yield_regressor_used": yield_model_name,
            "classifier_used": classifier_name,
            "predicted_radiation_mj": round(pred_rad, 2),
            "predicted_normalized_yield": round(scaled_norm_yield, 2),
            "predicted_class": pred_class,
            "class_probabilities": probabilities,
            "solar_day_score": score_info,
            "energy_and_payback": payback_info,
            "inputs_summary": {
                "radiation_mj": round(float(latest_day["shortwave_radiation_sum"]), 2),
                "cloud_cover": round(float(latest_day["cloud_cover_mean"]), 1),
                "temperature_mean": round(float(latest_day["temperature_2m_mean"]), 1),
                "humidity": round(float(latest_day["relative_humidity_2m_mean"]), 1),
                "wind_speed_ms": round(float(latest_day.get("wind_speed_ms", 3.5)), 1),
            },
        }

    def compute_attention(self, sentence: str) -> dict[str, Any]:
        return self.attention_demo.compute(sentence)

    def _get_live_recent_window(
        self,
        site: SiteConfig,
        site_df: pd.DataFrame,
    ) -> tuple[list[dict[str, float]], dict[str, float], pd.Timestamp, str]:
        if self._is_preset_site(site):
            slug = site.city.lower().replace(" ", "_")
            cache_path = self.config.data.raw_sites_dir / f"{slug}_recent_nwp.json"
        else:
            cache_path = (
                self.config.data.raw_sites_dir / "custom" / f"{self._custom_cache_key(site)}_recent_nwp.json"
            )
        default_wind = float(site_df["wind_speed_ms"].tail(14).mean())
        try:
            payload = self.client.fetch_recent_with_nwp(
                past_days=8,
                forecast_days=2,
                latitude=site.latitude,
                longitude=site.longitude,
                timezone=site.timezone,
                cache_path=cache_path,
            )
            recent_df = self.data_pipeline.payload_to_dataframe(payload)
            today = pd.Timestamp.today().normalize()
            past_or_today = recent_df[recent_df.index <= today]
            if len(past_or_today) >= 3:
                window = past_or_today.tail(7).copy()
                window["wind_speed_ms"] = default_wind
                target_date = window.index[-1] + pd.Timedelta(days=1)
                future_rows = recent_df[recent_df.index >= target_date]
                nwp_row = future_rows.iloc[0] if len(future_rows) > 0 else window.iloc[-1]
                tomorrow_nwp = {
                    "cloud_cover_mean": float(nwp_row["cloud_cover_mean"]),
                    "temperature_2m_mean": float(nwp_row["temperature_2m_mean"]),
                    "precipitation_sum": float(nwp_row["precipitation_sum"]),
                    "wind_speed_10m_max": float(nwp_row.get("wind_speed_10m_max", default_wind * 1.4)),
                }
                return (
                    window.to_dict(orient="records"),
                    tomorrow_nwp,
                    target_date,
                    "Live Open-Meteo NWP + NASA Profile",
                )
        except WeatherDataError:
            pass

        fallback = site_df.tail(7)
        target_date = fallback.index[-1] + pd.Timedelta(days=1)
        last_row = fallback.iloc[-1]
        tomorrow_nwp = {
            "cloud_cover_mean": float(last_row["cloud_cover_mean"]),
            "temperature_2m_mean": float(last_row["temperature_2m_mean"]),
            "precipitation_sum": float(last_row["precipitation_sum"]),
            "wind_speed_10m_max": float(last_row.get("nwp_wind", default_wind * 1.4)),
        }
        return (
            fallback.to_dict(orient="records"),
            tomorrow_nwp,
            target_date,
            "Cached Multi-Source Archive",
        )
