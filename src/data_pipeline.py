from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import SiteConfig
from src.weather_client import DAILY_VARIABLES, NASA_PARAMETERS, NWP_VARIABLES


NUMERIC_COLUMNS = DAILY_VARIABLES


def compute_clear_sky_radiation_mj(
    dates: pd.DatetimeIndex,
    latitude_deg: float,
    elevation_m: float,
) -> np.ndarray:
    doy = dates.dayofyear.to_numpy(dtype=float)
    lat_rad = np.deg2rad(latitude_deg)
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0)
    dec = 0.409 * np.sin(2.0 * np.pi * doy / 365.0 - 1.39)
    ws = np.arccos(np.clip(-np.tan(lat_rad) * np.tan(dec), -1.0, 1.0))
    h0 = 37.586 * dr * (ws * np.sin(lat_rad) * np.sin(dec) + np.cos(lat_rad) * np.cos(dec) * np.sin(ws))
    return np.maximum((0.75 + 2e-5 * elevation_m) * h0, 0.5)


def compute_solar_geometry(dates: pd.DatetimeIndex, latitude_deg: float) -> pd.DataFrame:
    doy = dates.dayofyear.to_numpy(dtype=float)
    declination_rad = np.deg2rad(23.44) * np.sin(2.0 * np.pi * (doy - 81.0) / 365.25)
    lat_rad = np.deg2rad(latitude_deg)
    solar_elevation_noon_deg = 90.0 - np.abs(latitude_deg - np.rad2deg(declination_rad))
    cos_ha = np.clip(-np.tan(lat_rad) * np.tan(declination_rad), -1.0, 1.0)
    daylight_hours = (24.0 / np.pi) * np.arccos(cos_ha)
    return pd.DataFrame(
        {
            "solar_elevation_noon_deg": solar_elevation_noon_deg,
            "daylight_hours": daylight_hours,
        },
        index=dates,
    )


def compute_normalized_specific_yield(
    peak_sun_hours: pd.Series | np.ndarray,
    air_temp_c: pd.Series | np.ndarray,
    wind_speed_ms: pd.Series | np.ndarray,
    base_pr: float = 0.78,
    soiling_factor: float = 0.96,
) -> np.ndarray:
    psh = np.asarray(peak_sun_hours, dtype=float)
    temp = np.asarray(air_temp_c, dtype=float)
    wind = np.maximum(np.asarray(wind_speed_ms, dtype=float), 0.0)
    cell_temp = temp + 22.0 * (psh / 6.0) / (1.0 + 0.25 * wind)
    temp_factor = np.clip(1.0 - 0.004 * (cell_temp - 25.0), 0.75, 1.05)
    return np.clip(psh * base_pr * soiling_factor * temp_factor, 0.0, None)


class WeatherDataPipeline:
    def payload_to_dataframe(self, payload: dict[str, Any]) -> pd.DataFrame:
        daily = payload["daily"]
        frame = pd.DataFrame({"date": pd.to_datetime(daily["time"], errors="coerce")})
        for col in NUMERIC_COLUMNS:
            frame[col] = pd.to_numeric(daily[col], errors="coerce")
        cleaned = self.clean_dataframe(frame)
        if "wind_speed_10m_max" in daily:
            wind_series = pd.Series(
                pd.to_numeric(daily["wind_speed_10m_max"], errors="coerce"),
                index=pd.to_datetime(daily["time"], errors="coerce"),
            )
            wind_series = wind_series[~wind_series.index.duplicated(keep="last")].sort_index()
            cleaned["wind_speed_10m_max"] = wind_series.reindex(cleaned.index).interpolate(method="time").ffill().bfill().clip(lower=0.0)
        return cleaned

    def nwp_payload_to_dataframe(self, payload: dict[str, Any]) -> pd.DataFrame:
        daily = payload["daily"]
        frame = pd.DataFrame({"date": pd.to_datetime(daily["time"], errors="coerce")})
        for col in NWP_VARIABLES:
            frame[col] = pd.to_numeric(daily[col], errors="coerce")
        frame = frame.dropna(subset=["date"]).drop_duplicates(subset=["date"], keep="last").set_index("date")
        frame = frame.sort_index()
        full_range = pd.date_range(start=frame.index.min(), end=frame.index.max(), freq="D")
        frame = frame.reindex(full_range)
        frame.index.name = "date"
        frame = frame.interpolate(method="time").ffill().bfill()
        out = pd.DataFrame(index=frame.index)
        out["nwp_cloud"] = frame["cloud_cover_mean"].clip(lower=0.0, upper=100.0)
        out["nwp_temp"] = frame["temperature_2m_mean"]
        out["nwp_precip"] = frame["precipitation_sum"].clip(lower=0.0)
        out["nwp_wind"] = frame["wind_speed_10m_max"].clip(lower=0.0)
        return out

    def nasa_payload_to_dataframe(self, payload: dict[str, Any]) -> pd.DataFrame:
        param_map = payload["properties"]["parameter"]
        sample_dates = sorted(next(iter(param_map.values())).keys())
        frame = pd.DataFrame({"date": pd.to_datetime(sample_dates, format="%Y%m%d", errors="coerce")})
        for param in NASA_PARAMETERS:
            series = param_map[param]
            frame[param] = [pd.to_numeric(series.get(d, np.nan), errors="coerce") for d in sample_dates]

        frame = frame.dropna(subset=["date"]).drop_duplicates(subset=["date"], keep="last").set_index("date")
        frame = frame.sort_index()
        frame = frame.where(frame > -900.0, np.nan)
        full_range = pd.date_range(start=frame.index.min(), end=frame.index.max(), freq="D")
        frame = frame.reindex(full_range)
        frame.index.name = "date"
        frame = frame.interpolate(method="time").ffill().bfill()

        out = pd.DataFrame(index=frame.index)
        out["nasa_irradiance_kwh_m2"] = frame["ALLSKY_SFC_SW_DWN"].clip(lower=0.0)
        out["nasa_clear_sky_kwh_m2"] = frame["CLRSKY_SFC_SW_DWN"].clip(lower=0.1)
        out["nasa_clearness_kt"] = frame["ALLSKY_KT"].clip(lower=0.0, upper=1.0)
        out["wind_speed_ms"] = frame["WS2M"].clip(lower=0.0)
        out["nasa_temp_c"] = frame["T2M"]
        out["nasa_humidity_pct"] = frame["RH2M"].clip(lower=0.0, upper=100.0)
        return out

    def fuse_site_sources(
        self,
        om_df: pd.DataFrame,
        nasa_df: pd.DataFrame,
        site: SiteConfig,
        nwp_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        fused = om_df.join(nasa_df, how="inner").copy()
        if nwp_df is not None:
            fused = fused.join(nwp_df, how="left")
            fused["nwp_cloud"] = fused["nwp_cloud"].ffill().bfill()
            fused["nwp_temp"] = fused["nwp_temp"].ffill().bfill()
            fused["nwp_precip"] = fused["nwp_precip"].ffill().bfill()
            fused["nwp_wind"] = fused["nwp_wind"].ffill().bfill()
        else:
            fused["nwp_cloud"] = fused["cloud_cover_mean"]
            fused["nwp_temp"] = fused["temperature_2m_mean"]
            fused["nwp_precip"] = fused["precipitation_sum"]
            fused["nwp_wind"] = fused["wind_speed_ms"] * 1.4

        geom = compute_solar_geometry(pd.DatetimeIndex(fused.index), site.latitude)
        fused["solar_elevation_noon_deg"] = geom["solar_elevation_noon_deg"]
        fused["daylight_hours"] = geom["daylight_hours"]
        astro_clr_mj = compute_clear_sky_radiation_mj(
            pd.DatetimeIndex(fused.index),
            site.latitude,
            site.elevation_m,
        )
        fused["astro_clear_sky_mj"] = astro_clr_mj
        fused["astro_clear_sky_yield"] = np.maximum((astro_clr_mj / 3.6) * 0.78 * 0.96, 0.2)

        om_kwh_m2 = fused["shortwave_radiation_sum"] / 3.6
        consensus_kwh_m2 = 0.5 * om_kwh_m2 + 0.5 * fused["nasa_irradiance_kwh_m2"]
        fused["consensus_radiation_mj"] = consensus_kwh_m2 * 3.6
        fused["clear_sky_index"] = np.clip(
            consensus_kwh_m2 / np.maximum(fused["nasa_clear_sky_kwh_m2"], 0.1),
            0.0,
            1.2,
        )
        fused["normalized_yield_kwh_kwp"] = compute_normalized_specific_yield(
            peak_sun_hours=om_kwh_m2,
            air_temp_c=fused["temperature_2m_mean"],
            wind_speed_ms=fused["wind_speed_ms"],
        )

        fused["city"] = site.city
        fused["latitude"] = site.latitude
        fused["longitude"] = site.longitude
        fused["elevation_m"] = site.elevation_m
        fused["optimal_tilt_deg"] = site.optimal_tilt_deg
        fused["climate_zone"] = site.climate_zone
        fused["held_out"] = site.held_out
        return fused

    def build_multisite_dataframe(
        self,
        site_frames: list[pd.DataFrame],
    ) -> pd.DataFrame:
        combined = pd.concat(site_frames, axis=0)
        combined = combined.reset_index().rename(columns={"index": "date"})
        combined["date"] = pd.to_datetime(combined["date"])
        return combined.sort_values(["city", "date"]).reset_index(drop=True)

    def save_multisite_csv(self, df: pd.DataFrame, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        return output_path

    def load_multisite_csv(self, csv_path: Path) -> pd.DataFrame:
        df = pd.read_csv(csv_path, parse_dates=["date"])
        return df.sort_values(["city", "date"]).reset_index(drop=True)

    def clean_dataframe(self, frame: pd.DataFrame) -> pd.DataFrame:
        df = frame.copy()
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df = df.dropna(subset=["date"])
            df = df.drop_duplicates(subset=["date"], keep="last")
            df = df.set_index("date")
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()
        df = df[NUMERIC_COLUMNS].astype(float)

        full_range = pd.date_range(start=df.index.min(), end=df.index.max(), freq="D")
        df = df.reindex(full_range)
        df.index.name = "date"

        df = df.interpolate(method="time").ffill().bfill()

        df["shortwave_radiation_sum"] = df["shortwave_radiation_sum"].clip(lower=0.0)
        df["cloud_cover_mean"] = df["cloud_cover_mean"].clip(lower=0.0, upper=100.0)
        df["relative_humidity_2m_mean"] = df["relative_humidity_2m_mean"].clip(lower=0.0, upper=100.0)
        df["precipitation_sum"] = df["precipitation_sum"].clip(lower=0.0)
        df["temperature_2m_max"] = np.maximum(df["temperature_2m_max"], df["temperature_2m_mean"])
        return df

    def save_clean_csv(self, df: pd.DataFrame, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index_label="date")
        return output_path

    def load_clean_csv(self, csv_path: Path) -> pd.DataFrame:
        df = pd.read_csv(csv_path, parse_dates=["date"], index_col="date")
        return self.clean_dataframe(df)

    def explore(self, df: pd.DataFrame) -> dict[str, Any]:
        enriched = df.copy()
        if not isinstance(enriched.index, pd.DatetimeIndex):
            enriched = enriched.set_index("date")
        enriched.index = pd.to_datetime(enriched.index)
        enriched["year"] = enriched.index.year
        enriched["month"] = enriched.index.month

        monthly = (
            enriched.groupby("month")
            .agg(
                radiation_mean=("shortwave_radiation_sum", "mean"),
                radiation_std=("shortwave_radiation_sum", "std"),
                cloud_mean=("cloud_cover_mean", "mean"),
                temp_mean=("temperature_2m_mean", "mean"),
                humidity_mean=("relative_humidity_2m_mean", "mean"),
            )
            .reset_index()
        )

        yearly = (
            enriched.groupby("year")
            .agg(
                days=("shortwave_radiation_sum", "count"),
                radiation_mean=("shortwave_radiation_sum", "mean"),
                radiation_total=("shortwave_radiation_sum", "sum"),
                cloud_mean=("cloud_cover_mean", "mean"),
                temp_mean=("temperature_2m_mean", "mean"),
            )
            .reset_index()
        )

        pivot = enriched.pivot_table(
            index="year",
            columns="month",
            values="shortwave_radiation_sum",
            aggfunc="mean",
        ).reindex(columns=list(range(1, 13)))

        counts, edges = np.histogram(enriched["shortwave_radiation_sum"].to_numpy(), bins=16)

        recent_year = int(enriched["year"].max())
        series_df = enriched[enriched["year"] == recent_year]
        scatter_df = enriched.iloc[::4]

        return {
            "summary": {
                "total_days": int(len(enriched)),
                "start_date": enriched.index.min().strftime("%Y-%m-%d"),
                "end_date": enriched.index.max().strftime("%Y-%m-%d"),
                "missing_values": int(enriched[NUMERIC_COLUMNS].isna().sum().sum()),
                "radiation_mean": round(float(enriched["shortwave_radiation_sum"].mean()), 2),
                "radiation_min": round(float(enriched["shortwave_radiation_sum"].min()), 2),
                "radiation_max": round(float(enriched["shortwave_radiation_sum"].max()), 2),
                "cloud_mean": round(float(enriched["cloud_cover_mean"].mean()), 2),
                "temp_mean": round(float(enriched["temperature_2m_mean"].mean()), 2),
                "humidity_mean": round(float(enriched["relative_humidity_2m_mean"].mean()), 2),
            },
            "monthly_summary": [
                {
                    "month": int(row.month),
                    "radiation_mean": round(float(row.radiation_mean), 2),
                    "radiation_std": round(float(row.radiation_std), 2),
                    "cloud_mean": round(float(row.cloud_mean), 2),
                    "temp_mean": round(float(row.temp_mean), 2),
                    "humidity_mean": round(float(row.humidity_mean), 2),
                }
                for row in monthly.itertuples()
            ],
            "yearly_summary": [
                {
                    "year": int(row.year),
                    "days": int(row.days),
                    "radiation_mean": round(float(row.radiation_mean), 2),
                    "radiation_total": round(float(row.radiation_total), 1),
                    "cloud_mean": round(float(row.cloud_mean), 2),
                    "temp_mean": round(float(row.temp_mean), 2),
                }
                for row in yearly.itertuples()
            ],
            "month_year_matrix": {
                "years": [int(y) for y in pivot.index.tolist()],
                "months": list(range(1, 13)),
                "values": np.round(pivot.fillna(0.0).to_numpy(), 2).tolist(),
            },
            "histogram": {
                "counts": [int(c) for c in counts.tolist()],
                "edges": [round(float(e), 2) for e in edges.tolist()],
            },
            "latest_year_series": [
                {
                    "date": idx.strftime("%Y-%m-%d"),
                    "radiation": round(float(row.shortwave_radiation_sum), 2),
                    "cloud": round(float(row.cloud_cover_mean), 1),
                    "temp": round(float(row.temperature_2m_mean), 1),
                }
                for idx, row in series_df.iterrows()
            ],
            "scatter_sample": [
                {
                    "cloud": round(float(row.cloud_cover_mean), 1),
                    "radiation": round(float(row.shortwave_radiation_sum), 2),
                    "temp": round(float(row.temperature_2m_mean), 1),
                }
                for row in scatter_df.itertuples()
            ],
        }
