import json
from pathlib import Path
from typing import Any

import requests

from src.config import AppConfig, SiteConfig


DAILY_VARIABLES = [
    "shortwave_radiation_sum",
    "cloud_cover_mean",
    "temperature_2m_mean",
    "temperature_2m_max",
    "relative_humidity_2m_mean",
    "precipitation_sum",
]

NWP_VARIABLES = [
    "cloud_cover_mean",
    "temperature_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_max",
]

RECENT_FORECAST_VARIABLES = DAILY_VARIABLES + ["wind_speed_10m_max"]

NASA_PARAMETERS = [
    "ALLSKY_SFC_SW_DWN",
    "CLRSKY_SFC_SW_DWN",
    "ALLSKY_KT",
    "T2M",
    "WS2M",
    "RH2M",
]

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"


class WeatherDataError(Exception):
    pass


class WeatherClient:
    def __init__(
        self,
        config: AppConfig,
        timeout: float = 25.0,
        session: requests.Session | None = None,
    ) -> None:
        self.config = config
        self.timeout = timeout
        self.session = session or requests.Session()

    def fetch_historical(
        self,
        force_refresh: bool = False,
        offline_only: bool = False,
        latitude: float | None = None,
        longitude: float | None = None,
        timezone: str | None = None,
        cache_path: Path | None = None,
    ) -> dict[str, Any]:
        target_cache = cache_path or self.config.data.raw_cache_path
        if not force_refresh and target_cache.exists():
            try:
                return self._load_cache(target_cache)
            except WeatherDataError:
                if offline_only:
                    raise

        if offline_only:
            return self._load_cache(target_cache)

        params = {
            "latitude": latitude if latitude is not None else self.config.location.latitude,
            "longitude": longitude if longitude is not None else self.config.location.longitude,
            "start_date": self.config.data.start_date,
            "end_date": self.config.data.end_date,
            "daily": ",".join(DAILY_VARIABLES),
            "timezone": timezone or self.config.location.timezone,
        }
        return self._fetch_with_fallback(ARCHIVE_URL, params, target_cache)

    def fetch_recent(
        self,
        past_days: int = 4,
        forecast_days: int = 2,
        offline_only: bool = False,
        latitude: float | None = None,
        longitude: float | None = None,
        timezone: str | None = None,
        cache_path: Path | None = None,
    ) -> dict[str, Any]:
        target_cache = cache_path or self.config.data.recent_cache_path
        if offline_only:
            return self._load_cache(target_cache)

        params = {
            "latitude": latitude if latitude is not None else self.config.location.latitude,
            "longitude": longitude if longitude is not None else self.config.location.longitude,
            "daily": ",".join(DAILY_VARIABLES),
            "past_days": past_days,
            "forecast_days": forecast_days,
            "timezone": timezone or self.config.location.timezone,
        }
        return self._fetch_with_fallback(FORECAST_URL, params, target_cache)

    def fetch_site_historical(
        self,
        site: SiteConfig,
        force_refresh: bool = False,
        offline_only: bool = False,
    ) -> dict[str, Any]:
        slug = site.city.lower().replace(" ", "_")
        cache_path = self.config.data.raw_sites_dir / f"{slug}_openmeteo.json"
        return self.fetch_historical(
            force_refresh=force_refresh,
            offline_only=offline_only,
            latitude=site.latitude,
            longitude=site.longitude,
            timezone=site.timezone,
            cache_path=cache_path,
        )

    def fetch_site_nwp_forecast(
        self,
        site: SiteConfig,
        force_refresh: bool = False,
        offline_only: bool = False,
        cache_path: Path | None = None,
    ) -> dict[str, Any]:
        slug = site.city.lower().replace(" ", "_")
        target_cache = cache_path or (self.config.data.raw_sites_dir / f"{slug}_nwp.json")
        if not force_refresh and target_cache.exists():
            try:
                return self._load_cache(target_cache, NWP_VARIABLES)
            except WeatherDataError:
                if offline_only:
                    raise

        if offline_only:
            return self._load_cache(target_cache, NWP_VARIABLES)

        params = {
            "latitude": site.latitude,
            "longitude": site.longitude,
            "start_date": self.config.data.start_date,
            "end_date": self.config.data.end_date,
            "daily": ",".join(NWP_VARIABLES),
            "timezone": site.timezone,
        }
        return self._fetch_with_fallback(HISTORICAL_FORECAST_URL, params, target_cache, NWP_VARIABLES)

    def fetch_recent_with_nwp(
        self,
        past_days: int = 8,
        forecast_days: int = 2,
        offline_only: bool = False,
        latitude: float | None = None,
        longitude: float | None = None,
        timezone: str | None = None,
        cache_path: Path | None = None,
    ) -> dict[str, Any]:
        target_cache = cache_path or self.config.data.recent_cache_path
        if offline_only:
            return self._load_cache(target_cache, RECENT_FORECAST_VARIABLES)

        params = {
            "latitude": latitude if latitude is not None else self.config.location.latitude,
            "longitude": longitude if longitude is not None else self.config.location.longitude,
            "daily": ",".join(RECENT_FORECAST_VARIABLES),
            "past_days": past_days,
            "forecast_days": forecast_days,
            "timezone": timezone or self.config.location.timezone,
        }
        return self._fetch_with_fallback(FORECAST_URL, params, target_cache, RECENT_FORECAST_VARIABLES)

    def geocode_locations(self, query: str, count: int = 5) -> list[dict[str, Any]]:
        cleaned = query.strip()
        if len(cleaned) < 2:
            raise WeatherDataError("Location query must be at least 2 characters.")
        try:
            response = self.session.get(
                GEOCODE_URL,
                params={"name": cleaned, "count": count, "language": "en", "format": "json"},
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise WeatherDataError(f"Failed to search locations: {exc}") from exc

        results = payload.get("results") or []
        formatted: list[dict[str, Any]] = []
        for item in results:
            formatted.append(
                {
                    "name": str(item.get("name", cleaned)),
                    "country": str(item.get("country", "")),
                    "admin1": str(item.get("admin1", "")),
                    "latitude": round(float(item["latitude"]), 4),
                    "longitude": round(float(item["longitude"]), 4),
                    "elevation_m": round(float(item.get("elevation") or 0.0), 1),
                    "timezone": str(item.get("timezone") or "auto"),
                }
            )
        return formatted

    def _fetch_with_fallback(
        self,
        url: str,
        params: dict[str, Any],
        cache_path: Path,
        required_vars: list[str] | None = None,
    ) -> dict[str, Any]:
        variables = required_vars or DAILY_VARIABLES
        try:
            response = self.session.get(url, params=params, timeout=self.timeout)
            response.raise_for_status()
            payload = response.json()
            self._validate_payload(payload, variables)
            self._save_cache(cache_path, payload)
            return payload
        except (requests.RequestException, ValueError, WeatherDataError) as exc:
            if cache_path.exists():
                return self._load_cache(cache_path, variables)
            raise WeatherDataError(f"Failed to fetch weather data and no valid cache exists: {exc}") from exc

    def _validate_payload(self, payload: Any, required_vars: list[str] | None = None) -> None:
        variables = required_vars or DAILY_VARIABLES
        if not isinstance(payload, dict):
            raise WeatherDataError("API response must be a JSON object.")
        if "error" in payload and payload.get("error"):
            reason = payload.get("reason", "Unknown API error")
            raise WeatherDataError(f"Open-Meteo API error: {reason}")
        daily = payload.get("daily")
        if not isinstance(daily, dict):
            raise WeatherDataError("Missing 'daily' section in API response.")
        times = daily.get("time")
        if not isinstance(times, list) or len(times) == 0:
            raise WeatherDataError("Missing or empty 'daily.time' in API response.")
        for var in variables:
            values = daily.get(var)
            if not isinstance(values, list) or len(values) != len(times):
                raise WeatherDataError(f"Invalid or mismatched series for '{var}'.")

    def _save_cache(self, cache_path: Path, payload: dict[str, Any]) -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    def _load_cache(
        self,
        cache_path: Path,
        required_vars: list[str] | None = None,
    ) -> dict[str, Any]:
        if not cache_path.exists():
            raise WeatherDataError(f"Cache file not found: {cache_path}")
        try:
            with cache_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, ValueError) as exc:
            raise WeatherDataError(f"Failed to read cache file {cache_path}: {exc}") from exc
        self._validate_payload(payload, required_vars)
        return payload


class NasaPowerClient:
    def __init__(
        self,
        config: AppConfig,
        timeout: float = 30.0,
        session: requests.Session | None = None,
    ) -> None:
        self.config = config
        self.timeout = timeout
        self.session = session or requests.Session()

    def fetch_site_daily(
        self,
        site: SiteConfig,
        force_refresh: bool = False,
        offline_only: bool = False,
        cache_path: Path | None = None,
    ) -> dict[str, Any]:
        slug = site.city.lower().replace(" ", "_")
        target_cache = cache_path or (self.config.data.raw_sites_dir / f"{slug}_nasa_power.json")

        if not force_refresh and target_cache.exists():
            try:
                return self._load_cache(target_cache)
            except WeatherDataError:
                if offline_only:
                    raise

        if offline_only:
            return self._load_cache(target_cache)

        params = {
            "parameters": ",".join(NASA_PARAMETERS),
            "community": "RE",
            "longitude": site.longitude,
            "latitude": site.latitude,
            "start": self.config.data.start_date.replace("-", ""),
            "end": self.config.data.end_date.replace("-", ""),
            "format": "JSON",
        }
        try:
            response = self.session.get(NASA_POWER_URL, params=params, timeout=self.timeout)
            response.raise_for_status()
            payload = response.json()
            self._validate_payload(payload)
            self._save_cache(target_cache, payload)
            return payload
        except (requests.RequestException, ValueError, WeatherDataError) as exc:
            if target_cache.exists():
                return self._load_cache(target_cache)
            raise WeatherDataError(f"Failed to fetch NASA POWER data and no valid cache exists: {exc}") from exc

    def _validate_payload(self, payload: Any) -> None:
        if not isinstance(payload, dict):
            raise WeatherDataError("NASA POWER response must be a JSON object.")
        props = payload.get("properties")
        if not isinstance(props, dict) or not isinstance(props.get("parameter"), dict):
            raise WeatherDataError("Missing 'properties.parameter' in NASA POWER response.")
        param_map = props["parameter"]
        for param in NASA_PARAMETERS:
            series = param_map.get(param)
            if not isinstance(series, dict) or len(series) == 0:
                raise WeatherDataError(f"Missing NASA POWER parameter '{param}'.")

    def _save_cache(self, cache_path: Path, payload: dict[str, Any]) -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle)

    def _load_cache(self, cache_path: Path) -> dict[str, Any]:
        if not cache_path.exists():
            raise WeatherDataError(f"NASA POWER cache file not found: {cache_path}")
        try:
            with cache_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, ValueError) as exc:
            raise WeatherDataError(f"Failed to read NASA POWER cache {cache_path}: {exc}") from exc
        self._validate_payload(payload)
        return payload
