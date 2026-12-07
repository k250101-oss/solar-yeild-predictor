from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LocationConfig:
    city: str
    latitude: float
    longitude: float
    timezone: str


@dataclass(frozen=True)
class SiteConfig:
    city: str
    latitude: float
    longitude: float
    elevation_m: float
    optimal_tilt_deg: float
    climate_zone: str
    timezone: str
    held_out: bool


@dataclass(frozen=True)
class DataConfig:
    start_date: str
    end_date: str
    test_year: int
    raw_cache_path: Path
    recent_cache_path: Path
    raw_sites_dir: Path
    clean_csv_path: Path
    multisite_csv_path: Path


@dataclass(frozen=True)
class SolarSystemConfig:
    panel_kw: float
    performance_ratio: float
    system_cost: float
    electricity_price: float
    currency: str


@dataclass(frozen=True)
class ModelConfig:
    artifacts_path: Path
    metrics_path: Path
    random_state: int


@dataclass(frozen=True)
class AppConfig:
    root_dir: Path
    location: LocationConfig
    sites: list[SiteConfig]
    data: DataConfig
    solar_system: SolarSystemConfig
    model: ModelConfig


class ConfigManager:
    def __init__(self, config_path: Path | str | None = None) -> None:
        self.root_dir = Path(__file__).resolve().parent.parent
        self.config_path = Path(config_path) if config_path else self.root_dir / "config.json"

    def load(self) -> AppConfig:
        with self.config_path.open("r", encoding="utf-8") as handle:
            raw: dict[str, Any] = json.load(handle)

        loc = raw["location"]
        dat = raw["data"]
        sol = raw["solar_system"]
        mod = raw["model"]
        sites = [
            SiteConfig(
                city=str(s["city"]),
                latitude=float(s["latitude"]),
                longitude=float(s["longitude"]),
                elevation_m=float(s["elevation_m"]),
                optimal_tilt_deg=float(s["optimal_tilt_deg"]),
                climate_zone=str(s["climate_zone"]),
                timezone=str(s["timezone"]),
                held_out=bool(s["held_out"]),
            )
            for s in raw.get("sites", [])
        ]

        return AppConfig(
            root_dir=self.root_dir,
            location=LocationConfig(
                city=str(loc["city"]),
                latitude=float(loc["latitude"]),
                longitude=float(loc["longitude"]),
                timezone=str(loc["timezone"]),
            ),
            sites=sites,
            data=DataConfig(
                start_date=str(dat["start_date"]),
                end_date=str(dat["end_date"]),
                test_year=int(dat["test_year"]),
                raw_cache_path=self._resolve(dat["raw_cache_path"]),
                recent_cache_path=self._resolve(dat["recent_cache_path"]),
                raw_sites_dir=self._resolve(dat.get("raw_sites_dir", "data/raw/sites")),
                clean_csv_path=self._resolve(dat["clean_csv_path"]),
                multisite_csv_path=self._resolve(
                    dat.get("multisite_csv_path", "data/processed/multisite_weather_clean.csv")
                ),
            ),
            solar_system=SolarSystemConfig(
                panel_kw=float(sol["panel_kw"]),
                performance_ratio=float(sol["performance_ratio"]),
                system_cost=float(sol["system_cost"]),
                electricity_price=float(sol["electricity_price"]),
                currency=str(sol["currency"]),
            ),
            model=ModelConfig(
                artifacts_path=self._resolve(mod["artifacts_path"]),
                metrics_path=self._resolve(mod["metrics_path"]),
                random_state=int(mod["random_state"]),
            ),
        )

    def _resolve(self, relative_or_abs: str) -> Path:
        candidate = Path(relative_or_abs)
        if candidate.is_absolute():
            return candidate
        return self.root_dir / candidate
