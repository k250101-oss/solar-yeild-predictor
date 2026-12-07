from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.pipeline import SolarProjectService
from src.weather_client import WeatherDataError


ROOT_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT_DIR / "web"

app = FastAPI(title="Solar Panel Yield Estimator")
service = SolarProjectService()


@app.middleware("http")
async def disable_static_cache(request: Request, call_next: Any) -> Response:
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/assets/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response


class PredictRequest(BaseModel):
    city: str = "Karachi"
    latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude: float | None = Field(default=None, ge=-180.0, le=180.0)
    elevation_m: float | None = Field(default=None, ge=-500.0, le=9000.0)
    optimal_tilt_deg: float | None = Field(default=None, ge=0.0, le=90.0)
    timezone: str | None = None
    mode: str = "live"
    classifier: str | None = None
    regressor: str | None = None
    panel_kw: float = Field(default=5.0, gt=0.0, le=500.0)
    performance_ratio: float = Field(default=0.78, gt=0.1, le=1.0)
    system_cost: float = Field(default=750000.0, gt=0.0)
    electricity_price: float = Field(default=45.0, gt=0.0)
    radiation_mj: float = Field(default=20.0, ge=0.0, le=40.0)
    cloud_cover: float = Field(default=18.0, ge=0.0, le=100.0)
    temperature_mean: float = Field(default=28.0, ge=-20.0, le=55.0)
    humidity: float = Field(default=55.0, ge=0.0, le=100.0)
    precipitation: float = Field(default=0.0, ge=0.0, le=500.0)
    wind_speed_ms: float = Field(default=3.5, ge=0.0, le=40.0)


class AttentionRequest(BaseModel):
    sentence: str = Field(min_length=1, max_length=240)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/bootstrap")
def bootstrap() -> dict[str, Any]:
    return service.get_bootstrap_data()


@app.get("/api/geocode")
def geocode(q: str) -> dict[str, Any]:
    try:
        return {"results": service.geocode(q)}
    except WeatherDataError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/explore")
def explore(
    city: str = "Karachi",
    latitude: float | None = None,
    longitude: float | None = None,
    elevation_m: float | None = None,
    timezone: str | None = None,
) -> dict[str, Any]:
    try:
        return service.get_site_exploration(
            city=city,
            latitude=latitude,
            longitude=longitude,
            elevation_m=elevation_m,
            timezone=timezone,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except WeatherDataError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/predict")
def predict(request: PredictRequest) -> dict[str, Any]:
    try:
        return service.predict_tomorrow(request.model_dump(exclude_none=True))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except WeatherDataError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/attention")
def attention(request: AttentionRequest) -> dict[str, Any]:
    try:
        return service.compute_attention(request.sentence)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/retrain")
def retrain() -> dict[str, Any]:
    service.ensure_ready(force_retrain=True)
    return {"status": "retrained", "bootstrap": service.get_bootstrap_data()}


if WEB_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(WEB_DIR)), name="assets")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")
