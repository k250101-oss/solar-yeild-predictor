# Solar Panel Yield Estimator

**Course:** Programming For AI (BAI-3C) — FAST National University of Computer & Emerging Sciences (Karachi Campus)  
**Repository:** [github.com/k250101-oss/solar-yeild-predictor](https://github.com/k250101-oss/solar-yeild-predictor)

| Roll No. | Team Member | Primary Module Ownership |
| :--- | :--- | :--- |
| `25k-0101` | **Adeel Sabar** | Multi-source weather ingestion, data cleaning pipeline, FastAPI service, and custom-location web UI |
| `25K-0019` | **Syed Yahya Raza** | Temporal feature engineering, clear-sky ratio modeling, calibrated classification, and residual diagnostics |
| `25k-0033` | **Huzaifa Iftikhar** | Seasonal Solar Day Score, PV energy/payback calculator, OpenCV vision batching, and NumPy self-attention |

---

## Overview

Solar Panel Yield Estimator predicts next-day shortwave solar radiation (`MJ/m^2`), normalized specific PV yield (`kWh/kWp`), and seasonal sky quality (`Poor`, `OK`, `Good`) across Pakistani solar climates and custom global coordinates. The system combines dual-source reanalysis and forecast data, 59 engineered temporal and astronomical features, time-series cross-validated regressors and calibrated classifiers, an empirically validated **Solar Day Score (0–100)**, a residential **Energy & Payback Calculator**, and interactive course modules for **OpenCV heatmap processing** and **Transformer self-attention**.

---

## Dataset & Sources

All datasets are included locally under `data/raw/` and `data/processed/` and support offline fallback when live API calls are unavailable.

| Source | Endpoint URL | Variables Retrieved | Coverage |
| :--- | :--- | :--- | :--- |
| **Open-Meteo Historical Archive** | `https://archive-api.open-meteo.com/v1/archive` | `shortwave_radiation_sum`, `cloud_cover_mean`, `temperature_2m_mean`, `temperature_2m_max`, `relative_humidity_2m_mean`, `precipitation_sum` | 5 Pakistani cities (`2021-01-01` to `2025-12-31`) |
| **Open-Meteo Historical Forecast (NWP)** | `https://historical-forecast-api.open-meteo.com/v1/forecast` | `cloud_cover_mean`, `temperature_2m_mean`, `precipitation_sum`, `wind_speed_10m_max` | Aligned daily `t+1` NWP history (`2021–2025`) |
| **Open-Meteo Forecast & Geocoding** | `https://api.open-meteo.com/v1/forecast` & `https://geocoding-api.open-meteo.com/v1/search` | Recent 8-day observed window + 2-day NWP forecast + city coordinates | Live inference for preset & custom global sites |
| **NASA POWER Daily RE API** | `https://power.larc.nasa.gov/api/temporal/daily/point` | `ALLSKY_SFC_SW_DWN`, `CLRSKY_SFC_SW_DWN`, `ALLSKY_KT`, `T2M`, `WS2M`, `RH2M` | Co-aligned 5-city wind, clearness & irradiance (`2021–2025`) |

- **Processed Multi-Site Dataset:** `data/processed/multisite_weather_clean.csv` — **9,130 rows × 31 columns**, **0 missing values** (`1,826` days × `5` cities).
- **Primary Karachi Dataset:** `data/processed/weather_clean.csv` — **1,826 days** (`2021-01-01` to `2025-12-31`), radiation mean `19.29 MJ/m^2` (range `3.46–27.91 MJ/m^2`).
- **Temporal & Spatial Evaluation Split:**
  - **Training (`2021-01-08` to `2024-12-31`):** `5,816` samples across 4 sites (`Islamabad`, `Karachi`, `Lahore`, `Quetta`).
  - **Temporal Test (`2025-01-01` to `2025-12-31`):** `1,460` future samples across the 4 training sites.
  - **Unseen Spatial Hold-Out (`2025`):** `365` samples from `Multan` (Hot Desert Plains, never seen during training).

---

## Verified Benchmark Results

### 1. Next-Day Radiation & Specific Yield Regression

| Model / Baseline | 2025 4-City MAE | 2025 4-City RMSE | 2025 4-City R^2 | Multan Unseen MAE | Multan Unseen R^2 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Persistence (`Tomorrow = Today`) | 1.6416 | 2.8224 | 0.7352 | 1.2097 | 0.7263 |
| Day-of-Year Historical Mean | 2.9210 | 3.7952 | 0.5213 | 1.5729 | 0.6901 |
| Linear Regression (`MJ/m^2`) | 1.1081 | 1.6027 | 0.9146 | 1.0708 | 0.8939 |
| Ridge (`alpha=10.0`, `MJ/m^2`) | 1.1000 | 1.6023 | 0.9147 | **1.0337** | **0.8965** |
| **Gradient Boosting (`ClearSkyRatioRegressor`)** | **0.8385** | **1.4086** | **0.9341** | 1.1548 | 0.8486 |
| **Gradient Boosting (Yield `kWh/kWp`)** | **0.1653** | **0.2725** | **0.9244** | **0.1954** | 0.8300 |
| Linear Regression (Yield `kWh/kWp`) | 0.2124 | 0.3102 | 0.9021 | 0.2031 | **0.8666** |

### 2. Seasonal Solar-Day Classification (`Poor <= 0.7488`, `OK <= 0.8607`, `Good > 0.8607` Clear-Sky Ratio)

All five classifiers are wrapped in 5-fold Platt sigmoid `CalibratedClassifierCV`.

| Classifier | 5-Fold CV Accuracy | 2025 Test Accuracy | 2025 Macro F1 | Multan Unseen Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| Majority Class Baseline (`Good`) | — | 34.52% | 0.1711 | 9.32% |
| KNN (`k=11`) | 70.94% | 80.55% | 0.8040 | 73.42% |
| Logistic Regression (`C=1.0`) | 80.97% | 83.29% | 0.8283 | 78.08% |
| Decision Tree (`max_depth=5`) | 76.76% | 84.79% | 0.8478 | **82.74%** |
| MLP Neural Network (`(32,)`) | 81.18% | 84.86% | 0.8470 | 81.64% |
| **Gradient Boosting (`depth=3, leaves=15`)** | **81.34%** | **86.44%** | **0.8630** | 80.27% |

### 3. Solar Day Score Weight Selection & Residual Diagnostics

- **Selected Score Weights:** `Weather-Adjusted (0.50 Radiation Percentile + 0.35 Cloud Clarity + 0.15 Thermal Comfort)` achieved `pred_vs_actual_score_corr = 0.9733` and `score_mae = 3.7` on `2025` Karachi days (`±15` day-of-year circular seasonal window).
- **Residual Sensitivity:** Lowest error occurs in `Autumn` (`MAE = 0.350 MJ/m^2, R^2 = 0.941`) and `Clear (<25% cloud)` conditions (`MAE = 0.598 MJ/m^2, R^2 = 0.957`); highest error occurs during `Monsoon` (`MAE = 1.347 MJ/m^2`) and `Cloudy (>60%)` days (`MAE = 1.585 MJ/m^2`).

---

## Repository Structure

```text
├── config.json                                   # Multi-site coordinates, panel defaults, and file paths
├── requirements.txt                              # Core Python dependencies
├── run.py                                        # Local Uvicorn launcher (127.0.0.1:8000)
├── src/
│   ├── config.py                                 # Typed dataclass configuration loader
│   ├── weather_client.py                         # Open-Meteo & NASA POWER API clients with JSON cache
│   ├── data_pipeline.py                          # Cleaning, astronomical clear-sky, fusion & PV yield model
│   ├── features.py                               # 59-feature lag/rolling/geometry/NWP feature matrix
│   ├── models.py                                 # ClearSkyRatioRegressor, TimeSeriesSplit CV, calibration
│   ├── solar_score.py                            # Seasonal Solar Day Score & PV energy/payback math
│   ├── vision_attention.py                       # OpenCV Turbo heatmap batcher & NumPy Self-Attention
│   ├── pipeline.py                               # End-to-end SolarProjectService orchestrator
│   └── api.py                                    # FastAPI REST endpoints & no-store static asset serving
├── web/
│   └── index.html                                # Self-contained "Sky Is the Interface" UI
├── data/
│   ├── raw/                                      # Cached Open-Meteo, Historical NWP & NASA POWER JSONs
│   └── processed/                                # multisite_weather_clean.csv & weather_clean.csv
├── models/
│   ├── artifacts.joblib                          # Serialized models, scalers, and seasonal references
│   └── metrics.json                              # Full CV, test, unseen-site, and residual benchmarks
├── scripts/
│   └── generate_deliverables.py                  # Rebuilds publication figures, PDF report & PPTX deck
└── docs/
    ├── Project_Proposal.docx                     # Original BAI-3C Project Proposal
    ├── Solar_Panel_Yield_Estimator_Report.pdf    # Final Lab Project Report (PDF)
    ├── Solar_Panel_Yield_Estimator_Report.docx   # Editable Word copy for plagiarism/AI check upload
    ├── Solar_Panel_Yield_Presentation.pptx       # Project Defense Presentation (12 slides)
    ├── Team_Roles_and_Viva_Guide.md              # 3-member role breakdown & viva preparation guide
    └── figures/                                  # High-DPI evaluation plots embedded in report & slides
```

---

## Setup & Running Locally

```powershell
pip install -r requirements.txt
python run.py
```

Open `http://127.0.0.1:8000` in your browser.

### Key API Endpoints
- `GET /api/bootstrap` — Initial site list, trained model metrics, score validation, OpenCV heatmap batch, and live Karachi prediction.
- `GET /api/geocode?q=<city>` — Resolves global locations via Open-Meteo Geocoding API.
- `GET /api/explore?city=<name>` — Returns historical climatology matrices for preset or custom coordinates.
- `POST /api/predict` — Runs live or custom-simulated weather inference and 10-year PV payback analysis.
- `POST /api/attention` — Computes `Softmax(Q K^T / sqrt(d_k)) V` weights for custom sentences.
- `POST /api/retrain` — Re-runs feature generation, 5-fold CV tuning, and artifact serialization.
