import base64
from html import escape
import json
from pathlib import Path
import subprocess
import sys

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "docs"
FIG_DIR = DOCS_DIR / "figures"
BUILD_DIR = DOCS_DIR / "build"
BUILD_DIR.mkdir(parents=True, exist_ok=True)


def img_data_uri(filename: str) -> str:
    data = (FIG_DIR / filename).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def build_report_content(metrics: dict, df: pd.DataFrame) -> dict:
    city_summary = []
    for city in ["Karachi", "Lahore", "Islamabad", "Quetta", "Multan"]:
        sub = df[df["city"] == city]
        city_summary.append(
            {
                "city": city,
                "lat": round(float(sub["latitude"].iloc[0]), 4),
                "lon": round(float(sub["longitude"].iloc[0]), 4),
                "elev": int(round(float(sub["elevation_m"].iloc[0]))),
                "tilt": int(round(float(sub["optimal_tilt_deg"].iloc[0]))),
                "zone": str(sub["climate_zone"].iloc[0]),
                "role": "Held-out Test" if bool(sub["held_out"].iloc[0]) else "Train (21-24) / Test (25)",
                "rad_mean": round(float(sub["shortwave_radiation_sum"].mean()), 2),
                "cloud_mean": round(float(sub["cloud_cover_mean"].mean()), 1),
                "wind_mean": round(float(sub["wind_speed_ms"].mean()), 2),
                "yield_mean": round(float(sub["normalized_yield_kwh_kwp"].mean()), 2),
            }
        )

    split = metrics["split"]
    reg = metrics["regression_models"]
    unseen_reg = metrics["unseen_regression_models"]
    base_reg = metrics["baselines"]["regression"]
    unseen_base_reg = metrics["unseen_baselines"]["regression"]
    yld = metrics["yield_models"]
    unseen_yld = metrics["unseen_yield_models"]
    cls = metrics["classification_models"]
    unseen_cls = metrics["unseen_classification_models"]
    res = metrics["residuals"]

    sections = [
        {
            "heading": "Abstract",
            "paragraphs": [
                "Solar Panel Yield Estimator is a practical weather forecasting and solar sizing application built for Pakistani households and small installations. Many rooftop solar buyers only hear generic annual averages from installers, which leaves them guessing how much energy panels actually generate on winter haze days, monsoon afternoons, or hot dusty weeks. Our project predicts tomorrow's solar radiation in MJ/m², estimates expected electricity generation in kWh/kWp after temperature and dust losses, rates the day seasonally as Poor, OK, or Good, and converts those numbers into daily savings and an estimated payback period.",
                "To train and test these predictions honestly, we collected five full years of daily records (1 January 2021 to 31 December 2025) across five Pakistani cities: Karachi, Lahore, Islamabad, Quetta, and Multan. Every city combines Open-Meteo archive reanalysis, Open-Meteo next-day numerical weather prediction (NWP) archives, and NASA POWER satellite parameters, yielding 9,130 clean daily rows with zero missing values. Four cities from 2021 to 2024 form the training split (5,816 samples), all four cities in 2025 form the temporal test split (1,460 samples), and Multan in 2025 (365 samples) is kept completely unseen during training to measure geographic transfer.",
                "Rather than regressing raw radiation directly from scratch, our best model wraps HistGradientBoostingRegressor inside a clear-sky ratio wrapper anchored to astronomical geometry. On the 2025 four-city test set it reaches MAE = 0.8385 MJ/m² and R² = 0.9341, cutting error nearly in half compared to the persistence baseline (MAE = 1.6416 MJ/m²). For normalized specific yield it reaches MAE = 0.1653 kWh/kWp (R² = 0.9244), while Platt-calibrated Gradient Boosting classifies seasonal sky quality at 86.44% accuracy. On unseen Multan, Ridge regression generalizes slightly better for raw irradiance (MAE = 1.0337 vs. 1.1548 MJ/m²), a pattern our residual analysis explains cleanly.",
            ],
        },
        {
            "heading": "1. Project Objectives",
            "paragraphs": [
                "When we drafted the initial proposal for Programming For AI (BAI-3C), our goal was to connect every core lab topic inside one coherent engineering system rather than building disconnected toy scripts. As the codebase grew beyond the original single-city notebook plan into a live FastAPI application, we formalized six concrete technical objectives:",
            ],
            "bullets": [
                "Collect and fuse multi-source daily weather records from Open-Meteo and NASA POWER across contrasting climates in Pakistan, with local JSON caches so evaluation and inference keep working offline.",
                "Design a strict time-aware feature pipeline that merges 3-day lags, 7-day rolling windows, deterministic astronomical solar geometry, and next-day NWP forecasts without leaking future targets.",
                "Compare persistence and seasonal historical-mean baselines against linear models and clear-sky-anchored gradient boosting for both radiation (MJ/m²) and cell-temperature-adjusted specific yield (kWh/kWp).",
                "Build a seasonally fair and probability-calibrated Poor/OK/Good day classifier across five model families (KNN, Decision Tree, Logistic Regression, MLP Neural Network, and Gradient Boosting).",
                "Validate a custom 0-100 Solar Day Score alongside a realistic photovoltaic energy and financial payback calculator incorporating wind cooling, dust soiling, tariff rates, and installation cost.",
                "Integrate OpenCV heatmap batching, a NumPy Transformer self-attention visualizer, and a browser interface capable of live worldwide geocoding and scenario simulation.",
            ],
        },
        {
            "heading": "2. Dataset Description and Sources",
            "paragraphs": [
                "A recurring weakness in student solar projects is relying on a single clean CSV downloaded once from Kaggle, which rarely matches live forecast APIs at inference time. We instead assembled our dataset directly from three primary public scientific APIs (implemented in src/weather_client.py and src/data_pipeline.py) and stored both the raw cached JSON responses and the fused tabular datasets directly inside the project repository under data/raw/ and data/processed/.",
            ],
            "tables": [
                {
                    "caption": "Table 1: External API Sources and Exact Variables Stored in Repository Datasets",
                    "headers": ["Source / Provider", "Reference Endpoint", "Variables Used", "Role in Pipeline"],
                    "rows": [
                        [
                            "Open-Meteo Historical Weather API",
                            "https://archive-api.open-meteo.com/v1/archive",
                            "shortwave_radiation_sum, cloud_cover_mean, temperature_2m_mean, temperature_2m_max, relative_humidity_2m_mean, precipitation_sum",
                            "Primary radiation target & surface weather lags (2021-2025)",
                        ],
                        [
                            "Open-Meteo Historical Forecast (NWP)",
                            "https://historical-forecast-api.open-meteo.com/v1/forecast",
                            "cloud_cover_mean, temperature_2m_mean, precipitation_sum, wind_speed_10m_max",
                            "Aligned next-day (t+1) weather guidance without archive leakage",
                        ],
                        [
                            "NASA POWER Daily RE API",
                            "https://power.larc.nasa.gov/api/temporal/daily/point",
                            "ALLSKY_SFC_SW_DWN, CLRSKY_SFC_SW_DWN, ALLSKY_KT, T2M, WS2M, RH2M",
                            "Satellite irradiance cross-check, clearness index Kt, and 2m wind speed",
                        ],
                        [
                            "Open-Meteo Forecast & Geocoding API",
                            "https://api.open-meteo.com/v1/forecast & geocoding-api.open-meteo.com",
                            "Past 8-day window + 2-day NWP + latitude/longitude/elevation",
                            "Live tomorrow inference for preset Pakistani cities & custom global sites",
                        ],
                    ],
                },
                {
                    "caption": "Table 2: Repository Dataset Files Included for Submission and Reproducibility",
                    "headers": ["File Path", "Format / Size", "Contents"],
                    "rows": [
                        ["data/processed/multisite_weather_clean.csv", "CSV (9,130 rows x 31 cols)", "Cleaned fused 5-city dataset (2021-01-01 to 2025-12-31), 0 missing values"],
                        ["data/processed/weather_clean.csv", "CSV (1,826 rows)", "Single-site Karachi archive baseline from Open-Meteo (mean 19.29 MJ/m²)"],
                        ["data/raw/sites/<city>_*.json", "JSON (22 cache files)", "Raw Open-Meteo archive, NWP forecast, recent window & NASA POWER payloads per city"],
                    ],
                },
                {
                    "caption": "Table 3: Summary Climatology Across the Five Selected Sites (2021-2025, 1,826 Days Each)",
                    "headers": ["City", "Lat / Lon", "Elev (m)", "Tilt (deg)", "Mean Rad (MJ/m²)", "Mean Cloud (%)", "Mean Wind (m/s)", "Mean Yield (kWh/kWp)", "Split Role"],
                    "rows": [
                        [
                            r["city"],
                            f"{r['lat']}, {r['lon']}",
                            str(r["elev"]),
                            str(r["tilt"]),
                            f"{r['rad_mean']:.2f}",
                            f"{r['cloud_mean']:.1f}",
                            f"{r['wind_mean']:.2f}",
                            f"{r['yield_mean']:.2f}",
                            r["role"],
                        ]
                        for r in city_summary
                    ],
                },
            ],
            "paragraphs_after": [
                "During data cleaning (WeatherDataPipeline in src/data_pipeline.py), duplicate timestamps were resolved by keeping the latest observation, missing gaps were checked on a strict daily frequency index via time interpolation followed by forward/backward fill, and NASA sentinel values below -900 were masked prior to interpolation. Across all 9,130 fused rows in multisite_weather_clean.csv, zero missing values remain. Notice in Table 3 why multi-site fusion matters: Quetta receives the highest mean radiation (21.54 MJ/m²) at 1,680 m altitude, while coastal Karachi receives higher 2m wind speed (3.53 m/s vs. 1.49 m/s in Lahore), cooling panel cells slightly and keeping its mean specific yield at 3.81 kWh/kWp.",
            ],
            "figure": {
                "file": "fig1_multisite_climatology.png",
                "caption": "Figure 1: Five-year (2021-2025) monthly solar radiation curves across the five Pakistani cities (left) and mean normalized specific yield paired with cooling wind speed (right).",
            },
        },
        {
            "heading": "3. Methodology and Implementation Details",
            "paragraphs": [
                "Instead of packing everything into one script, we structured src/ into modular single-responsibility components orchestrated by SolarProjectService (src/pipeline.py) and exposed over REST endpoints in src/api.py. Table 4 summarizes the module architecture and team responsibility division.",
            ],
            "tables": [
                {
                    "caption": "Table 4: System Modules and Three-Member Engineering Ownership",
                    "headers": ["Module / File", "Primary Contributor", "Key Classes / Responsibility"],
                    "rows": [
                        ["src/config.py, src/weather_client.py, src/data_pipeline.py", "Adeel Sabar (25k-0101)", "ConfigManager, WeatherClient, NasaPowerClient, multi-source fusion & PV yield physics"],
                        ["src/api.py, run.py, web/index.html", "Adeel Sabar (25k-0101)", "FastAPI routes (/api/predict, /api/geocode, /api/explore), custom location UI"],
                        ["src/features.py, src/models.py", "Syed Yahya Raza (25K-0019)", "FeatureEngineer (59 features), ClearSkyRatioRegressor, TimeSeriesSplit CV & Platt calibration"],
                        ["src/solar_score.py, src/vision_attention.py", "Huzaifa Iftikhar (25k-0033)", "SolarScoreCalculator, payback engine, SolarHeatmapProcessor (OpenCV), SelfAttentionDemo"],
                    ],
                }
            ],
            "paragraphs_after": [
                "3.1 Physics-Grounded Target and Clear-Sky Geometry: Daily photovoltaic output does not scale with sunlight alone; hot air raises module temperature and lowers silicon voltage efficiency, while urban dust coats glass surfaces. In compute_normalized_specific_yield (src/data_pipeline.py), we convert Open-Meteo shortwave radiation H (MJ/m²) to peak sun hours (PSH = H / 3.6), approximate cell temperature from ambient air temperature and NASA 2m wind cooling via T_cell = T_air + 22.0 * (PSH / 6.0) / (1 + 0.25 * WS2M), apply a -0.4%/deg C thermal coefficient above 25 deg C (clamped to [0.75, 1.05]), and multiply by base PR = 0.78 and a 4% dust soiling factor (0.96). On clear December days in Karachi this brings effective PR to roughly 0.73-0.75, matching realistic rooftop installations.",
                "We also compute deterministic astronomical clear-sky irradiance H_clr using the ASCE solar geometry formulation (compute_clear_sky_radiation_mj): day angle, solar declination, sunset hour angle, extraterrestrial radiation H_0, and elevation transmittance (0.75 + 2e-5 * elev) * H_0. This deterministic anchor gives every model an exact seasonal ceiling for tomorrow without peeking at tomorrow's weather.",
                "3.2 Feature Matrix (59 Features) and Strict Splitting: FeatureEngineer (src/features.py) builds 59 predictors per day from four groups: (a) 3-day lags (lag_0, lag_1, lag_2) of 11 core weather and ratio variables (33 features); (b) 3-day rolling means, 1-day weather deltas (cloud, Kt, humidity, temperature), and 7-day rolling averages (12 features); (c) target-date astronomical descriptors including cyclical day-of-year sine/cosine, solar noon elevation, daylight length, target_clear_sky_mj, and target_clear_sky_yield (6 features); (d) tomorrow's NWP guidance (nwp_cloud_t1, nwp_temp_t1, nwp_precip_t1, nwp_wind_t1) plus site coordinates/elevation/tilt (8 features). All data splits respect calendar chronology: 2021-01-08 through 2024-12-31 across Karachi, Lahore, Islamabad, and Quetta form the 5,816-row training matrix, 2025 across those four cities forms the 1,460-row future test set, and Multan in 2025 (365 rows) acts as an isolated unseen test city.",
                "3.3 Clear-Sky Ratio Regression and Calibrated Seasonal Classification: Instead of letting gradient boosted trees memorize seasonal radiation totals city by city, ClearSkyRatioRegressor (src/models.py) divides the training target by the known clear-sky anchor (y / H_clr, clipped to [0, 1.25]), trains HistGradientBoostingRegressor on the atmospheric attenuation ratio across a 16-configuration 5-fold TimeSeriesSplit grid search (loss in {absolute_error, squared_error}, leaves in {15, 31}, min_samples_leaf in {20, 50}, l2 in {1.0, 5.0}), and multiplies the predicted ratio back by target_clear_sky_mj at inference time. That simple structural trick stops tree leaves from predicting out-of-range winter values when moved to new latitudes.",
                "For classifying solar days into Poor, OK, and Good, we fixed an important modeling flaw discovered during testing. Earlier prototypes split classes using raw year-wide radiation percentiles, which automatically tagged normal clear winter days in December (around 13.7 MJ/m²) as Poor with 98.1% confidence simply because December receives less daylight than May. Switching class labels to training-split tertiles of the clear-sky ratio (Poor <= 0.7488, OK <= 0.8607, Good > 0.8607) compares every day fairly against what is astronomically possible on that calendar date. We then tuned five classifier families with 5-fold TimeSeriesSplit CV and wrapped each winning estimator in 5-fold Platt sigmoid calibration (CalibratedClassifierCV, method='sigmoid') so predicted probabilities stay honest near class boundaries. While implementing MLPClassifier, scikit-learn 1.7.1 raised a TypeError inside early_stopping when given string class labels; turning early_stopping off with stronger L2 regularization (alpha=1.0, max_iter=2000) resolved the crash without losing convergence.",
                "3.4 Solar Day Score, OpenCV Vision Batching, and Self-Attention: SolarScoreCalculator (src/solar_score.py) scores tomorrow from 0 to 100 by blending a seasonal radiation percentile (computed against training days within +/-15 circular day-of-year days), cloud clarity (100 - cloud_cover), and thermal comfort penalty above 25 deg C. Three weight presets (Radiation-Focused 0.70/0.20/0.10, Balanced 0.60/0.25/0.15, Weather-Adjusted 0.50/0.35/0.15) are evaluated automatically on the 2025 validation set, selecting Weather-Adjusted because it minimizes predicted-vs-actual score MAE. For the remaining AI lab course modules (src/vision_attention.py), SolarHeatmapProcessor turns Karachi's 5x12 month-by-year radiation table into a (5, 64, 64, 3) float32 RGB image batch via OpenCV resizing, center cropping, and COLORMAP_TURBO mapping, while SelfAttentionDemo computes deterministic SHA-256 token embeddings with sinusoidal positional encodings and outputs Softmax(Q K^T / sqrt(d_k)) V weights (d_model=16, d_k=8) in pure NumPy.",
                "3.5 Live Web Application and Caching Fix: We originally served three separate files (index.html, styles.css, app.js), which caused browsers to pair cached old JavaScript with updated HTML routes and stall on a 'Loading...' badge after adding custom location support. Merging the frontend into a single self-contained web/index.html alongside a no-store HTTP middleware in src/api.py resolved the caching bug cleanly. The interface presents a dynamic sky backdrop tied to predicted Solar Day Score, three scrolling forecast bands (Verdict, 10-year Payback SVG curve, and Score breakdown), an Adjust drawer with Live/Simulate weather toggles and worldwide Open-Meteo geocoding, plus secondary tabs for Models, Explorer, and Vision & Attention.",
            ],
        },
        {
            "heading": "4. Experimental Results and Analysis",
            "paragraphs": [
                "All quantitative metrics reported in this section come directly from running the full pipeline saved in models/metrics.json on strictly out-of-sample 2025 data (n = 1,460 across four trained cities) and unseen Multan (n = 365).",
            ],
            "tables": [
                {
                    "caption": "Table 5: Next-Day Radiation (MJ/m²) and Normalized Yield (kWh/kWp) Regression Results",
                    "headers": ["Model / Baseline", "2025 CV MAE", "2025 Test MAE", "2025 RMSE", "2025 R²", "Multan Unseen MAE", "Multan R²"],
                    "rows": [
                        ["Baseline: Day-of-Year Mean (Rad)", "-", f"{base_reg['Day-of-Year Historical Mean']['mae']:.4f}", f"{base_reg['Day-of-Year Historical Mean']['rmse']:.4f}", f"{base_reg['Day-of-Year Historical Mean']['r2']:.4f}", f"{unseen_base_reg['Day-of-Year Historical Mean']['mae']:.4f}", f"{unseen_base_reg['Day-of-Year Historical Mean']['r2']:.4f}"],
                        ["Baseline: Persistence t = t-1 (Rad)", "-", f"{base_reg['Persistence (Tomorrow = Today)']['mae']:.4f}", f"{base_reg['Persistence (Tomorrow = Today)']['rmse']:.4f}", f"{base_reg['Persistence (Tomorrow = Today)']['r2']:.4f}", f"{unseen_base_reg['Persistence (Tomorrow = Today)']['mae']:.4f}", f"{unseen_base_reg['Persistence (Tomorrow = Today)']['r2']:.4f}"],
                        ["Linear Regression (Radiation)", f"{reg['Linear Regression']['cv_mae_mean']:.4f}", f"{reg['Linear Regression']['mae']:.4f}", f"{reg['Linear Regression']['rmse']:.4f}", f"{reg['Linear Regression']['r2']:.4f}", f"{unseen_reg['Linear Regression']['mae']:.4f}", f"{unseen_reg['Linear Regression']['r2']:.4f}"],
                        ["Ridge alpha=10.0 (Radiation)", f"{reg['Ridge (alpha=10.0)']['cv_mae_mean']:.4f}", f"{reg['Ridge (alpha=10.0)']['mae']:.4f}", f"{reg['Ridge (alpha=10.0)']['rmse']:.4f}", f"{reg['Ridge (alpha=10.0)']['r2']:.4f}", f"{unseen_reg['Ridge (alpha=10.0)']['mae']:.4f}", f"{unseen_reg['Ridge (alpha=10.0)']['r2']:.4f}"],
                        ["Gradient Boosting ClearSkyRatio (Rad)", f"{reg['Gradient Boosting']['cv_mae_mean']:.4f}", f"{reg['Gradient Boosting']['mae']:.4f}", f"{reg['Gradient Boosting']['rmse']:.4f}", f"{reg['Gradient Boosting']['r2']:.4f}", f"{unseen_reg['Gradient Boosting']['mae']:.4f}", f"{unseen_reg['Gradient Boosting']['r2']:.4f}"],
                        ["Linear Regression (Yield kWh/kWp)", f"{yld['Linear Regression (Yield)']['cv_mae_mean']:.4f}", f"{yld['Linear Regression (Yield)']['mae']:.4f}", f"{yld['Linear Regression (Yield)']['rmse']:.4f}", f"{yld['Linear Regression (Yield)']['r2']:.4f}", f"{unseen_yld['Linear Regression (Yield)']['mae']:.4f}", f"{unseen_yld['Linear Regression (Yield)']['r2']:.4f}"],
                        ["Gradient Boosting (Yield kWh/kWp)", f"{yld['Gradient Boosting (Yield)']['cv_mae_mean']:.4f}", f"{yld['Gradient Boosting (Yield)']['mae']:.4f}", f"{yld['Gradient Boosting (Yield)']['rmse']:.4f}", f"{yld['Gradient Boosting (Yield)']['r2']:.4f}", f"{unseen_yld['Gradient Boosting (Yield)']['mae']:.4f}", f"{unseen_yld['Gradient Boosting (Yield)']['r2']:.4f}"],
                    ],
                },
                {
                    "caption": "Table 6: Calibrated Seasonal Sky Classification Performance (Classes: Poor, OK, Good)",
                    "headers": ["Classifier (Selected Hyperparameter)", "5-Fold CV Acc", "2025 Test Acc", "2025 Macro F1", "Multan Unseen Acc", "Multan Macro F1"],
                    "rows": [
                        ["Majority Baseline (Good)", "-", f"{metrics['baselines']['classification']['Majority Class (Good)']['accuracy']*100:.2f}%", f"{metrics['baselines']['classification']['Majority Class (Good)']['f1_macro']:.4f}", f"{metrics['unseen_baselines']['classification']['Majority Class (Good)']['accuracy']*100:.2f}%", f"{metrics['unseen_baselines']['classification']['Majority Class (Good)']['f1_macro']:.4f}"],
                        ["KNN (k=11)", f"{cls['KNN']['cv_accuracy_mean']*100:.2f}%", f"{cls['KNN']['accuracy']*100:.2f}%", f"{cls['KNN']['f1_macro']:.4f}", f"{unseen_cls['KNN']['accuracy']*100:.2f}%", f"{unseen_cls['KNN']['f1_macro']:.4f}"],
                        ["Logistic Regression (C=1.0)", f"{cls['Logistic Regression']['cv_accuracy_mean']*100:.2f}%", f"{cls['Logistic Regression']['accuracy']*100:.2f}%", f"{cls['Logistic Regression']['f1_macro']:.4f}", f"{unseen_cls['Logistic Regression']['accuracy']*100:.2f}%", f"{unseen_cls['Logistic Regression']['f1_macro']:.4f}"],
                        ["Decision Tree (max_depth=5)", f"{cls['Decision Tree']['cv_accuracy_mean']*100:.2f}%", f"{cls['Decision Tree']['accuracy']*100:.2f}%", f"{cls['Decision Tree']['f1_macro']:.4f}", f"{unseen_cls['Decision Tree']['accuracy']*100:.2f}%", f"{unseen_cls['Decision Tree']['f1_macro']:.4f}"],
                        ["MLP Neural Network ((32,))", f"{cls['MLP Neural Network']['cv_accuracy_mean']*100:.2f}%", f"{cls['MLP Neural Network']['accuracy']*100:.2f}%", f"{cls['MLP Neural Network']['f1_macro']:.4f}", f"{unseen_cls['MLP Neural Network']['accuracy']*100:.2f}%", f"{unseen_cls['MLP Neural Network']['f1_macro']:.4f}"],
                        ["Gradient Boosting (depth=3, leaves=15)", f"{cls['Gradient Boosting']['cv_accuracy_mean']*100:.2f}%", f"{cls['Gradient Boosting']['accuracy']*100:.2f}%", f"{cls['Gradient Boosting']['f1_macro']:.4f}", f"{unseen_cls['Gradient Boosting']['accuracy']*100:.2f}%", f"{unseen_cls['Gradient Boosting']['f1_macro']:.4f}"],
                    ],
                },
            ],
            "figures": [
                {
                    "file": "fig2_karachi_2025_forecast.png",
                    "caption": "Figure 2: Full-year 2025 hold-out tracking for Karachi showing close alignment in clear autumn/winter months and isolated error spikes during rapid monsoon cloud fronts.",
                },
                {
                    "file": "fig3_models_and_confusion.png",
                    "caption": "Figure 3: (A) MAE comparison against persistence and climatology baselines; (B) Calibrated Gradient Boosting confusion matrix on 1,460 test days showing 90.6% recall on Poor days and 92.5% on Good days.",
                },
            ],
            "paragraphs_after": [
                "4.1 Model Trade-Offs and Unseen Geography: Gradient Boosting wrapped inside ClearSkyRatioRegressor wins convincingly across the four cities represented during training (MAE = 0.8385 MJ/m², R² = 0.9341; specific yield MAE = 0.1653 kWh/kWp, R² = 0.9244), with absolute_error loss, 31 leaf nodes, min_samples_leaf=20, and l2=1.0 selected via TimeSeriesSplit CV. On completely unseen Multan, however, regularized linear Ridge(alpha=10.0) achieves slightly lower error (MAE = 1.0337 vs. 1.1548 MJ/m²), and a shallow Decision Tree edges ahead on classification (82.74% vs. 80.27%). This gap illustrates an important practical lesson: boosted trees exploit site-specific patterns present across four climates, whereas linear shrinkage extrapolates smoothly to a fifth hot desert basin.",
                "4.2 Residual Diagnostics and Live Calibration Check: Figure 4 dissects Gradient Boosting errors across seasons, sky conditions, and cities. Clear skies (<25% cloud cover) yield MAE = 0.598 MJ/m² (R² = 0.957), and dry autumn months reach MAE = 0.350 MJ/m² (R² = 0.941). By contrast, Monsoon weather (MAE = 1.347 MJ/m²) and overcast skies >60% cloud (MAE = 1.585 MJ/m²) dominate total residual variance because sudden convective storms remain difficult to resolve from daily averages. Multan shows a negative mean bias of -0.897 MJ/m², meaning the model slightly over-predicts dust-laden desert haze. On live verification for 8 December in Karachi, the calibrated pipeline outputs 14.46 MJ/m², 2.93 kWh/kWp (effective PR = 0.73), a seasonal class of OK (probabilities: Poor 0.6%, OK 66.1%, Good 33.3%), Solar Day Score 76.7, and an estimated 2.28-year payback for a 5 kW installation costing PKR 750,000 at PKR 45/kWh.",
            ],
            "extra_figures": [
                {
                    "file": "fig4_residual_diagnostics.png",
                    "caption": "Figure 4: Residual audit across 2025 test and unseen predictions by season (left), cloud regime (center), and city (right). Annotated values show MAE, R², and mean error bias.",
                },
                {
                    "file": "fig5_score_vision_attention.png",
                    "caption": "Figure 5: (A) Weather-Adjusted Solar Day Score validation (r = 0.9733, MAE = 3.70); (B) OpenCV TURBO heatmap grid feeding the (5, 64, 64, 3) float32 tensor; (C) NumPy self-attention weights for 'Clear sunny sky boosts solar panel yield'.",
                },
            ],
            "residual_table": {
                "caption": "Table 7: Summary of Residual Diagnostics Across All Five Cities in 2025",
                "headers": ["Slice Category", "Group", "Days (n)", "MAE (MJ/m²)", "Mean Bias (MJ/m²)", "R²"],
                "rows": (
                    [["Season", r["group"], str(r["count"]), f"{r['mae']:.3f}", f"{r['bias']:+.3f}", f"{r['r2']:.3f}"] for r in res["by_season"]]
                    + [["Sky Regime", r["group"], str(r["count"]), f"{r['mae']:.3f}", f"{r['bias']:+.3f}", f"{r['r2']:.3f}"] for r in res["by_sky"]]
                    + [["City", f"{r['group']}{' (Unseen)' if r['group']=='Multan' else ''}", str(r["count"]), f"{r['mae']:.3f}", f"{r['bias']:+.3f}", f"{r['r2']:.3f}"] for r in res["by_site"]]
                ),
            },
        },
        {
            "heading": "5. Conclusion and Future Work",
            "paragraphs": [
                "Building Solar Panel Yield Estimator from raw meteorological APIs through feature engineering, calibrated machine learning, physical yield estimation, and browser deployment taught us how much careful framing determines model usefulness. Shifting regression targets to clear-sky ratios and classification boundaries to seasonal tertiles solved both geographic scaling issues and winter label bias, raising test classification accuracy to 86.44% while lowering daily radiation MAE to 0.8385 MJ/m². Pairing regression with NASA wind cooling, dust soiling, and a validated 0-100 Solar Day Score turns raw weather forecasts into actionable household guidance.",
                "At the same time, three honest limitations remain for future work. First, Open-Meteo and NASA POWER lack daily aerosol optical depth (PM2.5/dust load) in our current feature set, which explains the -0.897 MJ/m² over-prediction bias observed in dusty Multan. Adding Copernicus atmospheric aerosol forecasts would narrow that desert gap. Second, financial payback scales linear daily yield across an archive year without accounting for inverter clipping, net-metering export tariffs, or battery storage degradation. Third, switching from daily aggregates to hourly forecasts would let homeowners schedule peak daytime appliances with hour-level precision.",
            ],
        },
        {
            "heading": "6. References",
            "bullets": [
                "Open-Meteo Historical Weather API. https://open-meteo.com/en/docs/historical-weather-api",
                "Open-Meteo Historical Forecast & Geocoding APIs. https://open-meteo.com/en/docs/historical-forecast-api & https://open-meteo.com/en/docs/geocoding-api",
                "NASA Langley Research Center (LaRC) POWER Project: Daily Renewable Energy API. https://power.larc.nasa.gov/docs/services/api/temporal/daily/",
                "Allen, R. G., Walter, I. A., Elliott, R. L., Howell, T. A., Itenfisu, D., Jensen, M. E., & Snyder, R. L. (2005). The ASCE Standardized Reference Evapotranspiration Equation (clear-sky solar radiation R_so formulation).",
                "Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825-2830. https://scikit-learn.org/stable/",
                "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., & Polosukhin, I. (2017). Attention Is All You Need. Advances in Neural Information Processing Systems (NeurIPS 30).",
                "Bradski, G. (2000). The OpenCV Library (v4.10 Python bindings) & Ramirez, S. FastAPI Web Framework.",
            ],
        },
    ]
    return {"sections": sections, "split": split}


def write_html_and_pdf(content: dict) -> Path:
    parts = []
    for sec in content["sections"]:
        parts.append(f"<h2>{escape(sec['heading'])}</h2>")
        for p in sec.get("paragraphs", []):
            parts.append(f"<p>{escape(p)}</p>")
        if sec.get("bullets"):
            parts.append("<ul>" + "".join(f"<li>{escape(b)}</li>" for b in sec["bullets"]) + "</ul>")
        for tbl in sec.get("tables", []):
            parts.append(f"<div class='tbl-wrap'><div class='caption'>{escape(tbl['caption'])}</div><table><thead><tr>")
            parts.append("".join(f"<th>{escape(h)}</th>" for h in tbl["headers"]))
            parts.append("</tr></thead><tbody>")
            for row in tbl["rows"]:
                parts.append("<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in row) + "</tr>")
            parts.append("</tbody></table></div>")
        for fig_key in ("figure",):
            if fig_key in sec:
                fg = sec[fig_key]
                uri = img_data_uri(fg["file"])
                parts.append(f"<figure><img src='{uri}' alt='{escape(fg['caption'])}'/><figcaption>{escape(fg['caption'])}</figcaption></figure>")
        for fig in sec.get("figures", []):
            uri = img_data_uri(fig["file"])
            parts.append(f"<figure><img src='{uri}' alt='{escape(fig['caption'])}'/><figcaption>{escape(fig['caption'])}</figcaption></figure>")
        for p in sec.get("paragraphs_after", []):
            parts.append(f"<p>{escape(p)}</p>")
        if "residual_table" in sec:
            tbl = sec["residual_table"]
            parts.append(f"<div class='tbl-wrap'><div class='caption'>{escape(tbl['caption'])}</div><table><thead><tr>")
            parts.append("".join(f"<th>{escape(h)}</th>" for h in tbl["headers"]))
            parts.append("</tr></thead><tbody>")
            for row in tbl["rows"]:
                parts.append("<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in row) + "</tr>")
            parts.append("</tbody></table></div>")
        for fig in sec.get("extra_figures", []):
            uri = img_data_uri(fig["file"])
            parts.append(f"<figure><img src='{uri}' alt='{escape(fig['caption'])}'/><figcaption>{escape(fig['caption'])}</figcaption></figure>")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Solar Panel Yield Estimator - Final AI Lab Report</title>
<style>
  @page {{
    size: A4;
    margin: 18mm 18mm 18mm 18mm;
  }}
  body {{
    font-family: "Segoe UI", "Calibri", Arial, sans-serif;
    color: #1E293B;
    font-size: 10pt;
    line-height: 1.52;
    margin: 0;
  }}
  .cover {{
    border: 1.5px solid #CBD5E1;
    border-top: 6px solid #D97706;
    border-radius: 6px;
    padding: 28px 30px;
    margin-bottom: 20px;
    background: #F8FAFC;
    page-break-after: always;
  }}
  .uni {{
    font-size: 11pt;
    font-weight: 700;
    color: #0F172A;
    letter-spacing: 0.4px;
    text-transform: uppercase;
  }}
  .course {{
    font-size: 10pt;
    color: #475569;
    margin-top: 4px;
  }}
  h1.title {{
    font-size: 24pt;
    color: #0F172A;
    margin: 34px 0 8px 0;
    line-height: 1.18;
  }}
  .subtitle {{
    font-size: 12pt;
    color: #B45309;
    font-weight: 600;
    margin-bottom: 26px;
  }}
  .meta-box {{
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 5px;
    padding: 14px 18px;
    margin-top: 16px;
  }}
  .meta-box h3 {{
    margin: 0 0 8px 0;
    font-size: 10.5pt;
    color: #0F172A;
  }}
  .meta-grid {{
    width: 100%;
    border-collapse: collapse;
    font-size: 9.5pt;
  }}
  .meta-grid td, .meta-grid th {{
    border: 1px solid #E2E8F0;
    padding: 6px 8px;
    text-align: left;
  }}
  .meta-grid th {{
    background: #F1F5F9;
    font-weight: 600;
  }}
  .repo-note {{
    margin-top: 22px;
    font-size: 9.2pt;
    color: #334155;
  }}
  h2 {{
    font-size: 13pt;
    color: #0F172A;
    border-bottom: 1.5px solid #E2E8F0;
    padding-bottom: 4px;
    margin: 18px 0 8px 0;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 8.5px 0;
    text-align: justify;
  }}
  ul {{
    margin: 4px 0 10px 18px;
    padding: 0;
  }}
  li {{
    margin-bottom: 4px;
  }}
  .tbl-wrap {{
    margin: 10px 0 12px 0;
    page-break-inside: avoid;
  }}
  .caption {{
    font-size: 8.8pt;
    font-weight: 600;
    color: #334155;
    margin-bottom: 4px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.3pt;
  }}
  th, td {{
    border: 1px solid #CBD5E1;
    padding: 4.5px 6px;
    text-align: left;
    vertical-align: top;
  }}
  th {{
    background: #F1F5F9;
    color: #0F172A;
    font-weight: 600;
  }}
  tr:nth-child(even) td {{
    background: #FAFAFA;
  }}
  figure {{
    margin: 12px 0;
    text-align: center;
    page-break-inside: avoid;
  }}
  figure img {{
    width: 100%;
    max-width: 100%;
    height: auto;
    border: 1px solid #E2E8F0;
    border-radius: 4px;
  }}
  figcaption {{
    font-size: 8.5pt;
    color: #475569;
    margin-top: 4px;
    text-align: left;
  }}
</style>
</head>
<body>
  <div class="cover">
    <div class="uni">National University of Computer &amp; Emerging Sciences (FAST-NUCES), Karachi Campus</div>
    <div class="course">Course: Programming For AI &nbsp;|&nbsp; Section: BAI-3C &nbsp;|&nbsp; Final Lab Project Report</div>
    <h1 class="title">Solar Panel Yield Estimator</h1>
    <div class="subtitle">Multi-Source Next-Day Irradiance Forecasting, Calibrated Sky Classification, Solar Day Scoring, and PV Payback Analysis</div>

    <div class="meta-box">
      <h3>Project Team Members &amp; Contributions</h3>
      <table class="meta-grid">
        <thead>
          <tr><th>Roll Number</th><th>Student Name</th><th>Assigned Modules &amp; Responsibilities</th></tr>
        </thead>
        <tbody>
          <tr><td>25k-0101</td><td>Adeel Sabar</td><td>Open-Meteo &amp; NASA POWER data ingestion, multi-site data pipeline, FastAPI server, custom-location web UI</td></tr>
          <tr><td>25K-0019</td><td>Syed Yahya Raza</td><td>59-feature temporal &amp; clear-sky engineering, regression/classification CV tuning, Platt calibration, residual audit</td></tr>
          <tr><td>25k-0033</td><td>Huzaifa Iftikhar</td><td>Seasonal Solar Day Score, PV energy &amp; payback modeling, OpenCV heatmap batching, NumPy self-attention demo</td></tr>
        </tbody>
      </table>
    </div>

    <div class="repo-note">
      <strong>GitHub Repository:</strong> https://github.com/k250101-oss/solar-yeild-predictor<br/>
      <strong>Included Dataset Archive:</strong> <code>data/processed/multisite_weather_clean.csv</code> (9,130 daily rows across 5 cities, 2021-2025) &amp; <code>data/raw/sites/*.json</code><br/>
      <strong>Submission Date:</strong> December 2026
    </div>
  </div>
  {"".join(parts)}
</body>
</html>
"""
    html_path = BUILD_DIR / "report.html"
    html_path.write_text(html, encoding="utf-8")

    pdf_path = DOCS_DIR / "Solar_Panel_Yield_Estimator_Report.pdf"
    edge_exe = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    subprocess.run(
        [
            edge_exe,
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            html_path.resolve().as_uri(),
        ],
        check=True,
    )
    return pdf_path


def write_docx(content: dict) -> Path:
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)

    h_uni = doc.add_paragraph()
    h_uni.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = h_uni.add_run("National University of Computer & Emerging Sciences (FAST-NUCES)\nKarachi Campus — Programming For AI (BAI-3C)")
    r.bold = True
    r.font.size = Pt(12)

    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rt = title_p.add_run("\nSolar Panel Yield Estimator\n")
    rt.bold = True
    rt.font.size = Pt(22)
    rt.font.color.rgb = RGBColor(15, 23, 42)
    rs = title_p.add_run("Final AI Lab Project Report\n\n")
    rs.font.size = Pt(13)
    rs.font.color.rgb = RGBColor(180, 83, 9)

    team_tbl = doc.add_table(rows=4, cols=3)
    team_tbl.style = "Table Grid"
    team_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    team_rows = [
        ("Roll No.", "Student Name", "Responsibilities"),
        ("25k-0101", "Adeel Sabar", "Multi-source ingestion, data pipeline, FastAPI service & web UI"),
        ("25K-0019", "Syed Yahya Raza", "Feature engineering, ClearSkyRatio ML, calibration & residual audit"),
        ("25k-0033", "Huzaifa Iftikhar", "Solar Day Score, PV payback model, OpenCV & NumPy attention"),
    ]
    for idx, row_vals in enumerate(team_rows):
        for j, val in enumerate(row_vals):
            cell = team_tbl.rows[idx].cells[j]
            cell.text = val
            if idx == 0 and cell.paragraphs[0].runs:
                cell.paragraphs[0].runs[0].bold = True

    repo_p = doc.add_paragraph("\nGitHub Repository: https://github.com/k250101-oss/solar-yeild-predictor")
    repo_p.add_run("\nDataset Path: data/processed/multisite_weather_clean.csv (9,130 rows x 31 cols, 2021-2025)")
    doc.add_page_break()

    def add_table(tbl: dict) -> None:
        cp = doc.add_paragraph(tbl["caption"])
        if cp.runs:
            cp.runs[0].bold = True
            cp.runs[0].font.size = Pt(9.5)
        t = doc.add_table(rows=len(tbl["rows"]) + 1, cols=len(tbl["headers"]))
        t.style = "Table Grid"
        for j, h in enumerate(tbl["headers"]):
            t.rows[0].cells[j].text = h
            if t.rows[0].cells[j].paragraphs[0].runs:
                t.rows[0].cells[j].paragraphs[0].runs[0].bold = True
                t.rows[0].cells[j].paragraphs[0].runs[0].font.size = Pt(8.5)
        for i, row in enumerate(tbl["rows"], start=1):
            for j, val in enumerate(row):
                t.rows[i].cells[j].text = str(val)
                if t.rows[i].cells[j].paragraphs[0].runs:
                    t.rows[i].cells[j].paragraphs[0].runs[0].font.size = Pt(8.3)

    def add_fig(fig: dict) -> None:
        fp = FIG_DIR / fig["file"]
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.add_run().add_picture(str(fp), width=Inches(6.3))
        cap = doc.add_paragraph(fig["caption"])
        if cap.runs:
            cap.runs[0].italic = True
            cap.runs[0].font.size = Pt(8.8)

    for sec in content["sections"]:
        doc.add_heading(sec["heading"], level=1 if sec["heading"][0].isdigit() or sec["heading"] == "Abstract" else 2)
        for p in sec.get("paragraphs", []):
            doc.add_paragraph(p)
        for b in sec.get("bullets", []):
            doc.add_paragraph(b, style="List Bullet")
        for tbl in sec.get("tables", []):
            add_table(tbl)
        if "figure" in sec:
            add_fig(sec["figure"])
        for fig in sec.get("figures", []):
            add_fig(fig)
        for p in sec.get("paragraphs_after", []):
            doc.add_paragraph(p)
        if "residual_table" in sec:
            add_table(sec["residual_table"])
        for fig in sec.get("extra_figures", []):
            add_fig(fig)

    docx_path = DOCS_DIR / "Solar_Panel_Yield_Estimator_Report.docx"
    doc.save(str(docx_path))
    return docx_path


def main() -> None:
    with (ROOT / "models" / "metrics.json").open("r", encoding="utf-8") as handle:
        metrics = json.load(handle)
    df = pd.read_csv(ROOT / "data" / "processed" / "multisite_weather_clean.csv")
    content = build_report_content(metrics, df)
    pdf_path = write_html_and_pdf(content)
    docx_path = write_docx(content)
    print("PDF:", pdf_path, pdf_path.stat().st_size)
    print("DOCX:", docx_path, docx_path.stat().st_size)


if __name__ == "__main__":
    main()
