# Solar Panel Yield Estimator — 3-Member Division & Presentation Guide

> [!NOTE]
> **Course:** Programming For AI (BAI – 3C) · FAST NUCES Karachi Campus  
> **Team:** 25k-0101 Adeel Sabar · 25K-0019 Syed Yahya Raza · 25k-0033 Huzaifa Iftikhar

---

## Team Division Overview

| Member | Role | Pipeline Scope | Owned Files | Course Topics Demonstrated |
| :--- | :--- | :--- | :--- | :--- |
| **25k-0101 Adeel Sabar** | Lead Data & Feature Engineer | Steps 1–3 (APIs, Multi-Source Fusion, Physics Features, Anti-Leakage Splits) | [config.json](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/config.json), [config.py](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/src/config.py), [weather_client.py](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/src/weather_client.py), [data_pipeline.py](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/src/data_pipeline.py), [features.py](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/src/features.py) | OOP, Dataclasses, File/JSON I/O, REST APIs, Error Handling, Pandas, NumPy, Feature Engineering |
| **25K-0019 Syed Yahya Raza** | Lead ML & Decision-Model Engineer | Steps 4–5 (ML Training, Calibration, Baselines, Residual Audit, Solar Score & ROI) | [models.py](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/src/models.py), [solar_score.py](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/src/solar_score.py), [metrics.json](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/models/metrics.json) | Linear/Ridge Regression, HistGradientBoosting, KNN, Decision Tree, Logistic Regression, MLP, TimeSeriesSplit CV, Calibration |
| **25k-0033 Huzaifa Iftikhar** | Vision, Attention & Full-Stack UI Engineer | Steps 6–8 (OpenCV Heatmaps, NumPy Attention, FastAPI Service, Sky Web Interface) | [vision_attention.py](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/src/vision_attention.py), [pipeline.py](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/src/pipeline.py), [api.py](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/src/api.py), [index.html](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/web/index.html), [run.py](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/run.py) | OpenCV Image Batching, Pure NumPy Self-Attention, Transformer Architecture, FastAPI, Interactive UI/UX |

---

## Member 1 — 25k-0101 Adeel Sabar
**Role:** Lead Data & Feature Engineer (Data Acquisition, Multi-Source Fusion, Physics Features & Leakage-Free Splits)

### 1. Configuration & Object-Oriented Design ([config.py](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/src/config.py), [config.json](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/config.json))
- Designed immutable `@dataclass(frozen=True)` schemas (`LocationConfig`, `SiteConfig`, `DataConfig`, `SolarSystemConfig`, `ModelConfig`, `AppConfig`) managed by `ConfigManager`.
- Configured **5 Pakistani sites** spanning diverse climate zones, each with coordinates, elevation, optimal tilt angle, and a `held_out` flag:
  - Training/temporal-test sites (`held_out: false`): **Karachi** (Coastal Arid, 8 m), **Lahore** (Semi-Arid Plains, 217 m), **Islamabad** (Subtropical Foothills, 507 m), **Quetta** (Highland Arid, 1,680 m).
  - Unseen generalization site (`held_out: true`): **Multan** (Hot Desert Plains, 122 m).

### 2. Multi-Source API Clients & Offline Resilience ([weather_client.py](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/src/weather_client.py))
- **`WeatherClient` (Open-Meteo)**:
  - `fetch_site_historical` downloads 5 years (`2021-01-01` to `2025-12-31`, 1,826 days per site) of `shortwave_radiation_sum`, `cloud_cover_mean`, `temperature_2m_mean`, `temperature_2m_max`, `relative_humidity_2m_mean`, and `precipitation_sum`.
  - `fetch_site_nwp_forecast` fetches archived Numerical Weather Prediction (NWP) daily forecasts (`cloud_cover_mean`, `temperature_2m_mean`, `precipitation_sum`, `wind_speed_10m_max`) from `historical-forecast-api.open-meteo.com` so the model learns from real weather forecasts rather than leaking ground-truth next-day measurements.
  - `fetch_recent_with_nwp` pulls the live 8-day recent window + 2-day NWP forecast for real-time predictions.
  - `geocode_locations` resolves any worldwide city query via Open-Meteo's Geocoding API for custom locations.
- **`NasaPowerClient` (NASA POWER Satellite API)**:
  - `fetch_site_daily` downloads satellite irradiance and meteorology (`ALLSKY_SFC_SW_DWN`, `CLRSKY_SFC_SW_DWN`, `ALLSKY_KT` clearness index, `T2M`, `WS2M` 2m wind speed, `RH2M`) with zero API keys.
- **Fault Tolerance**: Every API response passes structural validation (`_validate_payload`) and caches raw JSON locally (`data/raw/sites/`). If the internet disconnects or an API fails, `_fetch_with_fallback` loads the valid local cache automatically, or raises a descriptive `WeatherDataError` if no valid cache exists.

### 3. Data Cleaning, Two-Source Fusion & PV Physics ([data_pipeline.py](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/src/data_pipeline.py))
- **`WeatherDataPipeline`**:
  - Converts NASA's `-999.0` fill sentinels to `NaN`, reindexes to a continuous daily `DatetimeIndex`, applies time-linear interpolation with boundary fills, and enforces physical bounds (`radiation >= 0`, `cloud_cover` & `humidity` in `[0, 100]`, `temperature_2m_max >= temperature_2m_mean`).
  - Produces `9,130` clean fused rows (`5 sites × 1,826 days`) in [multisite_weather_clean.csv](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/data/processed/multisite_weather_clean.csv) with `0` missing values.
- **Astronomical & PV Physics Functions**:
  - `compute_solar_geometry`: calculates noon solar elevation angle and daylight hours from date and latitude.
  - `compute_clear_sky_radiation_mj`: computes deterministic ASCE clear-sky radiation $H_{\text{clear}} = (0.75 + 2 \times 10^{-5} z) \cdot H_0$ from day-of-year, latitude, and elevation $z$.
  - `compute_normalized_specific_yield`: converts Peak Sun Hours ($\text{MJ/m}^2 / 3.6$) into capacity-normalized yield ($\text{kWh/kWp/day}$) using wind-cooled PV cell temperature (`cell_temp = temp + 22 * (psh / 6) / (1 + 0.25 * wind)`), thermal derating ($\gamma = -0.004\,/\,^\circ\text{C}$), `base_pr = 0.78`, and `soiling_factor = 0.96` for dust losses—keeping effective PR realistic (`0.72–0.79`).

### 4. Feature Engineering & Anti-Leakage Splits ([features.py](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/src/features.py))
- **`FeatureEngineer.build_site_feature_matrix`** runs **independently per city** so lag windows never cross between cities:
  - 3-day lags (`lag_0`, `lag_1`, `lag_2`) for weather, clearness index, wind speed, normalized yield, and clear-sky ratios (`clr_ratio`, `yield_clr_ratio`).
  - 1-day regime deltas (`cloud_delta_1`, `kt_delta_1`, `hum_delta_1`, `temp_delta_1`) and 7-day rolling averages (`rad_roll7`, `cloud_roll7`, `kt_roll7`, `yield_roll7`).
  - Cyclical day-of-year (`target_sin_doy`, `target_cos_doy`), tomorrow's solar geometry, deterministic clear-sky anchors (`target_clear_sky_mj`, `target_clear_sky_yield`), tomorrow's NWP forecast (`nwp_cloud_t1`, `nwp_temp_t1`, `nwp_precip_t1`, `nwp_wind_t1`), and site metadata (`latitude`, `longitude`, `elevation_m`, `optimal_tilt_deg`).
- **Seasonal Clear-Sky Class Labels**: Instead of comparing December to May, `prepare_multisite_train_test` computes tertiles of `target_radiation / target_clear_sky_mj` **strictly on the training split** (`Poor <= 0.7488`, `OK <= 0.8607`, `Good > 0.8607`).
- **Dual Holdouts**:
  - Training: `5,816` rows (`2021–2024` across 4 training sites).
  - Temporal Test: `1,460` rows (`2025` across 4 training sites).
  - Unseen-Site Holdout: `365` rows (`Multan 2025`—never seen during training, scaling, or threshold fitting).
- **Verified by:** [test_step1_weather_client.py](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/tests/test_step1_weather_client.py), [test_step2_data_pipeline.py](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/tests/test_step2_data_pipeline.py), [test_step3_features.py](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/tests/test_step3_features.py).

---

## Member 2 — 25K-0019 Syed Yahya Raza
**Role:** Lead ML & Decision-Model Engineer (Regression, Classification, Calibration, Residual Diagnostics & Solar Score/ROI)

### 1. Physics-Guided Clear-Sky Residual Learning ([models.py](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/src/models.py))
- Built **`ClearSkyRatioRegressor`** (a scikit-learn `BaseEstimator` / `RegressorMixin` wrapper):
  - During `fit(X, y)`, divides the target by `X[anchor_col]` (`target_clear_sky_mj` or `target_clear_sky_yield`) so `HistGradientBoostingRegressor` learns only atmospheric cloud/aerosol attenuation (`ratio` in `[0, 1.25]`) rather than re-learning seasonal sun-angle curves.
  - During `predict(X)`, multiplies the predicted attenuation ratio back by tomorrow's deterministic clear-sky anchor.
- Implemented `SolarModelTrainer._tune_hgb_clear_sky` with 5-fold `TimeSeriesSplit` CV over 16 hyperparameter combinations (`loss` in `absolute_error` / `squared_error`, `max_leaf_nodes` in `15` / `31`, `min_samples_leaf` in `20` / `50`, `l2_regularization` in `1.0` / `5.0`, `learning_rate=0.04`, `max_iter=500`, `early_stopping=True`).

### 2. Multi-Model Benchmarks (vs Baselines & Unseen `Multan`)
- **Radiation Regression ($\text{MJ/m}^2$):**
  - `Gradient Boosting` achieves **MAE `0.8385 MJ/m²`, $R^2 = 0.9341$** on the 2025 4-City Holdout, beating `Ridge (alpha=10.0)` (`1.1000`, `0.9147`), `Linear Regression` (`1.1081`, `0.9146`), and `Persistence` (`1.6416`, `0.7352`).
  - On unseen `Multan 2025`: `Ridge` gets `MAE 1.0337` ($R^2 = 0.8965$) and `Gradient Boosting` gets `MAE 1.1548` ($R^2 = 0.8486$), both beating `Persistence` (`1.2097`).
- **Capacity-Normalized Specific Yield ($\text{kWh/kWp/day}$):**
  - `Gradient Boosting (Yield)` achieves **MAE `0.1653 kWh/kWp`, $R^2 = 0.9244$** on 2025 Holdout and **MAE `0.1954 kWh/kWp`, $R^2 = 0.8300$** on unseen `Multan 2025` (vs `Linear Regression (Yield)` `0.2124` / `0.2031`).

### 3. Calibrated Classification & Confusion Matrices
- Trained and tuned 5 classifier families with `TimeSeriesSplit` CV (`KNN`, `Decision Tree`, `Logistic Regression`, `MLP Neural Network`, `HistGradientBoostingClassifier`).
- Wrapped every selected classifier in `CalibratedClassifierCV(..., method="sigmoid", cv=KFold(n_splits=5, shuffle=False))` using non-shuffled chronological folds so output probabilities reflect true empirical uncertainty rather than overconfident `98%+` spikes.
- **2025 4-City Holdout Accuracy:** `Gradient Boosting` **86.44%** (`0.8630` Macro F1), `MLP` **84.86%**, `Decision Tree` **84.79%**, `Logistic Regression` **83.29%**, `KNN` **80.55%**.
- **Unseen `Multan 2025` Accuracy:** `Decision Tree` **82.74%**, `MLP` **81.64%**, `Gradient Boosting` **80.27%**, `Logistic Regression` **78.08%**, `KNN` **73.42%**.

### 4. Residual Error Diagnostics ([models.py](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/src/models.py))
- Built `_compute_residual_diagnostics` to inspect `MAE`, `bias`, and $R^2$ across all 1,825 out-of-sample test predictions:
  - **By Sky:** Clear `<25%` (`MAE 0.598`, $R^2 = 0.957$) vs Partly Cloudy (`MAE 1.115`) vs Cloudy `>60%` (`MAE 1.585`, $R^2 = 0.806$).
  - **By Season:** Autumn (`MAE 0.350`, $R^2 = 0.941$), Winter (`MAE 0.733`, $R^2 = 0.839$), Spring (`MAE 0.842`, $R^2 = 0.880$), Monsoon (`MAE 1.347`, $R^2 = 0.808$).
  - **By Site:** Quetta (`0.662`, $R^2 = 0.966$), Lahore (`0.881`, $R^2 = 0.908$), Islamabad (`0.897`, $R^2 = 0.922$), Karachi (`0.914`, $R^2 = 0.853$), unseen Multan (`1.155`, $R^2 = 0.849$).

### 5. Solar Day Score (0–100) & Payback Calculator ([solar_score.py](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/src/solar_score.py))
- **`SolarScoreCalculator`**:
  - Combines **Seasonal Radiation Percentile** (computed within a `±15` day-of-year circular window on training data), **Cloud Clarity** ($100 - \text{cloud\_cover}$), and **Thermal Comfort** (penalizing ambient heat above `25 °C` at `3.5 pts/°C`).
  - Evaluates 3 candidate weight presets (`Radiation-Focused 0.70/0.20/0.10`, `Balanced 0.60/0.25/0.15`, `Weather-Adjusted 0.50/0.35/0.15`), confirming `Weather-Adjusted` achieves `0.9733` predicted-vs-actual score correlation (`MAE 3.7` points).
- **`calculate_energy_and_payback` & `_build_recommendation`**:
  - Validates positive inputs (`panel_kw`, `system_cost`, `electricity_price`, `performance_ratio`), computes tomorrow's `kWh` and bill savings, projects annual output from the site's 5-year historical mean, computes `payback_years` and `annual_roi_percent`, and generates reason-aware operational guidance (distinguishing heavy cloud cover vs atmospheric haze/winter sun angle vs heat).
- **Verified by:** [test_step4_models.py](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/tests/test_step4_models.py), [test_step5_score_payback.py](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/tests/test_step5_score_payback.py).

---

## Member 3 — 25k-0033 Huzaifa Iftikhar
**Role:** Vision, Attention & Full-Stack UI/UX Engineer (OpenCV Batching, NumPy Self-Attention, FastAPI & Sky Interface)

### 1. OpenCV Data-as-Image Module ([vision_attention.py](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/src/vision_attention.py))
- **`SolarHeatmapProcessor`**:
  - Takes the `5 × 12` (Year × Month) radiation matrix (`13.84–25.57 MJ/m²`), normalizes to `uint8 [0, 255]`, and applies `cv2.COLORMAP_TURBO` (`cv2.applyColorMap`).
  - Processes each year's monthly strip via OpenCV cropping, resizing (`cv2.resize` to `64 × 64`), BGR-to-RGB conversion (`cv2.cvtColor`), and float normalization (`[0.0, 1.0]`), stacking them with `np.stack` into a CNN-ready **`(5, 64, 64, 3)` `float32` NumPy batch tensor**.
  - Encodes the full heatmap, cropped region, and 5 annual tiles to base64 PNGs for live inspection.

### 2. Pure NumPy Self-Attention & Transformer Demo ([vision_attention.py](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/src/vision_attention.py))
- **`SelfAttentionDemo`**:
  - Tokenizes any input sentence, maps tokens to deterministic embeddings combined with sinusoidal positional encodings ($d_{\text{model}} = 16$), projects onto `Q`, `K`, and `V` ($d_k = 8$), and computes scaled dot-product attention $\text{Softmax}(Q K^T / \sqrt{d_k}) V$ using numerically stable shifted softmax in pure NumPy (verifying every attention row sums to `1.0`).
  - Exposes interactive attention matrices alongside Transformer Encoder (bidirectional self-attention) vs Decoder (masked self-attention + cross-attention) architecture explanations.

### 3. Backend Orchestration & FastAPI Service ([pipeline.py](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/src/pipeline.py), [api.py](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/src/api.py), [run.py](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/run.py))
- Built **`SolarProjectService`** to manage end-to-end startup, artifact caching, site switching, custom worldwide coordinate fetching/caching (`data/raw/sites/custom/`), and live 7-day + NWP forecast inference.
- Built FastAPI routes (`GET /`, `/api/health`, `/api/bootstrap`, `/api/geocode`, `/api/explore`, `POST /api/predict`, `/api/attention`, `/api/retrain`) with Pydantic validation (`422` on invalid parameters) and `Cache-Control: no-store` middleware.

### 4. "The Sky Is the Interface" Web UI ([index.html](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/web/index.html))
- Engineered a single self-contained HTML/CSS/JS application using **Bricolage Grotesque** typography:
  - **Dynamic Atmospheric Sky:** Smoothly interpolates sky colors from hazy dusk (`#2c2752 → #a2527a → #f0a05a`) to clear day (`#2a6fcf → #7cc0ff → #f6cd78`) from the Solar Day Score, adjusts sun orb blur/opacity, drives three drifting haze layers (`0.85 × (1 - score/100)`), animates 70 wind-reactive `<canvas>` dust motes, layers SVG film grain, protects readability with a dark contrast scrim, and darkens toward dusk as the user scrolls.
  - **Three `100svh` Forecast Sections:** (1) Hero verdict, bold `MJ/m²`, seasonal percentile comparison, plain advice sentence, and unboxed facts; (2) Payback headline + self-drawing 10-year SVG cumulative savings chart; (3) Score headline + stacked `Poor/OK/Good` bar + self-drawing score ring + three thin component bars.
  - **Slide-In `Adjust` Dialog:** Accessible (`role="dialog"`, focus restore, `Esc` to close) drawer holding Live/Simulate mode toggle, Site & Custom Location geocoding, Classifier selection, System sliders, and live/simulated weather controls.
  - **Secondary Views & Accessibility:** `Models`, `Explorer`, and `Vision and attention` tabs styled seamlessly over the sky backdrop, plus `prefers-reduced-motion` support and standalone formula fallback.
- **Verified by:** [test_step6_vision_attention.py](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/tests/test_step6_vision_attention.py), [test_step7_api.py](file:///c:/Users/ADEEL/Desktop/University%20Study%20-%20Sem%2003/AI%20-%20Lab/Solar%20Power%20Yield/tests/test_step7_api.py).

---

## Live Presentation Script (~7 Minutes)

1. **Introduction (30s — Adeel):** State the problem (households want to know tomorrow's solar yield and financial payback before installing panels) and launch `python run.py` showing `http://127.0.0.1:8000`.
2. **Data & Physics Walkthrough (2 min — Adeel):** Explain why you fused **Open-Meteo** (meteorology + archived NWP forecasts) with **NASA POWER** (satellite irradiance, clearness index, wind speed) across 5 Pakistani cities (`9,130` rows), how wind-cooled cell temperature + 4% soiling produce realistic specific yield (`kWh/kWp`), and why holding out `2025` plus an unseen city (`Multan`) prevents overfitting.
3. **ML Models, Calibration & Score (2.5 min — Yahya):** Switch to the **Models** tab. Show how `ClearSkyRatioRegressor` + tuned `HistGradientBoostingRegressor` cuts yield MAE to `0.1653 kWh/kWp` ($R^2 = 0.9244$) and beats baselines on unseen `Multan` (`0.1954`). Show calibrated classification (`86.44%`), the 3×3 confusion matrix, and the **Residual Diagnostics** proving cloudy/monsoon days drive error while clear days achieve $R^2 = 0.957$. Explain the seasonal Solar Day Score (`0–100`) and payback curve.
4. **Vision, Attention & Live Sky Demo (2 min — Huzaifa):** Open **Vision and attention** to show the `(5, 64, 64, 3)` OpenCV batch tensor and run a live sentence through the NumPy self-attention matrix. Return to **Forecast**, scroll through the Hero → Payback → Score sections, open **Adjust**, toggle **Simulate sky** to show the sky, sun, haze, probabilities, and payback curve react live, and test **Custom location** (e.g. searching `"Dubai"`).

---

## Anticipated Teacher Viva Questions & Answers

> [!TIP]
> **Q1: Why did you hold out an entire city (`Multan`) instead of just splitting random rows?**  
> Shuffling time-series rows leaks tomorrow's weather patterns into training. Splitting chronologically (`2021–2024` train, `2025` test) tests future generalization, and holding out `Multan` proves the models generalize to a climate zone they never trained on (`MAE 0.1954 kWh/kWp` for yield, `82.74%` classification with Decision Tree).

> [!TIP]
> **Q2: Why do you predict clear-sky attenuation ratio instead of raw kilowatts?**  
> Predicting normalized yield (`kWh/kWp`) makes the model independent of panel size, and predicting the ratio to deterministic clear-sky irradiance (`ClearSkyRatioRegressor`) removes seasonal sun-angle geometry so Gradient Boosting focuses purely on cloud, haze, and weather attenuation.

> [!TIP]
> **Q3: Why did you switch from annual $\text{MJ/m}^2$ thresholds to clear-sky ratio thresholds?**  
> Annual thresholds labeled normal clear winter days (`~13.7 MJ/m²` in December) as `"Poor"` simply because December has shorter days than May (`~27 MJ/m²`). Clear-sky ratio thresholds (`<= 0.7488`, `<= 0.8607`) judge each day fairly relative to that season's maximum solar potential.

> [!TIP]
> **Q4: Why did you calibrate your classifiers with `CalibratedClassifierCV`?**  
> Tree ensembles and MLPs can produce overconfident `98%+` probabilities near class boundaries. Fitting Platt sigmoid calibration on 5 contiguous chronological folds aligns predicted probabilities with true empirical accuracy.

> [!TIP]
> **Q5: Does the OpenCV or Self-Attention module feed into the solar predictor?**  
> No—as designed in the proposal, the tabular predictor uses lag, NWP, and physics features, while the OpenCV `(5, 64, 64, 3)` monthly-heatmap batcher and pure NumPy scaled dot-product attention module demonstrate Computer Vision and Transformer concepts interactively in the same application.
