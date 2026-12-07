const state = {
  bootstrap: null,
  city: "Karachi",
  customSite: null,
  mode: "live",
  selectedClassifier: "Gradient Boosting",
  activeModelTab: null,
  regSplit: "test",
  regTarget: "radiation",
  predictTimer: null,
};

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

function el(id) {
  return document.getElementById(id);
}

function formatNumber(val, decimals = 0) {
  return Number(val).toLocaleString("en-US", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function init() {
  try {
    bindNavigation();
    bindForecastControls();
    bindModelControls();
    bindAttentionControls();

    const res = await fetch("/api/bootstrap");
    if (!res.ok) {
      throw new Error(`Bootstrap failed (${res.status})`);
    }
    const data = await res.json();
    state.bootstrap = data;

    applyDefaults(data.defaults, data.location);
    state.city = data.location.city;
    state.selectedClassifier = data.models.best_classifier;
    el("citySelect").value = state.city;
    el("classifierSelect").value = state.selectedClassifier;
    state.activeModelTab = data.models.best_classifier;

    renderPrediction(data.prediction);
    renderModelsSection(data.models, data.score_validation);
    renderExplorerSection(data.exploration, state.city);
    renderVisionSection(data.vision);
    renderAttentionMatrix(data.attention);
  } catch (err) {
    el("sourceBadge").textContent = "Server Error";
    el("recommendationBox").textContent = `Failed to load dashboard data: ${err.message}`;
  }
}

function applyDefaults(defaults, location) {
  el("locationBadge").textContent = `${location.city} · ${location.latitude.toFixed(2)}°N, ${location.longitude.toFixed(2)}°E`;
  el("panelKwInput").value = defaults.panel_kw;
  el("systemCostInput").value = defaults.system_cost;
  el("elecPriceInput").value = defaults.electricity_price;
  el("perfRatioInput").value = defaults.performance_ratio;
  syncSliderLabels();
}

function bindNavigation() {
  document.querySelectorAll(".nav-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".nav-pill").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      el(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });
}

function bindForecastControls() {
  document.querySelectorAll("#modeControl .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#modeControl .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.mode = btn.dataset.mode;
      const isCustom = state.mode === "custom";
      el("customWeatherPanel").classList.toggle("hidden", !isCustom);
      el("liveInputsPanel").classList.toggle("hidden", isCustom);
      schedulePrediction();
    });
  });

  el("citySelect").addEventListener("change", async (e) => {
    const selected = e.target.value;
    const isCustomLoc = selected === "__custom__";
    el("customLocationPanel").classList.toggle("hidden", !isCustomLoc);
    if (isCustomLoc) {
      if (!state.customSite) {
        state.customSite = readCustomSiteInputs();
      }
      await applySelectedLocation();
      return;
    }
    state.city = selected;
    state.customSite = null;
    await applySelectedLocation();
  });

  el("geocodeForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const query = el("geocodeInput").value.trim();
    if (query.length < 2) {
      el("customLocStatus").textContent = "Enter at least 2 characters.";
      return;
    }
    el("customLocStatus").textContent = "Searching...";
    const res = await fetch(`/api/geocode?q=${encodeURIComponent(query)}`);
    if (!res.ok) {
      el("customLocStatus").textContent = "Location search failed.";
      return;
    }
    const data = await res.json();
    const results = data.results || [];
    if (results.length === 0) {
      el("customLocStatus").textContent = "No matching places found.";
      el("geocodeResults").innerHTML = "";
      return;
    }
    el("customLocStatus").textContent = `Found ${results.length} match(es) — click one to apply`;
    el("geocodeResults").innerHTML = results
      .map(
        (r, idx) =>
          `<button type="button" class="chip" data-idx="${idx}">${escapeHtml(r.name)}${r.country ? `, ${escapeHtml(r.country)}` : ""} (${r.latitude.toFixed(2)}, ${r.longitude.toFixed(2)})</button>`
      )
      .join("");
    el("geocodeResults").querySelectorAll(".chip").forEach((chip) => {
      chip.addEventListener("click", async () => {
        const picked = results[Number(chip.dataset.idx)];
        el("customCityInput").value = picked.country ? `${picked.name}, ${picked.country}` : picked.name;
        el("customLatInput").value = picked.latitude;
        el("customLonInput").value = picked.longitude;
        el("customElevInput").value = picked.elevation_m;
        state.customSite = {
          city: el("customCityInput").value.trim(),
          latitude: picked.latitude,
          longitude: picked.longitude,
          elevation_m: picked.elevation_m,
          timezone: picked.timezone || "auto",
        };
        await applySelectedLocation();
      });
    });
  });

  el("applyCustomLocBtn").addEventListener("click", async () => {
    const candidate = readCustomSiteInputs();
    if (
      Number.isNaN(candidate.latitude) ||
      Number.isNaN(candidate.longitude) ||
      candidate.latitude < -90 ||
      candidate.latitude > 90 ||
      candidate.longitude < -180 ||
      candidate.longitude > 180
    ) {
      el("customLocStatus").textContent = "Latitude must be -90..90 and Longitude -180..180.";
      return;
    }
    state.customSite = candidate;
    await applySelectedLocation();
  });

  el("classifierSelect").addEventListener("change", (e) => {
    state.selectedClassifier = e.target.value;
    schedulePrediction();
  });

  const sliderIds = [
    "panelKwInput",
    "systemCostInput",
    "elecPriceInput",
    "perfRatioInput",
    "simRadInput",
    "simCloudInput",
    "simTempInput",
    "simWindInput",
  ];
  sliderIds.forEach((id) => {
    const node = el(id);
    if (node) {
      node.addEventListener("input", () => {
        syncSliderLabels();
        schedulePrediction();
      });
    }
  });
}

function bindModelControls() {
  document.querySelectorAll("#regSplitToggle .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#regSplitToggle .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.regSplit = btn.dataset.split;
      if (state.bootstrap) {
        renderRegressionTable(state.bootstrap.models);
      }
    });
  });

  document.querySelectorAll("#regTargetToggle .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#regTargetToggle .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.regTarget = btn.dataset.target;
      if (state.bootstrap) {
        renderRegressionTable(state.bootstrap.models);
      }
    });
  });
}

function syncSliderLabels() {
  el("panelKwVal").textContent = `${Number(el("panelKwInput").value).toFixed(1)} kW`;
  el("systemCostVal").textContent = `PKR ${formatNumber(el("systemCostInput").value)}`;
  el("elecPriceVal").textContent = `PKR ${formatNumber(el("elecPriceInput").value)} / kWh`;
  el("perfRatioVal").textContent = Number(el("perfRatioInput").value).toFixed(2);
  el("simRadVal").textContent = `${Number(el("simRadInput").value).toFixed(1)} MJ/m²`;
  el("simCloudVal").textContent = `${el("simCloudInput").value}%`;
  el("simTempVal").textContent = `${Number(el("simTempInput").value).toFixed(1)} °C`;
  el("simWindVal").textContent = `${Number(el("simWindInput").value).toFixed(1)} m/s`;
}

function schedulePrediction() {
  clearTimeout(state.predictTimer);
  state.predictTimer = setTimeout(runPrediction, 110);
}

function readCustomSiteInputs() {
  return {
    city: el("customCityInput").value.trim() || "Custom Location",
    latitude: Number(el("customLatInput").value),
    longitude: Number(el("customLonInput").value),
    elevation_m: Number(el("customElevInput").value) || 0,
    timezone: "auto",
  };
}

async function applySelectedLocation() {
  if (state.customSite) {
    el("customLocStatus").textContent = `Loading Open-Meteo & NASA POWER data for ${state.customSite.city}...`;
  }
  await runPrediction();
  const params = new URLSearchParams();
  if (state.customSite) {
    params.set("city", state.customSite.city);
    params.set("latitude", String(state.customSite.latitude));
    params.set("longitude", String(state.customSite.longitude));
    params.set("elevation_m", String(state.customSite.elevation_m));
    params.set("timezone", state.customSite.timezone || "auto");
  } else {
    params.set("city", state.city);
  }
  const res = await fetch(`/api/explore?${params.toString()}`);
  if (res.ok) {
    const payload = await res.json();
    renderExplorerSection(payload.exploration, payload.site.city);
    if (state.customSite) {
      el("customLocStatus").textContent = `Active: ${payload.site.city} (${payload.site.latitude.toFixed(2)}°, ${payload.site.longitude.toFixed(2)}°)`;
    }
  } else if (state.customSite) {
    el("customLocStatus").textContent = "Could not load weather archive for these coordinates.";
  }
}

async function runPrediction() {
  const payload = {
    city: state.customSite ? state.customSite.city : state.city,
    mode: state.mode,
    classifier: state.selectedClassifier,
    panel_kw: Number(el("panelKwInput").value),
    system_cost: Number(el("systemCostInput").value),
    electricity_price: Number(el("elecPriceInput").value),
    performance_ratio: Number(el("perfRatioInput").value),
    radiation_mj: Number(el("simRadInput").value),
    cloud_cover: Number(el("simCloudInput").value),
    temperature_mean: Number(el("simTempInput").value),
    wind_speed_ms: Number(el("simWindInput").value),
  };
  if (state.customSite) {
    payload.latitude = state.customSite.latitude;
    payload.longitude = state.customSite.longitude;
    payload.elevation_m = state.customSite.elevation_m;
    payload.timezone = state.customSite.timezone || "auto";
  }

  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) return;
  const pred = await res.json();
  renderPrediction(pred);
}

function renderPrediction(pred) {
  const sm = pred.site_meta;
  const unseenTag = sm.held_out ? " · Unseen Test Site" : "";
  el("locationBadge").textContent = `${sm.city}${unseenTag} · ${sm.latitude.toFixed(2)}°N, ${sm.longitude.toFixed(2)}°E`;
  el("siteMetaTag").textContent = `${sm.climate_zone} · Tilt ${sm.optimal_tilt_deg}°`;
  el("sourceBadge").textContent = pred.source;
  const modelLabel =
    pred.regressor_used === pred.classifier_used
      ? pred.regressor_used
      : `${pred.regressor_used} & ${pred.classifier_used}`;
  el("forecastMeta").textContent = `Tomorrow (${sm.city}) · ${pred.target_date} · ${modelLabel}`;
  el("predRadiation").textContent = pred.predicted_radiation_mj.toFixed(1);
  el("peakSunHours").textContent = pred.energy_and_payback.peak_sun_hours.toFixed(2);
  el("specificYieldInline").textContent = pred.predicted_normalized_yield.toFixed(2);

  const badge = el("predClassBadge");
  badge.textContent = `${pred.predicted_class} Solar Day`;
  badge.className = `class-badge ${pred.predicted_class.toLowerCase()}`;

  const colors = { Poor: "#ff3b30", OK: "#ff9f0a", Good: "#34c759" };
  el("probStrip").innerHTML = Object.entries(pred.class_probabilities)
    .map(
      ([label, pct]) => `
      <div class="prob-pill">
        <div class="prob-pill-top">
          <span>${label}</span>
          <strong>${pct.toFixed(1)}%</strong>
        </div>
        <div class="prob-track">
          <div class="prob-fill" style="width:${pct}%; background:${colors[label] || "#0071e3"}"></div>
        </div>
      </div>`
    )
    .join("");

  el("recommendationBox").textContent = pred.energy_and_payback.recommendation;

  const score = pred.solar_day_score.score;
  const circumference = 2 * Math.PI * 74;
  const ring = el("scoreRingProgress");
  ring.style.strokeDasharray = circumference.toFixed(1);
  ring.style.strokeDashoffset = (circumference * (1 - score / 100)).toFixed(1);
  ring.style.stroke = score >= 70 ? "#34c759" : score >= 45 ? "#ff9f0a" : "#ff3b30";

  el("solarScoreValue").textContent = Math.round(score);
  el("solarScoreGrade").textContent = `${pred.solar_day_score.grade} · of 100`;
  el("scoreWeightTag").textContent = pred.solar_day_score.weights.name;

  const comp = pred.solar_day_score.components;
  const w = pred.solar_day_score.weights;
  const compList = [
    { label: "Seasonal Radiation %", val: comp.radiation_percentile, weight: w.radiation, color: "#ff9f0a" },
    { label: "Cloud Clarity", val: comp.cloud_clarity, weight: w.cloud, color: "#0071e3" },
    { label: "Thermal Comfort", val: comp.thermal_comfort, weight: w.thermal, color: "#34c759" },
  ];
  el("scoreComponents").innerHTML = compList
    .map(
      (c) => `
      <div>
        <div class="comp-item-top">
          <span>${c.label} (${Math.round(c.weight * 100)}%)</span>
          <strong>${c.val.toFixed(0)} / 100</strong>
        </div>
        <div class="prob-track">
          <div class="prob-fill" style="width:${c.val}%; background:${c.color}"></div>
        </div>
      </div>`
    )
    .join("");

  const inp = pred.inputs_summary;
  el("observedWeatherGrid").innerHTML = [
    { label: "Today Radiation", val: `${inp.radiation_mj} MJ/m²` },
    { label: "Cloud Cover", val: `${inp.cloud_cover}%` },
    { label: "Mean Temp", val: `${inp.temperature_mean} °C` },
    { label: "Wind (NASA)", val: `${inp.wind_speed_ms} m/s` },
  ]
    .map((m) => `<div class="mini-stat"><span>${m.label}</span><strong>${m.val}</strong></div>`)
    .join("");

  const ep = pred.energy_and_payback;
  el("tomorrowKwh").textContent = `${ep.tomorrow_kwh.toFixed(1)} kWh`;
  const prNote = ep.effective_pr ? ` · PR ${ep.effective_pr.toFixed(2)}` : "";
  el("specificYieldSub").textContent = `${pred.predicted_normalized_yield.toFixed(2)} kWh / kWp${prNote}`;
  el("tomorrowSavings").textContent = `${ep.currency} ${formatNumber(ep.tomorrow_savings, 0)}`;
  el("annualKwh").textContent = `${formatNumber(ep.annual_kwh, 0)} kWh`;
  el("paybackYears").textContent = `${ep.payback_years.toFixed(2)} yrs`;
  el("annualSavingsSub").textContent = `${ep.currency} ${formatNumber(ep.annual_savings, 0)} / yr`;
  el("roiBadge").textContent = `${ep.annual_roi_percent.toFixed(1)}% Annual ROI`;

  renderPaybackChart(Number(el("systemCostInput").value), ep.annual_savings, ep.payback_years);
}

function renderPaybackChart(systemCost, annualSavings, paybackYears) {
  const svg = el("paybackChart");
  const w = 560;
  const h = 210;
  const pad = { l: 58, r: 20, t: 18, b: 30 };
  const years = Array.from({ length: 11 }, (_, i) => i);
  const maxVal = Math.max(systemCost * 1.35, annualSavings * 10);

  const x = (yr) => pad.l + (yr / 10) * (w - pad.l - pad.r);
  const y = (val) => h - pad.b - (val / maxVal) * (h - pad.t - pad.b);

  const pts = years.map((yr) => `${x(yr).toFixed(1)},${y(yr * annualSavings).toFixed(1)}`).join(" ");
  const areaPts = `${x(0).toFixed(1)},${y(0).toFixed(1)} ${pts} ${x(10).toFixed(1)},${y(0).toFixed(1)}`;
  const costY = y(systemCost).toFixed(1);

  let breakEvenMarker = "";
  if (paybackYears <= 10) {
    const bx = x(paybackYears).toFixed(1);
    const by = y(systemCost).toFixed(1);
    breakEvenMarker = `
      <circle cx="${bx}" cy="${by}" r="5" fill="#34c759" stroke="#fff" stroke-width="2"></circle>
      <text x="${Math.min(Number(bx) + 8, w - 95)}" y="${Number(by) - 10}" font-size="11" font-weight="600" fill="#28a745">Break-even ${paybackYears.toFixed(1)}y</text>
    `;
  }

  svg.innerHTML = `
    <line x1="${pad.l}" y1="${costY}" x2="${w - pad.r}" y2="${costY}" stroke="#ff9f0a" stroke-dasharray="5 4" stroke-width="1.5"></line>
    <text x="${pad.l + 4}" y="${Number(costY) - 6}" font-size="10" font-weight="600" fill="#e68a00">System Cost</text>
    <polygon points="${areaPts}" fill="rgba(0,113,227,0.12)"></polygon>
    <polyline points="${pts}" fill="none" stroke="#0071e3" stroke-width="2.5" stroke-linecap="round"></polyline>
    ${breakEvenMarker}
    ${years
      .filter((yr) => yr % 2 === 0)
      .map(
        (yr) =>
          `<text x="${x(yr)}" y="${h - 8}" text-anchor="middle" font-size="10" fill="#86868b">Yr ${yr}</text>`
      )
      .join("")}
    <text x="${pad.l - 8}" y="${pad.t + 6}" text-anchor="end" font-size="10" fill="#86868b">${(maxVal / 1000).toFixed(0)}k</text>
    <text x="${pad.l - 8}" y="${h - pad.b}" text-anchor="end" font-size="10" fill="#86868b">0</text>
  `;
}

function renderRegressionTable(models) {
  const isUnseen = state.regSplit === "unseen";
  const isYield = state.regTarget === "yield";

  let modelDict;
  let baseDict;
  if (isYield) {
    modelDict = isUnseen ? models.unseen_yield_models : models.yield_models;
    baseDict = isUnseen ? models.unseen_baselines.normalized_yield : models.baselines.normalized_yield;
  } else {
    modelDict = isUnseen ? models.unseen_regression_models : models.regression_models;
    baseDict = isUnseen ? models.unseen_baselines.regression : models.baselines.regression;
  }

  const bestKey = Object.keys(modelDict).reduce((a, b) => (modelDict[a].mae < modelDict[b].mae ? a : b));

  const rows = [
    ...Object.entries(modelDict).map(([name, m]) => ({
      name,
      ...m,
      cv_mae_mean: m.cv_mae_mean ?? null,
      highlight: name === bestKey,
    })),
    ...Object.entries(baseDict).map(([name, m]) => ({
      name,
      ...m,
      cv_mae_mean: null,
      highlight: false,
    })),
  ];

  el("regTable").innerHTML = `
    <thead><tr><th>Model / Baseline</th><th>MAE</th><th>RMSE</th><th>R²</th><th>CV MAE</th></tr></thead>
    <tbody>
      ${rows
        .map(
          (r) => `<tr class="${r.highlight ? "highlight" : ""}">
            <td>${r.name}</td>
            <td>${r.mae.toFixed(3)}</td>
            <td>${r.rmse.toFixed(3)}</td>
            <td>${r.r2.toFixed(3)}</td>
            <td>${r.cv_mae_mean !== null ? r.cv_mae_mean.toFixed(3) : "—"}</td>
          </tr>`
        )
        .join("")}
    </tbody>`;
}

function renderModelsSection(models, scoreValidation) {
  const split = models.split;
  const bestYieldUnseen = models.unseen_yield_models[models.best_yield_regressor];
  el("splitSummaryStrip").innerHTML = [
    { label: "Multi-Site Train (4 Cities)", val: `${formatNumber(split.train_samples)} d (${split.train_start.slice(0, 4)}–${split.train_end.slice(0, 4)})` },
    { label: "Temporal Test (4 Cities)", val: `${formatNumber(split.test_samples)} d (${split.test_start.slice(0, 4)})` },
    { label: "Unseen Held-Out Site", val: `${split.unseen_site} (${split.unseen_site_samples} d · 2025)` },
    { label: "Unseen Yield R² (kWh/kWp)", val: `${bestYieldUnseen.r2.toFixed(3)} · MAE ${bestYieldUnseen.mae.toFixed(3)}` },
  ]
    .map((s) => `<div class="summary-card"><span>${s.label}</span><strong>${s.val}</strong></div>`)
    .join("");

  renderRegressionTable(models);
  renderDualLineChart(el("regSeriesChart"), models.test_predictions);

  const clsNames = Object.keys(models.classification_models);
  el("clsModelTabs").innerHTML = clsNames
    .map(
      (name) =>
        `<button class="model-tab-btn ${name === state.activeModelTab ? "active" : ""}" data-cls="${name}">${name}</button>`
    )
    .join("");

  el("clsModelTabs").querySelectorAll(".model-tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.activeModelTab = btn.dataset.cls;
      renderModelsSection(models, scoreValidation);
    });
  });

  const activeCls = models.classification_models[state.activeModelTab];
  const unseenCls = models.unseen_classification_models[state.activeModelTab];
  el("clsSelectedMetrics").innerHTML = [
    { label: "2025 Accuracy", val: `${(activeCls.accuracy * 100).toFixed(1)}%` },
    { label: "Unseen (Multan)", val: `${(unseenCls.accuracy * 100).toFixed(1)}%` },
    { label: "CV Mean Acc", val: `${(activeCls.cv_accuracy_mean * 100).toFixed(1)}%` },
    { label: "Tuned Param", val: activeCls.best_param },
  ]
    .map((m) => `<div class="mini-stat"><span>${m.label}</span><strong>${m.val}</strong></div>`)
    .join("");

  const labels = ["Poor", "OK", "Good"];
  const maxCell = Math.max(...activeCls.confusion_matrix.flat(), 1);
  let cmHtml = `<div class="cm-head"></div>${labels.map((l) => `<div class="cm-head">${l}</div>`).join("")}`;
  activeCls.confusion_matrix.forEach((row, rIdx) => {
    cmHtml += `<div class="cm-head">${labels[rIdx]}</div>`;
    row.forEach((val, cIdx) => {
      const alpha = (0.12 + 0.72 * (val / maxCell)).toFixed(2);
      const bg = rIdx === cIdx ? `rgba(52, 199, 89, ${alpha})` : `rgba(0, 113, 227, ${alpha * 0.45})`;
      cmHtml += `<div class="cm-cell" style="background:${bg}">${val}</div>`;
    });
  });
  el("confusionMatrixGrid").innerHTML = cmHtml;

  el("tuningBars").innerHTML = activeCls.tuning
    .map(
      (t) => `
      <div class="tuning-item">
        <div class="tuning-top"><span>${t.param}</span><strong>${(t.cv_accuracy * 100).toFixed(1)}%</strong></div>
        <div class="prob-track"><div class="prob-fill" style="width:${t.cv_accuracy * 100}%; background:#0071e3"></div></div>
      </div>`
    )
    .join("");

  const majEntry = Object.entries(models.baselines.classification)[0];
  const unseenMajEntry = Object.entries(models.unseen_baselines.classification)[0];
  const clsRows = [
    ...clsNames.map((n) => ({
      name: n,
      ...models.classification_models[n],
      unseen_acc: models.unseen_classification_models[n].accuracy,
      highlight: n === models.best_classifier,
    })),
    {
      name: majEntry[0],
      ...majEntry[1],
      unseen_acc: unseenMajEntry[1].accuracy,
      cv_accuracy_mean: null,
      highlight: false,
    },
  ];
  el("clsCompareTable").innerHTML = `
    <thead><tr><th>Classifier / Baseline</th><th>2025 Acc</th><th>Unseen (Multan)</th><th>Macro F1</th><th>CV Acc</th></tr></thead>
    <tbody>
      ${clsRows
        .map(
          (r) => `<tr class="${r.highlight ? "highlight" : ""}">
            <td>${r.name}</td>
            <td>${(r.accuracy * 100).toFixed(1)}%</td>
            <td>${(r.unseen_acc * 100).toFixed(1)}%</td>
            <td>${r.f1_macro.toFixed(3)}</td>
            <td>${r.cv_accuracy_mean !== null ? `${(r.cv_accuracy_mean * 100).toFixed(1)}%` : "—"}</td>
          </tr>`
        )
        .join("")}
    </tbody>`;

  renderResidualDiagnostics(models.residuals);

  el("scoreValidationTable").innerHTML = `
    <thead><tr><th>Weight Preset</th><th>Weights (R/C/T)</th><th>Energy Corr (r)</th><th>Score Corr (r)</th><th>Score MAE</th></tr></thead>
    <tbody>
      ${scoreValidation.candidates
        .map(
          (c) => `<tr class="${c.name === scoreValidation.selected.name ? "highlight" : ""}">
            <td>${c.name}</td>
            <td>${c.weights.radiation}/${c.weights.cloud}/${c.weights.thermal}</td>
            <td>${c.energy_correlation.toFixed(3)}</td>
            <td>${c.pred_vs_actual_score_corr.toFixed(3)}</td>
            <td>${c.score_mae.toFixed(1)}</td>
          </tr>`
        )
        .join("")}
    </tbody>`;

  renderScatterSvg(
    el("scoreScatterChart"),
    scoreValidation.validation_scatter.map((d) => ({ x: d.actual_score, y: d.predicted_score })),
    100,
    100,
    "Actual Score",
    "Predicted Score",
    "#0071e3"
  );
}

function renderResidualDiagnostics(residuals) {
  const panels = [
    { title: "By Season", rows: residuals.by_season },
    { title: "By Sky Condition", rows: residuals.by_sky },
    { title: "By Site (Multan = Unseen)", rows: residuals.by_site },
  ];

  el("residualGrid").innerHTML = panels
    .map(
      (panel) => `
      <div class="residual-panel">
        <div class="sub-heading">${panel.title}</div>
        <table class="apple-table">
          <thead><tr><th>Group</th><th>MAE</th><th>Bias</th><th>R²</th></tr></thead>
          <tbody>
            ${panel.rows
              .map(
                (r) => `<tr class="${r.group === "Multan" ? "highlight" : ""}">
                  <td>${r.group}</td>
                  <td>${r.mae.toFixed(2)}</td>
                  <td>${r.bias >= 0 ? "+" : ""}${r.bias.toFixed(2)}</td>
                  <td>${r.r2.toFixed(2)}</td>
                </tr>`
              )
              .join("")}
          </tbody>
        </table>
      </div>`
    )
    .join("");
}

function renderDualLineChart(svg, rows) {
  const sample = rows.filter((_, idx) => idx % 3 === 0);
  const w = 560;
  const h = 220;
  const pad = { l: 40, r: 14, t: 18, b: 28 };
  const maxY = 30;
  const x = (i) => pad.l + (i / Math.max(sample.length - 1, 1)) * (w - pad.l - pad.r);
  const y = (v) => h - pad.b - (v / maxY) * (h - pad.t - pad.b);

  const actPts = sample.map((d, i) => `${x(i).toFixed(1)},${y(d.actual_radiation).toFixed(1)}`).join(" ");
  const predPts = sample.map((d, i) => `${x(i).toFixed(1)},${y(d.predicted_radiation).toFixed(1)}`).join(" ");

  svg.innerHTML = `
    <line x1="${pad.l}" y1="${y(15)}" x2="${w - pad.r}" y2="${y(15)}" stroke="rgba(0,0,0,0.06)"></line>
    <polyline points="${actPts}" fill="none" stroke="rgba(29,29,31,0.35)" stroke-width="1.6"></polyline>
    <polyline points="${predPts}" fill="none" stroke="#0071e3" stroke-width="2"></polyline>
    <circle cx="${pad.l + 10}" cy="12" r="4" fill="rgba(29,29,31,0.4)"></circle>
    <text x="${pad.l + 18}" y="16" font-size="11" fill="#6e6e73">Actual</text>
    <circle cx="${pad.l + 72}" cy="12" r="4" fill="#0071e3"></circle>
    <text x="${pad.l + 80}" y="16" font-size="11" fill="#6e6e73">Predicted</text>
    <text x="${pad.l - 6}" y="${pad.t + 6}" text-anchor="end" font-size="10" fill="#86868b">30</text>
    <text x="${pad.l - 6}" y="${h - pad.b}" text-anchor="end" font-size="10" fill="#86868b">0</text>
    <text x="${pad.l}" y="${h - 8}" font-size="10" fill="#86868b">Jan 2025</text>
    <text x="${w - pad.r}" y="${h - 8}" text-anchor="end" font-size="10" fill="#86868b">Dec 2025</text>
  `;
}

function renderExplorerSection(exp, cityName = "Karachi") {
  const s = exp.summary;
  el("explorerCityTag").textContent = `${cityName} · 5-Year Avg`;
  el("explorerStatsStrip").innerHTML = [
    { label: `${cityName} Historical Days`, val: `${formatNumber(s.total_days)} d` },
    { label: "Mean Solar Radiation", val: `${s.radiation_mean} MJ/m²` },
    { label: "Mean Cloud Cover", val: `${s.cloud_mean}%` },
    { label: "Mean Temperature", val: `${s.temp_mean} °C` },
  ]
    .map((k) => `<div class="summary-card"><span>${k.label}</span><strong>${k.val}</strong></div>`)
    .join("");

  renderMonthlyBarChart(el("monthlyChart"), exp.monthly_summary);
  renderInteractiveDailySeries(el("dailySeriesChart"), exp.latest_year_series);
  renderHistogram(el("histogramChart"), exp.histogram);
  renderScatterSvg(
    el("scatterCloudChart"),
    exp.scatter_sample.map((d) => ({ x: d.cloud, y: d.radiation })),
    100,
    30,
    "Cloud Cover (%)",
    "Radiation (MJ/m²)",
    "#ff9f0a"
  );

  el("yearlyTable").innerHTML = `
    <thead><tr><th>Year</th><th>Days</th><th>Mean Radiation</th><th>Total Radiation</th><th>Mean Cloud Cover</th><th>Mean Temp</th></tr></thead>
    <tbody>
      ${exp.yearly_summary
        .map(
          (y) => `<tr>
            <td><strong>${y.year}</strong></td>
            <td>${y.days}</td>
            <td>${y.radiation_mean} MJ/m²</td>
            <td>${formatNumber(y.radiation_total, 0)} MJ/m²</td>
            <td>${y.cloud_mean}%</td>
            <td>${y.temp_mean} °C</td>
          </tr>`
        )
        .join("")}
    </tbody>`;
}

function renderMonthlyBarChart(svg, monthly) {
  const w = 560;
  const h = 230;
  const pad = { l: 38, r: 12, t: 20, b: 28 };
  const maxVal = Math.max(...monthly.map((m) => m.radiation_mean)) * 1.15;
  const barW = (w - pad.l - pad.r) / monthly.length;

  svg.innerHTML = monthly
    .map((m, idx) => {
      const barH = (m.radiation_mean / maxVal) * (h - pad.t - pad.b);
      const x = pad.l + idx * barW + 6;
      const y = h - pad.b - barH;
      return `
        <rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${(barW - 12).toFixed(1)}" height="${barH.toFixed(1)}" rx="6" fill="#ff9f0a" opacity="0.88"></rect>
        <text x="${(x + (barW - 12) / 2).toFixed(1)}" y="${(y - 5).toFixed(1)}" text-anchor="middle" font-size="10" font-weight="600" fill="#1d1d1f">${m.radiation_mean.toFixed(1)}</text>
        <text x="${(x + (barW - 12) / 2).toFixed(1)}" y="${h - 8}" text-anchor="middle" font-size="10" fill="#86868b">${MONTHS[idx]}</text>
      `;
    })
    .join("");
}

function renderInteractiveDailySeries(svg, series) {
  const w = 560;
  const h = 230;
  const pad = { l: 38, r: 14, t: 18, b: 28 };
  const maxY = 30;
  const x = (i) => pad.l + (i / Math.max(series.length - 1, 1)) * (w - pad.l - pad.r);
  const y = (v) => h - pad.b - (v / maxY) * (h - pad.t - pad.b);

  const pts = series.map((d, i) => `${x(i).toFixed(1)},${y(d.radiation).toFixed(1)}`).join(" ");
  const areaPts = `${x(0).toFixed(1)},${y(0).toFixed(1)} ${pts} ${x(series.length - 1).toFixed(1)},${y(0).toFixed(1)}`;

  svg.innerHTML = `
    <polygon points="${areaPts}" fill="rgba(255,159,10,0.14)"></polygon>
    <polyline points="${pts}" fill="none" stroke="#ff9f0a" stroke-width="1.8"></polyline>
    <line id="dailyCursor" x1="0" y1="${pad.t}" x2="0" y2="${h - pad.b}" stroke="#0071e3" stroke-width="1" opacity="0"></line>
    <circle id="dailyDot" cx="0" cy="0" r="4" fill="#0071e3" opacity="0"></circle>
    <text x="${pad.l - 6}" y="${pad.t + 6}" text-anchor="end" font-size="10" fill="#86868b">30</text>
    <text x="${pad.l - 6}" y="${h - pad.b}" text-anchor="end" font-size="10" fill="#86868b">0</text>
    <text x="${pad.l}" y="${h - 8}" font-size="10" fill="#86868b">Jan</text>
    <text x="${w - pad.r}" y="${h - 8}" text-anchor="end" font-size="10" fill="#86868b">Dec</text>
  `;

  svg.onmousemove = (evt) => {
    const rect = svg.getBoundingClientRect();
    const relX = ((evt.clientX - rect.left) / rect.width) * w;
    const ratio = Math.min(Math.max((relX - pad.l) / (w - pad.l - pad.r), 0), 1);
    const idx = Math.round(ratio * (series.length - 1));
    const item = series[idx];
    const cx = x(idx);
    const cy = y(item.radiation);
    const cursor = el("dailyCursor");
    const dot = el("dailyDot");
    cursor.setAttribute("x1", cx);
    cursor.setAttribute("x2", cx);
    cursor.setAttribute("opacity", "1");
    dot.setAttribute("cx", cx);
    dot.setAttribute("cy", cy);
    dot.setAttribute("opacity", "1");
    el("seriesHoverTag").textContent = `${item.date} · ${item.radiation} MJ/m² · ${item.cloud}% cloud`;
  };
}

function renderHistogram(svg, hist) {
  const w = 560;
  const h = 220;
  const pad = { l: 38, r: 12, t: 18, b: 28 };
  const maxCount = Math.max(...hist.counts, 1);
  const barW = (w - pad.l - pad.r) / hist.counts.length;

  svg.innerHTML = hist.counts
    .map((count, i) => {
      const barH = (count / maxCount) * (h - pad.t - pad.b);
      const x = pad.l + i * barW + 2;
      const y = h - pad.b - barH;
      const label = i % 3 === 0 ? `<text x="${x}" y="${h - 8}" font-size="10" fill="#86868b">${hist.edges[i].toFixed(0)}</text>` : "";
      return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(barW - 4, 2).toFixed(1)}" height="${barH.toFixed(1)}" rx="4" fill="#0071e3" opacity="0.82"></rect>${label}`;
    })
    .join("");
}

function renderScatterSvg(svg, points, maxX, maxY, xLabel, yLabel, color) {
  const w = 560;
  const h = 220;
  const pad = { l: 42, r: 16, t: 16, b: 30 };
  const x = (v) => pad.l + (Math.min(Math.max(v, 0), maxX) / maxX) * (w - pad.l - pad.r);
  const y = (v) => h - pad.b - (Math.min(Math.max(v, 0), maxY) / maxY) * (h - pad.t - pad.b);

  svg.innerHTML = `
    <line x1="${pad.l}" y1="${h - pad.b}" x2="${w - pad.r}" y2="${h - pad.b}" stroke="rgba(0,0,0,0.1)"></line>
    <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${h - pad.b}" stroke="rgba(0,0,0,0.1)"></line>
    ${points
      .map((p) => `<circle cx="${x(p.x).toFixed(1)}" cy="${y(p.y).toFixed(1)}" r="3.2" fill="${color}" opacity="0.58"></circle>`)
      .join("")}
    <text x="${(pad.l + w - pad.r) / 2}" y="${h - 6}" text-anchor="middle" font-size="10" fill="#86868b">${xLabel}</text>
    <text x="${pad.l + 6}" y="${pad.t + 10}" font-size="10" fill="#86868b">${yLabel}</text>
  `;
}

function renderVisionSection(vision) {
  el("tensorShapeBadge").textContent = `Batch: [${vision.batch_shape.join(", ")}]`;
  el("visionMetaStrip").innerHTML = [
    { label: "NumPy Shape", val: `(${vision.batch_shape.join(", ")})` },
    { label: "DType & Range", val: `${vision.batch_dtype} · [${vision.value_range[0]}, ${vision.value_range[1]}]` },
    { label: "Radiation Scale", val: `${vision.radiation_range_mj[0]}–${vision.radiation_range_mj[1]} MJ/m²` },
  ]
    .map((m) => `<div class="mini-stat"><span>${m.label}</span><strong>${m.val}</strong></div>`)
    .join("");

  el("fullHeatmapImg").src = vision.full_heatmap_base64;
  el("croppedHeatmapImg").src = vision.processed_crop_base64;

  el("yearTilesGrid").innerHTML = vision.year_tiles
    .map(
      (t) => `
      <div class="tile-card">
        <img src="${t.image_base64}" alt="Year ${t.year} tile">
        <span>${t.year}</span>
        <small>μ = ${t.mean_intensity.toFixed(2)}</small>
      </div>`
    )
    .join("");
}

function bindAttentionControls() {
  el("attentionForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const sentence = el("attentionInput").value.trim();
    if (!sentence) return;
    await fetchAttention(sentence);
  });

  el("attentionPresets").querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", async () => {
      el("attentionInput").value = chip.dataset.text;
      await fetchAttention(chip.dataset.text);
    });
  });
}

async function fetchAttention(sentence) {
  const res = await fetch("/api/attention", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sentence }),
  });
  if (!res.ok) return;
  const data = await res.json();
  renderAttentionMatrix(data);
}

function renderAttentionMatrix(attn) {
  const tokens = attn.tokens;
  const weights = attn.attention_weights;

  let html = `<table class="attn-table"><thead><tr><th></th>${tokens.map((t) => `<th>${escapeHtml(t)}</th>`).join("")}</tr></thead><tbody>`;
  weights.forEach((row, r) => {
    html += `<tr><th>${escapeHtml(tokens[r])}</th>`;
    row.forEach((w, c) => {
      const alpha = Math.min(Math.max(w * 1.6, 0.08), 0.95).toFixed(2);
      const textColor = w > 0.35 ? "#ffffff" : "#1d1d1f";
      const qTok = escapeHtml(tokens[r]);
      const kTok = escapeHtml(tokens[c]);
      html += `<td class="attn-cell" data-q="${qTok}" data-k="${kTok}" data-w="${w.toFixed(3)}" style="background:rgba(0,113,227,${alpha}); color:${textColor}">${w.toFixed(2)}</td>`;
    });
    html += "</tr>";
  });
  html += "</tbody></table>";

  const wrap = el("attentionMatrixWrap");
  wrap.innerHTML = html;
  wrap.querySelectorAll(".attn-cell").forEach((cell) => {
    cell.addEventListener("mouseenter", () => {
      el("attentionHoverReadout").textContent = `Query "${cell.dataset.q}" → Key "${cell.dataset.k}" : α = ${cell.dataset.w}`;
    });
  });

  el("archNotes").innerHTML = attn.architecture_notes
    .map((note) => `<div class="arch-note">${escapeHtml(note)}</div>`)
    .join("");
}

document.addEventListener("DOMContentLoaded", init);
