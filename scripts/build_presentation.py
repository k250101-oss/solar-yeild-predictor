import json
from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "docs"
FIG_DIR = DOCS_DIR / "figures"

BG_DARK = RGBColor(15, 23, 42)
BG_LIGHT = RGBColor(248, 250, 252)
WHITE = RGBColor(255, 255, 255)
AMBER = RGBColor(217, 119, 6)
BLUE = RGBColor(37, 99, 235)
GREEN = RGBColor(5, 150, 105)
SLATE = RGBColor(51, 65, 85)
MUTED = RGBColor(100, 116, 139)
BORDER = RGBColor(203, 213, 225)


def set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title: str, tag: str, page_num: int) -> None:
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.12))
    bar.fill.solid()
    bar.fill.fore_color.rgb = AMBER
    bar.line.fill.background()

    tb_tag = slide.shapes.add_textbox(Inches(0.6), Inches(0.28), Inches(9.0), Inches(0.3))
    p_tag = tb_tag.text_frame.paragraphs[0]
    p_tag.text = tag.upper()
    p_tag.font.size = Pt(10.5)
    p_tag.font.bold = True
    p_tag.font.color.rgb = AMBER

    tb_title = slide.shapes.add_textbox(Inches(0.6), Inches(0.54), Inches(11.8), Inches(0.6))
    p_t = tb_title.text_frame.paragraphs[0]
    p_t.text = title
    p_t.font.size = Pt(24)
    p_t.font.bold = True
    p_t.font.color.rgb = BG_DARK

    tb_num = slide.shapes.add_textbox(Inches(11.8), Inches(7.05), Inches(1.0), Inches(0.3))
    p_n = tb_num.text_frame.paragraphs[0]
    p_n.alignment = PP_ALIGN.RIGHT
    p_n.text = f"{page_num} / 12"
    p_n.font.size = Pt(10)
    p_n.font.color.rgb = MUTED

    tb_foot = slide.shapes.add_textbox(Inches(0.6), Inches(7.05), Inches(9.5), Inches(0.3))
    p_f = tb_foot.text_frame.paragraphs[0]
    p_f.text = "Solar Panel Yield Estimator  |  FAST-NUCES Karachi  |  Programming For AI (BAI-3C)"
    p_f.font.size = Pt(10)
    p_f.font.color.rgb = MUTED


def add_card(slide, left: float, top: float, width: float, height: float, accent: RGBColor | None = None) -> object:
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.adjustments[0] = 0.04
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = BORDER
    card.line.width = Pt(1.0)
    if accent is not None:
        stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.08))
        stripe.fill.solid()
        stripe.fill.fore_color.rgb = accent
        stripe.line.fill.background()
    return card


def add_bullets(slide, left: float, top: float, width: float, height: float, heading: str, items: list[str], h_color: RGBColor = BG_DARK, font_size: float = 13.5) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = heading
    p0.font.size = Pt(15)
    p0.font.bold = True
    p0.font.color.rgb = h_color
    p0.space_after = Pt(8)
    for item in items:
        p = tf.add_paragraph()
        p.text = f"•  {item}"
        p.font.size = Pt(font_size)
        p.font.color.rgb = SLATE
        p.space_after = Pt(6)


def add_kpi(slide, left: float, top: float, width: float, height: float, label: str, value: str, sub: str, accent: RGBColor) -> None:
    add_card(slide, left, top, width, height, accent=accent)
    tb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.16), Inches(width - 0.36), Inches(height - 0.24))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = label
    p0.font.size = Pt(11)
    p0.font.bold = True
    p0.font.color.rgb = MUTED
    p1 = tf.add_paragraph()
    p1.text = value
    p1.font.size = Pt(24)
    p1.font.bold = True
    p1.font.color.rgb = BG_DARK
    p1.space_before = Pt(4)
    p1.space_after = Pt(4)
    p2 = tf.add_paragraph()
    p2.text = sub
    p2.font.size = Pt(10.5)
    p2.font.color.rgb = SLATE


def build_deck() -> Path:
    with (ROOT / "models" / "metrics.json").open("r", encoding="utf-8") as handle:
        metrics = json.load(handle)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    s1 = prs.slides.add_slide(blank)
    set_bg(s1, BG_DARK)
    glow = s1.shapes.add_shape(MSO_SHAPE.OVAL, Inches(9.5), Inches(-1.2), Inches(5.2), Inches(5.2))
    glow.fill.solid()
    glow.fill.fore_color.rgb = RGBColor(217, 119, 6)
    glow.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.85), Inches(1.0), Inches(9.2), Inches(3.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "FAST-NUCES KARACHI  |  PROGRAMMING FOR AI (BAI-3C)"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = RGBColor(251, 191, 36)
    p2 = tf.add_paragraph()
    p2.text = "Solar Panel Yield Estimator"
    p2.font.size = Pt(44)
    p2.font.bold = True
    p2.font.color.rgb = WHITE
    p2.space_before = Pt(14)
    p3 = tf.add_paragraph()
    p3.text = "Multi-Source Next-Day Irradiance Forecasting, Calibrated Sky Classification,\nSeasonal Solar Day Scoring, and Household PV Payback Analysis"
    p3.font.size = Pt(17)
    p3.font.color.rgb = RGBColor(203, 213, 225)
    p3.space_before = Pt(12)

    members = [
        ("25k-0101  Adeel Sabar", "Data Ingestion, Fusion Pipeline, FastAPI & Custom-Location Web UI"),
        ("25K-0019  Syed Yahya Raza", "59-Feature Engineering, ClearSkyRatio ML, Calibration & Residual Audit"),
        ("25k-0033  Huzaifa Iftikhar", "Seasonal Solar Day Score, PV Payback Math, OpenCV & NumPy Attention"),
    ]
    for idx, (name, role) in enumerate(members):
        x = 0.85 + idx * 3.95
        box = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(4.55), Inches(3.75), Inches(1.65))
        box.adjustments[0] = 0.06
        box.fill.solid()
        box.fill.fore_color.rgb = RGBColor(30, 41, 59)
        box.line.color.rgb = RGBColor(71, 85, 105)
        mtb = s1.shapes.add_textbox(Inches(x + 0.18), Inches(4.72), Inches(3.4), Inches(1.3))
        mtf = mtb.text_frame
        mtf.word_wrap = True
        mp0 = mtf.paragraphs[0]
        mp0.text = name
        mp0.font.size = Pt(14)
        mp0.font.bold = True
        mp0.font.color.rgb = RGBColor(251, 191, 36)
        mp1 = mtf.add_paragraph()
        mp1.text = role
        mp1.font.size = Pt(11.5)
        mp1.font.color.rgb = RGBColor(226, 232, 240)
        mp1.space_before = Pt(6)

    repo_tb = s1.shapes.add_textbox(Inches(0.85), Inches(6.65), Inches(11.5), Inches(0.4))
    rp = repo_tb.text_frame.paragraphs[0]
    rp.text = "GitHub: https://github.com/k250101-oss/solar-yeild-predictor"
    rp.font.size = Pt(12)
    rp.font.color.rgb = RGBColor(148, 163, 184)

    s2 = prs.slides.add_slide(blank)
    set_bg(s2, BG_LIGHT)
    add_header(s2, "Problem Statement & Project Objectives", "01  Motivation & Scope", 2)
    add_card(s2, 0.6, 1.35, 5.9, 5.3, accent=AMBER)
    add_bullets(
        s2,
        0.85,
        1.55,
        5.4,
        4.9,
        "Why Static Solar Averages Fail Households",
        [
            "Installers quote flat annual kWh averages that ignore winter haze, monsoon storm fronts, and dusty summer heat.",
            "Comparing a December day (14 MJ/m²) against May clear-sky totals mislabels healthy winter days as 'Poor'.",
            "Over-optimistic efficiency assumes constant 0.90 PR instead of accounting for cell heat loss and urban dust soiling.",
            "Household owners want a plain next-day answer: radiation, expected kWh, rupees saved, and realistic payback.",
        ],
        font_size=13.5,
    )
    add_card(s2, 6.8, 1.35, 5.9, 5.3, accent=BLUE)
    add_bullets(
        s2,
        7.05,
        1.55,
        5.4,
        4.9,
        "Six Core Engineering Objectives",
        [
            "Ingest & fuse 5-year daily archives from Open-Meteo and NASA POWER across 5 Pakistani climate zones.",
            "Engineer 59 strictly leak-free temporal, astronomical, and next-day NWP features.",
            "Beat persistence & climatology baselines on both radiation (MJ/m²) and specific PV yield (kWh/kWp).",
            "Train 5 Platt-calibrated seasonal classifiers (Poor / OK / Good) judged fairly by clear-sky ratio.",
            "Validate a seasonal 0-100 Solar Day Score + thermal/soiling payback calculator.",
            "Integrate course modules (OpenCV TURBO batching + NumPy Self-Attention) in a live FastAPI web app.",
        ],
        font_size=13.0,
    )

    s3 = prs.slides.add_slide(blank)
    set_bg(s3, BG_LIGHT)
    add_header(s3, "Team Engineering Architecture (3-Member Split)", "02  System Ownership", 3)
    cols = [
        (
            "Adeel Sabar (25k-0101)",
            "Data Infrastructure & Full-Stack App",
            AMBER,
            [
                "src/config.py — Dataclass ConfigManager for 5 cities + panel/cost defaults",
                "src/weather_client.py — Open-Meteo Archive, Forecast, NWP & Geocoding + NASA POWER clients",
                "src/data_pipeline.py — Time interpolation, fusion, ASCE clear-sky & wind-cooled yield physics",
                "src/pipeline.py & src/api.py — FastAPI REST endpoints + no-store middleware",
                "web/index.html — Responsive 'Sky Is the Interface' UI & custom location modal",
            ],
        ),
        (
            "Syed Yahya Raza (25K-0019)",
            "Features, ML Modeling & Diagnostics",
            BLUE,
            [
                "src/features.py — 59 predictors: 3-day lags, 7-day rolling stats, solar geometry & NWP t+1",
                "Strict chronology: 2021-2024 train (4 cities) vs 2025 future & Multan unseen hold-out",
                "ClearSkyRatioRegressor wrapper over 16-grid TimeSeriesSplit HistGradientBoostingRegressor",
                "5-family classification tuning (KNN, Decision Tree, LogReg, MLP, Gradient Boosting)",
                "Platt sigmoid CalibratedClassifierCV + residual audits by season, sky & city",
            ],
        ),
        (
            "Huzaifa Iftikhar (25k-0033)",
            "Scoring, Economics & AI Course Modules",
            GREEN,
            [
                "src/solar_score.py — +/-15 day-of-year seasonal radiation percentile + cloud + thermal penalty",
                "Validated 3 weight schemes: Weather-Adjusted (0.50/0.35/0.15) achieved r = 0.9733",
                "Reason-aware advice generator + 10-year cumulative PKR savings & payback curve",
                "src/vision_attention.py — OpenCV COLORMAP_TURBO (5, 64, 64, 3) float32 tensor",
                "Pure NumPy Scaled Dot-Product Self-Attention (d_model=16, d_k=8) with sinusoidal position encoding",
            ],
        ),
    ]
    for i, (who, sub, col, bullets) in enumerate(cols):
        x = 0.55 + i * 4.12
        add_card(s3, x, 1.35, 3.95, 5.4, accent=col)
        add_bullets(s3, x + 0.16, 1.52, 3.62, 5.05, f"{who}\n{sub}", bullets, h_color=col, font_size=11.8)

    s4 = prs.slides.add_slide(blank)
    set_bg(s4, BG_LIGHT)
    add_header(s4, "Multi-Source Dataset & Pakistani Climate Coverage", "03  Dataset & Sources", 4)
    add_kpi(s4, 0.55, 1.3, 2.9, 1.3, "Fused Clean Rows", "9,130", "5 cities x 1,826 days (0 NaNs)", BLUE)
    add_kpi(s4, 3.6, 1.3, 2.9, 1.3, "Temporal Coverage", "2021 - 2025", "4 yrs train / 2025 hold-out", AMBER)
    add_kpi(s4, 6.65, 1.3, 2.9, 1.3, "Engineered Features", "59", "Lags, rolls, geometry & NWP", GREEN)
    add_kpi(s4, 9.7, 1.3, 3.05, 1.3, "Spatial Hold-Out", "Multan", "365 unseen desert days in 2025", RGBColor(124, 58, 237))
    s4.shapes.add_picture(str(FIG_DIR / "fig1_multisite_climatology.png"), Inches(0.6), Inches(2.78), width=Inches(12.1))

    s5 = prs.slides.add_slide(blank)
    set_bg(s5, BG_LIGHT)
    add_header(s5, "Physics-Grounded Target & 59-Feature Engineering", "04  Methodology", 5)
    add_card(s5, 0.55, 1.35, 6.0, 5.35, accent=AMBER)
    add_bullets(
        s5,
        0.78,
        1.52,
        5.55,
        5.0,
        "Realistic PV Yield & Clear-Sky Geometry",
        [
            "Extraterrestrial & ASCE Clear-Sky Anchor H_clr: deterministic daily solar ceiling from latitude & elevation.",
            "Wind-Cooled Cell Temperature: T_cell = T_air + 22.0*(PSH/6) / (1 + 0.25*WS2M) using NASA 2m wind.",
            "Thermal Derating (-0.4%/deg C above 25 deg C) + base PR 0.78 x 0.96 (4% dust soiling) -> realistic ~0.73 effective PR.",
            "Seasonal Labels by Clear-Sky Ratio Tertiles (fit on training only): Poor <= 0.7488, OK <= 0.8607, Good > 0.8607.",
        ],
        font_size=13.0,
    )
    add_card(s5, 6.78, 1.35, 6.0, 5.35, accent=BLUE)
    add_bullets(
        s5,
        7.0,
        1.52,
        5.55,
        5.0,
        "59 Strictly Time-Safe Predictors",
        [
            "33 Lag Features (t, t-1, t-2): shortwave radiation, cloud cover, air temp, max temp, humidity, rain, Kt, NASA wind, yield & clear-sky ratios.",
            "12 Dynamics Features: 3-day rolling means, 1-day weather deltas (cloud, Kt, humidity, temp), 7-day rolling averages.",
            "6 Target Astronomical Features: sin/cos day-of-year, solar noon elevation, daylight length, target_clear_sky_mj & yield.",
            "8 Forecast & Location Features: Open-Meteo t+1 NWP (cloud, temp, precip, max wind) + lat, lon, elevation, tilt.",
        ],
        font_size=12.8,
    )

    s6 = prs.slides.add_slide(blank)
    set_bg(s6, BG_LIGHT)
    add_header(s6, "Next-Day Radiation Forecasting (Karachi 2025 Hold-Out)", "05  Regression Results", 6)
    s6.shapes.add_picture(str(FIG_DIR / "fig2_karachi_2025_forecast.png"), Inches(1.45), Inches(1.18), width=Inches(10.4))
    add_card(s6, 0.55, 5.95, 12.2, 0.9)
    tb6 = s6.shapes.add_textbox(Inches(0.75), Inches(6.05), Inches(11.8), Inches(0.75))
    p6 = tb6.text_frame.paragraphs[0]
    tb6.text_frame.word_wrap = True
    p6.text = (
        f"Why ClearSkyRatioRegressor works: HistGradientBoosting learns cloud attenuation (y / H_clr) instead of raw totals. "
        f"4-City Test MAE drops to {metrics['regression_models']['Gradient Boosting']['mae']:.4f} MJ/m² (R² = {metrics['regression_models']['Gradient Boosting']['r2']:.4f}) "
        f"vs. Persistence {metrics['baselines']['regression']['Persistence (Tomorrow = Today)']['mae']:.4f} MJ/m²; Normalized Yield reaches MAE = {metrics['yield_models']['Gradient Boosting (Yield)']['mae']:.4f} kWh/kWp."
    )
    p6.font.size = Pt(12.5)
    p6.font.color.rgb = BG_DARK

    s7 = prs.slides.add_slide(blank)
    set_bg(s7, BG_LIGHT)
    add_header(s7, "Model Benchmarks & Calibrated Sky Classification", "06  Model Comparison", 7)
    s7.shapes.add_picture(str(FIG_DIR / "fig3_models_and_confusion.png"), Inches(0.55), Inches(1.28), width=Inches(12.2))
    add_card(s7, 0.55, 5.88, 12.2, 0.98)
    tb7 = s7.shapes.add_textbox(Inches(0.75), Inches(5.96), Inches(11.8), Inches(0.85))
    tb7.text_frame.word_wrap = True
    p7 = tb7.text_frame.paragraphs[0]
    p7.text = (
        "5-Fold Platt Sigmoid Calibration Results (2025 Test n=1,460):  "
        "Gradient Boosting 86.44% (F1 0.863)  |  MLP Neural Net 84.86%  |  Decision Tree 84.79%  |  Logistic Reg 83.29%  |  KNN 80.55%  vs.  Majority Baseline 34.52%. "
        "Note: On completely unseen Multan, Ridge regression leads raw MJ/m² (MAE 1.0337 vs 1.1548) and Decision Tree leads classification (82.74%)."
    )
    p7.font.size = Pt(12.2)
    p7.font.color.rgb = BG_DARK

    s8 = prs.slides.add_slide(blank)
    set_bg(s8, BG_LIGHT)
    add_header(s8, "Residual Audit: Where & Why Errors Happen", "07  Diagnostics", 8)
    s8.shapes.add_picture(str(FIG_DIR / "fig4_residual_diagnostics.png"), Inches(0.55), Inches(1.32), width=Inches(12.2))
    cards8 = [
        ("Clear & Dry Autumn Best", "MAE 0.35 - 0.60 MJ/m²", "High predictability under stable clear skies (R² = 0.941 - 0.957).", GREEN),
        ("Monsoon & Cloud Volatility", "MAE 1.35 - 1.58 MJ/m²", "Convective storm clouds fluctuate faster than 24h averages.", AMBER),
        ("Multan Unseen Dust Bias", "Bias -0.90 MJ/m²", "Model slightly over-predicts dusty desert air lacking aerosol PM data.", RGBColor(220, 38, 38)),
    ]
    for i, (t, v, d, c) in enumerate(cards8):
        add_kpi(s8, 0.55 + i * 4.12, 5.38, 3.95, 1.48, t, v, d, c)

    s9 = prs.slides.add_slide(blank)
    set_bg(s9, BG_LIGHT)
    add_header(s9, "Solar Day Score, Vision Batching & Self-Attention", "08  Original Contributions & Course Modules", 9)
    s9.shapes.add_picture(str(FIG_DIR / "fig5_score_vision_attention.png"), Inches(0.55), Inches(1.32), width=Inches(12.2))
    add_card(s9, 0.55, 5.42, 12.2, 1.42)
    add_bullets(
        s9,
        0.75,
        5.52,
        11.8,
        1.25,
        "Validated Design Highlights",
        [
            "Weather-Adjusted Weights (0.50 Radiation Percentile / 0.35 Cloud Clarity / 0.15 Thermal) selected over Balanced & Radiation-Focused (r = 0.9733, Score MAE = 3.70).",
            "OpenCV Pipeline converts Karachi 5x12 monthly radiation matrix to normalized BGR/RGB crops & (5, 64, 64, 3) float32 tensors; Self-Attention implements Softmax(Q K^T / sqrt(d_k)) V in NumPy.",
        ],
        font_size=12.0,
    )

    s10 = prs.slides.add_slide(blank)
    set_bg(s10, BG_LIGHT)
    add_header(s10, "Engineering Fixes & Live Verification (Dec 8, Karachi)", "09  Debugging & Calibration", 10)
    fixes = [
        ("Winter Class & Confidence Fix", "Seasonal clear-sky ratio labels + Platt CalibratedClassifierCV ended December false 'Poor' at 98.1% -> now OK (66.1% OK, 33.3% Good, 0.6% Poor).", BLUE),
        ("Physics-Consistent Efficiency", "Unified Open-Meteo yield target + wind cooling + 4% soiling factor brought effective PR from an unrealistic 0.90 down to 0.73 on Dec 8.", GREEN),
        ("Scikit-learn 1.7 MLP Crash", "Removed string-label NaN crash in early_stopping=True by using alpha=1.0, max_iter=2000; accuracy reached 84.86%.", AMBER),
        ("Browser Stale-Cache Bug", "Consolidated fragmented assets into self-contained web/index.html with FastAPI Cache-Control: no-store headers.", RGBColor(124, 58, 237)),
    ]
    for idx, (title, body, col) in enumerate(fixes):
        r, c = divmod(idx, 2)
        x = 0.55 + c * 6.2
        y = 1.4 + r * 2.65
        add_card(s10, x, y, 5.95, 2.38, accent=col)
        add_bullets(s10, x + 0.2, y + 0.2, 5.55, 2.0, title, [body], h_color=col, font_size=13.5)

    s11 = prs.slides.add_slide(blank)
    set_bg(s11, BG_LIGHT)
    add_header(s11, "Live Web Application: 'The Sky Is the Interface'", "10  UI & Interactive Demo", 11)
    add_kpi(s11, 0.55, 1.35, 2.9, 1.45, "Karachi Live (Dec 8)", "14.46 MJ/m²", "2.93 kWh/kWp | Eff. PR 0.73", AMBER)
    add_kpi(s11, 3.6, 1.35, 2.9, 1.45, "Calibrated Verdict", "OK (66.1%)", "Good 33.3% | Poor 0.6%", BLUE)
    add_kpi(s11, 6.65, 1.35, 2.9, 1.45, "Solar Day Score", "76.7 / 100", "+/-15 DOY seasonal percentile", GREEN)
    add_kpi(s11, 9.7, 1.35, 3.05, 1.45, "5 kW Payback", "2.28 Years", "PKR 659/day | PKR 329k/yr", RGBColor(124, 58, 237))
    add_card(s11, 0.55, 3.05, 12.2, 3.7, accent=BG_DARK)
    add_bullets(
        s11,
        0.8,
        3.28,
        11.7,
        3.3,
        "Full-Stack Capabilities During Live Demo",
        [
            "Dynamic Atmospheric Canvas: Gradient sky, sun bloom intensity, 3 drifting haze layers, and wind-driven particles shift live with Solar Day Score.",
            "Zero-Card Narrative Scroll: Band 1 shows tomorrow's verdict, radiation, energy & PKR savings; Band 2 animates 10-year payback break-even; Band 3 breaks down sub-scores.",
            "Adjust & Simulate Drawer: Live mode vs. manual sky sliders (radiation, cloud, temp, wind), system sizing, and Open-Meteo custom global city search.",
            "Dedicated Secondary Tabs: Model benchmarks & residual tables, 5-year site explorer charts, and interactive OpenCV + Self-Attention token inspector.",
        ],
        font_size=13.0,
    )

    s12 = prs.slides.add_slide(blank)
    set_bg(s12, BG_DARK)
    tb12 = s12.shapes.add_textbox(Inches(0.85), Inches(1.1), Inches(11.6), Inches(1.2))
    p12 = tb12.text_frame.paragraphs[0]
    p12.text = "Conclusion, Limitations & Thank You"
    p12.font.size = Pt(34)
    p12.font.bold = True
    p12.font.color.rgb = WHITE

    add_card(s12, 0.85, 2.35, 5.65, 3.9, accent=GREEN)
    add_bullets(
        s12,
        1.08,
        2.58,
        5.2,
        3.5,
        "Key Takeaways",
        [
            "Clear-sky ratio framing halved MAE (1.64 -> 0.84 MJ/m²) and fixed winter classification bias (86.44% acc).",
            "Every pipeline component — from NASA + Open-Meteo caching to REST inference — runs cleanly offline.",
            "Strong engineering discipline: strict temporal split, held-out Multan audit, and calibrated probabilities.",
        ],
        h_color=GREEN,
        font_size=13.0,
    )
    add_card(s12, 6.8, 2.35, 5.65, 3.9, accent=AMBER)
    add_bullets(
        s12,
        7.03,
        2.58,
        5.2,
        3.5,
        "Honest Limitations & Future Work",
        [
            "No live atmospheric aerosol optical depth (PM2.5/dust) yet -> next upgrade with Copernicus CAMS.",
            "Linear payback model ignores battery degradation, inverter clipping, and export net-metering slabs.",
            "Daily resolution could expand to hourly curves for hour-by-hour appliance load shifting.",
        ],
        h_color=AMBER,
        font_size=13.0,
    )

    tb_q = s12.shapes.add_textbox(Inches(0.85), Inches(6.55), Inches(11.6), Inches(0.5))
    pq = tb_q.text_frame.paragraphs[0]
    pq.text = "Questions & Live Demo Ready   |   github.com/k250101-oss/solar-yeild-predictor"
    pq.font.size = Pt(14)
    pq.font.bold = True
    pq.font.color.rgb = RGBColor(251, 191, 36)

    out_path = DOCS_DIR / "Solar_Panel_Yield_Presentation.pptx"
    prs.save(str(out_path))
    return out_path


if __name__ == "__main__":
    p = build_deck()
    print("PPTX:", p, p.stat().st_size)
