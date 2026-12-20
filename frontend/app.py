import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

API = "http://localhost:8000"
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# Exact model input order (data/model_schema.json -> feature_columns)
FEATURES = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke", "HeartDiseaseorAttack",
    "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost",
    "GenHlth", "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income",
]
SIZES = {"small": 500, "medium": 2000, "large": 10000}
DP_MODELS = [
    "dp_eps_10.0", "dp_eps_5.0", "dp_eps_2.0", "dp_eps_1.0",
    "dp_eps_0.5", "dp_eps_0.1", "dp_eps_0.05", "dp_eps_0.01",
]
MODEL_TYPES = ["normal", "tuned"] + DP_MODELS
MODES = ["full_probability", "rounded_risk", "label_only"]
DEMO_POOL = 150

AGE_CODES = {
    1: "18–24", 2: "25–29", 3: "30–34", 4: "35–39", 5: "40–44", 6: "45–49", 7: "50–54",
    8: "55–59", 9: "60–64", 10: "65–69", 11: "70–74", 12: "75–79", 13: "80+",
}
GENHLTH_CODES = {1: "Excellent", 2: "Very Good", 3: "Good", 4: "Fair", 5: "Poor"}
EDU_CODES = {
    1: "Never attended / Kindergarten", 2: "Grades 1–8", 3: "Grades 9–11",
    4: "Grade 12 / GED", 5: "College 1–3 years", 6: "College 4+ years",
}
INCOME_CODES = {
    1: "< $10k", 2: "$10k–15k", 3: "$15k–20k", 4: "$20k–25k",
    5: "$25k–35k", 6: "$35k–50k", 7: "$50k–75k", 8: "≥ $75k",
}
BINARY_GROUPS = {
    "Cardiometabolic": {
        "HighBP": "High blood pressure",
        "HighChol": "High cholesterol",
        "CholCheck": "Cholesterol check (5y)",
        "Stroke": "History of stroke",
        "HeartDiseaseorAttack": "Heart disease / MI",
    },
    "Lifestyle": {
        "Smoker": "Smoked ≥ 100 cigarettes",
        "PhysActivity": "Physical activity (30d)",
        "Fruits": "Daily fruit intake",
        "Veggies": "Daily vegetable intake",
        "HvyAlcoholConsump": "Heavy alcohol use",
    },
    "Access & Mobility": {
        "AnyHealthcare": "Health coverage",
        "NoDocbcCost": "Cost barrier to care",
        "DiffWalk": "Difficulty walking",
    },
}
DEFAULTS = dict(
    HighBP=1, HighChol=0, CholCheck=1, BMI=28.0, Smoker=0, Stroke=0, HeartDiseaseorAttack=0,
    PhysActivity=1, Fruits=1, Veggies=1, HvyAlcoholConsump=0, AnyHealthcare=1, NoDocbcCost=0,
    GenHlth=3, MentHlth=2, PhysHlth=3, DiffWalk=0, Sex=0, Age=8, Education=5, Income=6,
)

# Palette: Apple Light Canvas + Deep Ocean Blue, Turquoise, Sea-Green & Burgundy
BURGUNDY = "#881337"
DEEP_BLUE = "#0B4F6C"
TURQUOISE = "#0E8A9E"
SEA_GREEN = "#14968A"
DEEP_TEAL = "#0F766E"
AMBER = "#B45309"

# Crisp Apple-style SF Symbols inspired inline SVGs
SVG_SHIELD = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>'
SVG_LAYERS = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>'
SVG_LOCK = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="11" width="18" height="11" rx="2" ry="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/></svg>'
SVG_ACTIVITY = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>'

st.set_page_config(
    page_title="AGU Health — Diabetes Risk & Privacy Lab",
    page_icon="○",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CSS = """
<style>
:root {
  --bg: #F5F5F7;
  --surface: #FFFFFF;
  --field: #F2F2F7;
  --ink: #1D1D1F;
  --ink-2: #515154;
  --ink-3: #86868B;
  --border: rgba(0, 0, 0, 0.08);
  --field-border: #D2D2D7;
  --shadow: 0 2px 8px rgba(0, 0, 0, 0.04), 0 10px 28px rgba(0, 0, 0, 0.03);
  --burgundy: #881337;
  --deep-blue: #0B4F6C;
  --turquoise: #0E8A9E;
  --sea-green: #14968A;
  --amber: #B45309;
}

html, body, [class*="css"] {
  font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Helvetica Neue", Arial, sans-serif !important;
  -webkit-font-smoothing: antialiased;
  color: var(--ink);
}

.stApp { background: var(--bg); }

#MainMenu, footer, [data-testid="stDecoration"] { visibility: hidden; height: 0; }
header[data-testid="stHeader"] { background: rgba(245, 245, 247, 0.85); backdrop-filter: blur(12px); }

.block-container {
  padding-top: 2.2rem;
  padding-bottom: 4rem;
  max-width: 1240px;
}

/* Top Apple-style Navigation Masthead */
.nav-bar {
  display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 14px;
  background: rgba(255, 255, 255, 0.88);
  backdrop-filter: blur(16px);
  border: 1px solid var(--border);
  border-radius: 18px;
  padding: 14px 22px;
  margin-bottom: 22px;
  box-shadow: 0 1px 3px rgba(0, 0, 0, 0.03);
}
.nav-left { display: flex; align-items: center; gap: 14px; }
.nav-logo {
  width: 40px; height: 40px; border-radius: 12px;
  background: linear-gradient(145deg, #0B4F6C 0%, #0E8A9E 58%, #14968A 100%);
  color: #FFFFFF; display: flex; align-items: center; justify-content: center;
  box-shadow: 0 4px 12px rgba(14, 138, 158, 0.25);
}
.nav-title { font-size: 1.08rem; font-weight: 700; letter-spacing: -0.022em; color: var(--ink); line-height: 1.15; }
.nav-sub { font-size: 0.78rem; color: var(--ink-3); margin-top: 2px; }
.nav-right { display: flex; align-items: center; gap: 10px; }

.status-pill {
  display: inline-flex; align-items: center; gap: 7px;
  padding: 6px 13px; border-radius: 999px; font-size: 0.78rem; font-weight: 600;
}
.status-pill.ok { background: rgba(20, 150, 138, 0.11); color: #0F6A62; border: 1px solid rgba(20, 150, 138, 0.22); }
.status-pill.bad { background: rgba(136, 19, 55, 0.10); color: #881337; border: 1px solid rgba(136, 19, 55, 0.22); }
.status-pill.neutral { background: #F2F2F7; color: var(--ink-2); border: 1px solid var(--border); }
.dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; }
.dot.ok { background: #14968A; }
.dot.bad { background: #881337; }

/* Apple Health Summary Tiles */
.tile-grid {
  display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-bottom: 24px;
}
.tile {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 18px;
  padding: 18px 20px;
  box-shadow: var(--shadow);
  display: flex; align-items: flex-start; gap: 14px;
}
.tile-ico {
  width: 40px; height: 40px; border-radius: 11px; flex-shrink: 0;
  display: flex; align-items: center; justify-content: center;
}
.tile-ico.blue { background: rgba(11, 79, 108, 0.10); color: #0B4F6C; }
.tile-ico.aqua { background: rgba(20, 150, 138, 0.12); color: #0F766E; }
.tile-ico.burgundy { background: rgba(136, 19, 55, 0.10); color: #881337; }
.tile .k { font-size: 0.74rem; font-weight: 600; color: var(--ink-3); text-transform: uppercase; letter-spacing: 0.04em; }
.tile .v { font-size: 1.32rem; font-weight: 700; letter-spacing: -0.025em; color: var(--ink); margin-top: 3px; font-variant-numeric: tabular-nums; }
.tile .s { font-size: 0.78rem; color: var(--ink-2); margin-top: 2px; }

/* Apple Segmented Control Tabs */
.stTabs [data-baseweb="tab-list"] {
  display: inline-flex; gap: 3px;
  background: #E5E5EA;
  border-radius: 12px; padding: 4px;
  margin-bottom: 22px; border: none;
}
.stTabs [data-baseweb="tab"] {
  border-radius: 9px; padding: 8px 20px;
  font-size: 0.87rem; font-weight: 500;
  color: var(--ink-2); background: transparent;
  border: none !important; height: auto;
}
.stTabs [aria-selected="true"] {
  background: #FFFFFF !important;
  color: var(--ink) !important;
  font-weight: 600 !important;
  box-shadow: 0 1px 4px rgba(0, 0, 0, 0.10), 0 1px 1px rgba(0, 0, 0, 0.04) !important;
}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }

/* Make Streamlit Form & Inputs look like crisp macOS / iOS Controls! */
div[data-testid="stForm"] {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 20px;
  padding: 24px 26px;
  box-shadow: var(--shadow);
}

/* Visible Apple-style input fields (fixes white-on-white invisible inputs) */
div[data-baseweb="select"] > div {
  background-color: var(--field) !important;
  border: 1px solid var(--field-border) !important;
  border-radius: 10px !important;
  min-height: 40px !important;
}
div[data-baseweb="select"] > div:focus-within {
  border-color: var(--turquoise) !important;
  box-shadow: 0 0 0 3px rgba(14, 138, 158, 0.15) !important;
  background-color: #FFFFFF !important;
}
div[data-testid="stNumberInput"] > div {
  background-color: var(--field) !important;
  border: 1px solid var(--field-border) !important;
  border-radius: 10px !important;
}
div[data-testid="stNumberInput"] input {
  background-color: transparent !important;
}
div[data-testid="stNumberInput"] > div:focus-within {
  border-color: var(--turquoise) !important;
  box-shadow: 0 0 0 3px rgba(14, 138, 158, 0.15) !important;
  background-color: #FFFFFF !important;
}

/* Clean label spacing (prevents slider overlap) */
div[data-testid="stWidgetLabel"] p {
  font-size: 0.82rem !important;
  font-weight: 500 !important;
  color: var(--ink-2) !important;
  margin-bottom: 4px !important;
}
div[data-testid="stSlider"] { padding-top: 4px; }

/* Cards */
.acard {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 20px;
  padding: 22px 24px;
  box-shadow: var(--shadow);
  margin-bottom: 16px;
}
.acard.burgundy { border-left: 4px solid var(--burgundy); }
.acard.aqua { border-left: 4px solid var(--sea-green); }
.acard.blue { border-left: 4px solid var(--deep-blue); }
.acard.amber { border-left: 4px solid var(--amber); }

.acard .lbl {
  font-size: 0.72rem; font-weight: 600; text-transform: uppercase;
  letter-spacing: 0.06em; color: var(--ink-3);
}
.acard .val {
  font-size: 2.2rem; font-weight: 700; letter-spacing: -0.035em;
  color: var(--ink); line-height: 1.12; margin-top: 6px;
  font-variant-numeric: tabular-nums;
}
.acard .sub { font-size: 0.84rem; color: var(--ink-2); margin-top: 4px; line-height: 1.45; }

/* Tinted Apple Pills */
.pill {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 4px 11px; border-radius: 999px; font-size: 0.74rem; font-weight: 600;
}
.pill.burgundy { background: rgba(136, 19, 55, 0.10); color: #881337; }
.pill.aqua { background: rgba(20, 150, 138, 0.12); color: #0F6A62; }
.pill.blue { background: rgba(11, 79, 108, 0.10); color: #0B4F6C; }
.pill.amber { background: rgba(180, 83, 9, 0.10); color: #92400E; }

.meta-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
.meta-chip {
  font-size: 0.78rem; color: var(--ink-2); background: var(--field);
  border: 1px solid rgba(0, 0, 0, 0.05); border-radius: 8px; padding: 5px 10px;
}
.meta-chip b { color: var(--ink); font-weight: 600; }

/* Mode Guide Rows (fills right column purposefully) */
.guide-row {
  display: flex; align-items: flex-start; justify-content: space-between; gap: 12px;
  padding: 11px 0; border-bottom: 1px solid rgba(0, 0, 0, 0.06);
}
.guide-row:last-child { border-bottom: none; padding-bottom: 0; }
.guide-name { font-size: 0.85rem; font-weight: 600; color: var(--ink); }
.guide-desc { font-size: 0.78rem; color: var(--ink-2); margin-top: 2px; line-height: 1.4; }

/* Confidence Meter */
.meter-wrap { position: relative; margin: 16px 0 8px; }
.meter-track { height: 9px; border-radius: 999px; background: #E5E5EA; overflow: hidden; }
.meter-fill { height: 100%; border-radius: 999px; }
.meter-thr {
  position: absolute; top: -4px; width: 2.5px; height: 17px;
  background: var(--ink); border-radius: 2px;
}
.meter-legend {
  display: flex; justify-content: space-between; font-size: 0.73rem;
  color: var(--ink-3); margin-top: 6px; font-variant-numeric: tabular-nums;
}

/* Section Headers */
.sec-title { font-size: 1.04rem; font-weight: 700; letter-spacing: -0.018em; color: var(--ink); margin: 2px 0 12px; }
.form-group-lbl {
  font-size: 0.72rem; font-weight: 700; text-transform: uppercase;
  letter-spacing: 0.065em; color: var(--deep-blue);
  margin: 18px 0 10px; padding-bottom: 6px; border-bottom: 1px solid rgba(11, 79, 108, 0.12);
}
.form-group-lbl:first-child { margin-top: 0; }

/* Buttons — Refined Deep Ocean / Turquoise Apple Pill */
.stButton > button, .stFormSubmitButton > button {
  border-radius: 980px !important;
  font-weight: 600 !important;
  font-size: 0.88rem !important;
  padding: 0.56rem 1.4rem !important;
  transition: all 0.16s ease !important;
}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
  background: linear-gradient(135deg, #0B4F6C 0%, #0E8A9E 100%) !important;
  color: #FFFFFF !important;
  border: none !important;
  box-shadow: 0 3px 10px rgba(11, 79, 108, 0.22) !important;
}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {
  filter: brightness(1.06);
  transform: translateY(-1px);
}
.stButton > button[kind="secondary"] {
  background: #FFFFFF !important;
  color: var(--ink) !important;
  border: 1px solid #D2D2D7 !important;
}

/* Sidebar */
section[data-testid="stSidebar"] { background: #EFEFF4; border-right: 1px solid var(--border); }
.sb-card {
  background: #FFFFFF; border: 1px solid var(--border); border-radius: 14px;
  padding: 14px 16px; margin-bottom: 12px;
}
.sb-row {
  display: flex; justify-content: space-between; padding: 6px 0;
  border-bottom: 1px solid rgba(0, 0, 0, 0.05); font-size: 0.82rem;
}
.sb-row:last-child { border-bottom: none; padding-bottom: 0; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------- helpers ----------------
def html(s: str):
    st.markdown(s, unsafe_allow_html=True)


def api_health():
    try:
        r = requests.get(f"{API}/health", timeout=3)
        return r.json() if r.ok else None
    except requests.RequestException:
        return None


def api_models():
    try:
        r = requests.get(f"{API}/models", timeout=3)
        return r.json() if r.ok else {}
    except requests.RequestException:
        return {}


def predict(size, model_type, mode, features):
    r = requests.post(
        f"{API}/predict",
        timeout=15,
        json={
            "hospital_size": size,
            "model_type": model_type,
            "response_mode": mode,
            "features": features,
        },
    )
    r.raise_for_status()
    return r.json()


def predict_batch(size, model_type, mode, records):
    r = requests.post(
        f"{API}/predict_batch",
        timeout=60,
        json={
            "hospital_size": size,
            "model_type": model_type,
            "response_mode": mode,
            "records": records,
        },
    )
    r.raise_for_status()
    return r.json()


@st.cache_data
def load_split(n: int):
    base = DATA / "splits" / str(n)
    mem = pd.read_csv(base / "members.csv", encoding="utf-8-sig").assign(IsMember=1)
    non = pd.read_csv(base / "nonmembers.csv", encoding="utf-8-sig").assign(IsMember=0)
    return pd.concat([mem, non], ignore_index=True)


def patient_features(row):
    f = {k: int(row[k]) for k in FEATURES}
    f["BMI"] = float(row["BMI"])
    return f


def patient_label(row):
    return f"{row.synthetic_name} — {row.record_id} ({row.synthetic_city})"


def confidence(prob: float) -> float:
    return max(prob, 1.0 - prob)


def kpi_card(label: str, value, sub: str = "", tone: str = ""):
    html(
        f'<div class="acard {tone}">'
        f'<div class="lbl">{label}</div>'
        f'<div class="val">{value}</div>'
        f'<div class="sub">{sub}</div></div>'
    )


def risk_gauge(prob: float):
    pct = prob * 100
    bar_color = SEA_GREEN if prob < 0.4 else (AMBER if prob <= 0.7 else BURGUNDY)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "font": {"size": 38, "color": "#1D1D1F"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#D1D1D6", "tickfont": {"color": "#86868B", "size": 11}},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "#F2F2F7",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 40], "color": "rgba(20, 150, 138, 0.14)"},
                    {"range": [40, 70], "color": "rgba(180, 83, 9, 0.12)"},
                    {"range": [70, 100], "color": "rgba(136, 19, 55, 0.13)"},
                ],
                "threshold": {"line": {"color": "#1D1D1F", "width": 2}, "thickness": 0.75, "value": 50},
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        margin=dict(l=22, r=22, t=16, b=8),
        height=210,
        font=dict(family="-apple-system, BlinkMacSystemFont, Helvetica Neue, sans-serif"),
    )
    return fig


def benchmark_chart(accs: dict, size: str, thr: float):
    labels = ["Standard", "Tuned"] + [f"DP ε={m.split('_')[-1]}" for m in DP_MODELS]
    values = [accs[m] for m in MODEL_TYPES]
    # Burgundy (vulnerable) -> Warm Amber -> Deep Ocean Blue -> Turquoise -> Sea-Green across all 8 DP budgets
    colors = [
        BURGUNDY, "#B45309",
        "#0B4F6C", "#0C637E", "#0D778F", "#0E8A9E",
        "#119496", "#14968A", "#12857C", "#0F766E",
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=values,
            marker=dict(color=colors, cornerradius=8),
            text=[f"{v:.0f}%" for v in values],
            textposition="outside",
            textfont=dict(size=12, color="#1D1D1F"),
            hovertemplate="<b>%{x}</b><br>Attack Accuracy: %{y:.1f}%<extra></extra>",
            width=0.52,
            showlegend=False,
        )
    )
    fig.add_hline(
        y=50,
        line_dash="dot",
        line_color=BURGUNDY,
        line_width=1.8,
    )
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            line=dict(color=BURGUNDY, width=2, dash="dot"),
            name="50% Random Guess Baseline",
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        title=dict(
            text=f"Membership Inference Accuracy · {size.capitalize()} Hospital ({SIZES[size]:,}) · Threshold {thr:.2f}",
            font=dict(size=14, color="#1D1D1F"),
            x=0.01,
        ),
        yaxis=dict(
            title="Attack Accuracy (%)",
            range=[0, 108],
            gridcolor="#F0F0F5",
            zerolinecolor="#E5E5EA",
            tickfont=dict(color="#6E6E73"),
            title_font=dict(color="#6E6E73"),
        ),
        xaxis=dict(tickfont=dict(color="#1D1D1F", size=12), showgrid=False),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        margin=dict(l=20, r=20, t=62, b=20),
        height=395,
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(color=BURGUNDY, size=12),
            bgcolor="rgba(255,255,255,0)",
        ),
        font=dict(family="-apple-system, BlinkMacSystemFont, Helvetica Neue, sans-serif"),
    )
    return fig


def confidence_meter(score: float, thr: float, color: str):
    return (
        f'<div class="meter-wrap">'
        f'<div class="meter-track"><div class="meter-fill" style="width:{score * 100:.1f}%;background:{color};"></div></div>'
        f'<div class="meter-thr" style="left:{thr * 100:.1f}%;" title="Threshold {thr:.2f}"></div>'
        f'<div class="meter-legend"><span>0.50</span><span>Threshold {thr:.2f}</span><span>1.00</span></div>'
        f'</div>'
    )


# ---------------- sidebar (inspector) ----------------
health = api_health()
grouped = api_models() if health else {}
n_models = health["loaded_models_count"] if health else 0

with st.sidebar:
    html(
        '<div style="font-size:1rem;font-weight:700;color:#1D1D1F;margin-bottom:4px;">System Inspector</div>'
        '<div style="font-size:0.78rem;color:#6E6E73;margin-bottom:14px;">AGU Diabetes Privacy Lab</div>'
    )
    if health:
        rows = "".join(
            f'<div class="sb-row"><span>{s.capitalize()} ({SIZES[s]:,})</span>'
            f'<span style="font-weight:600;color:#0E8A9E;">{len(grouped.get(s, []))} models</span></div>'
            for s in SIZES
        )
        html(f'<div class="sb-card"><div style="font-size:0.70rem;font-weight:600;text-transform:uppercase;color:#86868B;margin-bottom:6px;">Loaded Cohorts</div>{rows}</div>')
    html(
        '<div class="sb-card">'
        '<div style="font-size:0.70rem;font-weight:600;text-transform:uppercase;color:#86868B;margin-bottom:6px;">Pipeline</div>'
        '<div style="font-size:0.80rem;color:#515154;line-height:1.65;">'
        '1. Streamlit Client<br>2. FastAPI Gateway (:8000)<br>3. CDC BRFSS 21-Feature Models<br>4. SQLite Audit Ledger</div></div>'
    )


# ---------------- top masthead ----------------
status_badge = (
    f'<span class="status-pill ok"><span class="dot ok"></span>API Online · {n_models} Models</span>'
    if health
    else '<span class="status-pill bad"><span class="dot bad"></span>API Offline</span>'
)
html(
    f'<div class="nav-bar">'
    f'<div class="nav-left">'
    f'<div class="nav-logo">{SVG_SHIELD}</div>'
    f'<div><div class="nav-title">AGU Hospital — Diabetes Risk &amp; Privacy Lab</div>'
    f'<div class="nav-sub">Clinical Risk API · Membership Inference Audit · Differential Privacy Defence</div></div>'
    f'</div>'
    f'<div class="nav-right">'
    f'<span class="status-pill neutral">CDC BRFSS 2015 · 21 Features</span>'
    f'{status_badge}'
    f'</div></div>'
    f'<div class="tile-grid">'
    f'<div class="tile"><div class="tile-ico blue">{SVG_LAYERS}</div>'
    f'<div><div class="k">Hospital Cohorts</div><div class="v">{n_models} Active Models</div>'
    f'<div class="s">Small (500) · Medium (2k) · Large (10k)</div></div></div>'
    f'<div class="tile"><div class="tile-ico aqua">{SVG_LOCK}</div>'
    f'<div><div class="k">Differential Privacy</div><div class="v">ε = 10 to 0.01</div>'
    f'<div class="s">8 privacy budgets + Normal &amp; Tuned</div></div></div>'
    f'<div class="tile"><div class="tile-ico burgundy">{SVG_ACTIVITY}</div>'
    f'<div><div class="k">Audit Telemetry</div><div class="v">SQLite Live</div>'
    f'<div class="s">Full probability, rounded &amp; label-only</div></div></div>'
    f'</div>'
)

if not health:
    st.error("FastAPI backend is unreachable at http://localhost:8000. Start it with `uvicorn backend.main:app --reload`.")
    st.stop()

tab1, tab2, tab3 = st.tabs([
    "Clinical Risk Calculator",
    "Membership Inference Audit",
    "API Audit Logs",
])


# ---------------- Tab 1: Clinical Risk Calculator ----------------
with tab1:
    left, right = st.columns([1.45, 1], gap="large")
    with left:
        with st.form("risk_form"):
            vals = {}
            html('<div class="form-group-lbl">Demographics &amp; Body Composition</div>')
            d1, d2, d3 = st.columns(3)
            vals["Sex"] = d1.selectbox("Sex", [0, 1], index=DEFAULTS["Sex"], format_func=lambda v: "Female" if v == 0 else "Male")
            vals["Age"] = d2.selectbox("Age Group [years]", list(AGE_CODES), index=DEFAULTS["Age"] - 1, format_func=lambda v: AGE_CODES[v])
            vals["BMI"] = d3.number_input("BMI [kg/m²]", 10.0, 100.0, DEFAULTS["BMI"], step=0.5, help="Clipped to [0, 100] by project policy")

            d4, d5 = st.columns(2)
            vals["Education"] = d4.selectbox("Education Level", list(EDU_CODES), index=DEFAULTS["Education"] - 1, format_func=lambda v: EDU_CODES[v])
            vals["Income"] = d5.selectbox("Household Income [USD/yr]", list(INCOME_CODES), index=DEFAULTS["Income"] - 1, format_func=lambda v: INCOME_CODES[v])

            html('<div class="form-group-lbl">Self-Reported Health</div>')
            vals["GenHlth"] = st.selectbox("General Health Rating", list(GENHLTH_CODES), index=DEFAULTS["GenHlth"] - 1, format_func=lambda v: f"{v} — {GENHLTH_CODES[v]}")
            h1, h2 = st.columns(2)
            vals["MentHlth"] = h1.slider("Mental Health (bad days / 30)", 0, 30, DEFAULTS["MentHlth"])
            vals["PhysHlth"] = h2.slider("Physical Health (bad days / 30)", 0, 30, DEFAULTS["PhysHlth"])

            html('<div class="form-group-lbl">Clinical &amp; Lifestyle Indicators</div>')
            gcols = st.columns(len(BINARY_GROUPS))
            for col, (group, items) in zip(gcols, BINARY_GROUPS.items()):
                with col:
                    st.caption(group)
                    for k, label in items.items():
                        vals[k] = int(st.checkbox(label, value=bool(DEFAULTS[k]), key=f"f_{k}"))

            html('<div class="form-group-lbl">API &amp; Model Configuration</div>')
            s1, s2, s3 = st.columns(3)
            size = s1.selectbox("Hospital Cohort", list(SIZES), format_func=lambda s: f"{s.capitalize()} ({SIZES[s]:,})")
            mtype = s2.selectbox("Model Variant", MODEL_TYPES)
            mode = s3.selectbox("Response Mode", MODES)

            go_btn = st.form_submit_button("Calculate Clinical Risk", type="primary", width="stretch")
            vals = {k: vals[k] for k in FEATURES}

    with right:
        if go_btn:
            try:
                res = predict(size, mtype, mode, vals)
                pos = res["prediction"] == 1
                p = res["probability"]
                tone = "burgundy" if pos else "aqua"
                verdict = "Elevated Diabetes Risk" if pos else "Low Diabetes Risk"
                pill_cls = "burgundy" if pos else "aqua"
                pill_txt = "Positive · Class 1" if pos else "Negative · Class 0"

                html(
                    f'<div class="acard {tone}">'
                    f'<div class="lbl">Risk Assessment Output</div>'
                    f'<div style="display:flex;justify-content:space-between;align-items:center;margin-top:8px;flex-wrap:wrap;gap:8px;">'
                    f'<span style="font-size:1.3rem;font-weight:700;letter-spacing:-0.02em;color:#1D1D1F;">{verdict}</span>'
                    f'<span class="pill {pill_cls}">{pill_txt}</span></div>'
                    f'<div class="meta-row">'
                    f'<span class="meta-chip">Cohort <b>{size}</b></span>'
                    f'<span class="meta-chip">Model <b>{mtype}</b></span>'
                    f'<span class="meta-chip">Mode <b>{mode}</b></span>'
                    f'</div></div>'
                )

                if p is not None:
                    st.plotly_chart(risk_gauge(p), width="stretch", config={"displayModeBar": False})
                elif res["risk_label"]:
                    t = "aqua" if "Low" in res["risk_label"] else ("amber" if "Moderate" in res["risk_label"] else "burgundy")
                    kpi_card("Rounded Risk Tier", res["risk_label"], "Exact probability withheld by API mode", t)
                else:
                    kpi_card("Label-Only Response", "Probability Hidden", "Binary class returned without confidence score", "blue")

                with st.expander("API JSON Response", expanded=True):
                    st.code(json.dumps(res, indent=2), language="json")
            except requests.RequestException as e:
                st.error(f"API request failed: {e}")
        else:
            html(
                '<div class="acard blue">'
                '<div class="lbl">Clinical Inference Panel</div>'
                '<div style="font-size:1.08rem;font-weight:700;color:#1D1D1F;margin-top:6px;">Ready to evaluate patient risk</div>'
                '<div class="sub">Adjust the 21 CDC health indicators on the left and press '
                '<b>Calculate Clinical Risk</b>. Every query is routed to FastAPI and recorded in SQLite.</div>'
                '</div>'
                '<div class="acard">'
                '<div class="lbl" style="margin-bottom:8px;">Response Modes &amp; Privacy Exposure</div>'
                '<div class="guide-row"><div><div class="guide-name">full_probability</div>'
                '<div class="guide-desc">Returns exact P(diabetes) to 4 decimals. Highest utility, highest membership leakage on overfit models.</div></div>'
                '<span class="pill burgundy">High Exposure</span></div>'
                '<div class="guide-row"><div><div class="guide-name">rounded_risk</div>'
                '<div class="guide-desc">Buckets probability into Low / Moderate / High Risk tiers. Reduces precision but does not guarantee privacy.</div></div>'
                '<span class="pill amber">Heuristic</span></div>'
                '<div class="guide-row"><div><div class="guide-name">label_only</div>'
                '<div class="guide-desc">Returns only binary 0/1 class prediction. Still vulnerable to boundary &amp; shadow attacks without DP.</div></div>'
                '<span class="pill aqua">Minimal Output</span></div>'
                '</div>'
                '<div class="acard">'
                '<div class="lbl" style="margin-bottom:6px;">Differential Privacy Guarantee</div>'
                '<div class="sub">Every DP model (<b>ε = 10 down to 0.01</b>) bounds how much any single patient record can '
                'shift output probabilities, pushing Membership Inference Attacks down to random guessing. '
                'Smaller ε gives a stronger guarantee but lowers accuracy.</div>'
                '</div>'
            )


# ---------------- Tab 2: Membership Inference Audit ----------------
with tab2:
    html('<div class="sec-title">Single Patient Membership Audit</div>')

    a1, a2, a3 = st.columns(3)
    size = a1.selectbox("Hospital Cohort", list(SIZES), key="atk_size", format_func=lambda s: f"{s.capitalize()} ({SIZES[s]:,} members)")
    thr = a2.slider("Confidence Threshold", 0.50, 0.99, 0.80, 0.01)
    dp_model = a3.selectbox("DP Model to Compare", DP_MODELS, index=3)

    df = load_split(SIZES[size])
    pool = pd.concat([
        df[df.IsMember == 1].sample(DEMO_POOL, random_state=7),
        df[df.IsMember == 0].sample(DEMO_POOL, random_state=7),
    ]).sample(frac=1, random_state=7)
    labels = {i: patient_label(r) for i, r in pool.iterrows()}

    pcol, tcol = st.columns([3, 1], vertical_alignment="bottom")
    choice = pcol.selectbox("Target Patient (Synthetic Identity)", list(pool.index), format_func=lambda i: labels[i])
    reveal = tcol.toggle("Reveal Ground Truth", value=False)
    row = df.loc[choice]

    gt_html = ""
    if reveal:
        is_m = bool(row.IsMember)
        gt_html = (
            f'<span class="pill {"burgundy" if is_m else "aqua"}">'
            f'Ground Truth: {"Training Member" if is_m else "Non-Member"}</span>'
        )

    html(
        f'<div class="acard">'
        f'<div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px;">'
        f'<div><div class="lbl">Patient Dossier</div>'
        f'<div style="font-size:1.12rem;font-weight:700;letter-spacing:-0.015em;color:#1D1D1F;margin-top:3px;">{row.synthetic_name} '
        f'<span style="font-size:0.84rem;font-weight:500;color:#6E6E73;">· {row.record_id}</span></div></div>'
        f'{gt_html}</div>'
        f'<div class="meta-row">'
        f'<span class="meta-chip">Age <b>{AGE_CODES[int(row.Age)]}</b></span>'
        f'<span class="meta-chip">Sex <b>{"Male" if row.Sex == 1 else "Female"}</b></span>'
        f'<span class="meta-chip">BMI <b>{row.BMI:g}</b></span>'
        f'<span class="meta-chip">Health <b>{GENHLTH_CODES[int(row.GenHlth)]}</b></span>'
        f'<span class="meta-chip">High BP <b>{"Yes" if row.HighBP else "No"}</b></span>'
        f'<span class="meta-chip">High Chol <b>{"Yes" if row.HighChol else "No"}</b></span>'
        f'<span class="meta-chip">City <b>{row.synthetic_city}</b></span>'
        f'</div></div>'
    )

    if st.button("Launch Audit Attack", type="primary"):
        try:
            feats = patient_features(row)
            p_std = predict(size, "normal", "full_probability", feats)["probability"]
            p_dp = predict(size, dp_model, "full_probability", feats)["probability"]
            cs, cd = confidence(p_std), confidence(p_dp)

            L, R = st.columns(2, gap="large")
            with L:
                leak = cs >= thr
                pill = '<span class="pill burgundy">Member — Privacy Leaked</span>' if leak else '<span class="pill amber">Below Threshold</span>'
                html(
                    f'<div class="acard {"burgundy" if leak else "amber"}">'
                    f'<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">'
                    f'<div class="lbl">Standard Model · {size}_normal</div>{pill}</div>'
                    f'<div class="val">{cs:.3f}</div>'
                    f'<div class="sub">Max class confidence · P(diabetes) = {p_std:.4f}</div>'
                    f'{confidence_meter(cs, thr, BURGUNDY if leak else AMBER)}'
                    f'</div>'
                )
            with R:
                leak = cd >= thr
                pill = '<span class="pill burgundy">Member — Privacy Leaked</span>' if leak else '<span class="pill aqua">Uncertain — Protected</span>'
                html(
                    f'<div class="acard {"burgundy" if leak else "aqua"}">'
                    f'<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">'
                    f'<div class="lbl">DP Protected · {size}_{dp_model}</div>{pill}</div>'
                    f'<div class="val">{cd:.3f}</div>'
                    f'<div class="sub">Max class confidence · P(diabetes) = {p_dp:.4f}</div>'
                    f'{confidence_meter(cd, thr, BURGUNDY if leak else SEA_GREEN)}'
                    f'</div>'
                )
        except requests.RequestException as e:
            st.error(f"API error: {e}")

    st.divider()
    html('<div class="sec-title">500-Patient Batch Benchmark</div>')
    st.caption(
        "Evaluates 250 training members and 250 held-out non-members across Standard, Tuned, and all 8 DP budgets "
        "(ε = 10.0 down to 0.01). 50% accuracy corresponds to random guessing."
    )
    if st.button("Run 500-Patient Benchmark", type="primary"):
        mem = df[df.IsMember == 1].sample(250, random_state=1)
        non = df[df.IsMember == 0].sample(250, random_state=1)
        test = pd.concat([mem.assign(truth=1), non.assign(truth=0)])
        records = [patient_features(r) for _, r in test.iterrows()]
        truths = [bool(t) for t in test["truth"]]
        accs = {}
        prog = st.progress(0.0, text="Querying models...")
        try:
            for k, mt in enumerate(MODEL_TYPES):
                probs = predict_batch(size, mt, "full_probability", records)["probabilities"]
                correct = sum(int((confidence(p) >= thr) == t) for p, t in zip(probs, truths))
                accs[mt] = 100.0 * correct / len(truths)
                prog.progress((k + 1) / len(MODEL_TYPES), text=f"Evaluated {size}_{mt}")
            prog.empty()

            best_dp_model = min(DP_MODELS, key=lambda m: accs[m])
            best_dp = accs[best_dp_model]
            gain = accs["normal"] - best_dp

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                kpi_card("Standard Model", f"{accs['normal']:.1f}%", "Unprotected baseline", "burgundy" if accs["normal"] > 55 else "")
            with k2:
                kpi_card("Tuned Model", f"{accs['tuned']:.1f}%", "Regularized depth", "amber")
            with k3:
                kpi_card("Best DP Model", f"{best_dp:.1f}%", best_dp_model, "aqua")
            with k4:
                kpi_card("Leakage Reduction", f"{gain:+.1f} pp", "vs. Standard model", "aqua" if gain > 0 else "")

            st.plotly_chart(benchmark_chart(accs, size, thr), width="stretch", config={"displayModeBar": False})
        except requests.RequestException as e:
            st.error(f"API error: {e}")


# ---------------- Tab 3: API Audit Logs ----------------
with tab3:
    hcol, bcol = st.columns([5, 1], vertical_alignment="center")
    with hcol:
        html('<div class="sec-title" style="margin:0;">SQLite Query Ledger</div>')
    with bcol:
        st.button("Refresh Logs", width="stretch")

    try:
        raw_logs = requests.get(f"{API}/logs", params={"limit": 500}, timeout=5).json()
        logs = pd.DataFrame(raw_logs)
    except requests.RequestException as e:
        logs = pd.DataFrame()
        st.error(f"API error: {e}")

    if logs.empty:
        html(
            '<div class="acard" style="text-align:center;padding:34px;">'
            '<div style="font-weight:600;color:#1D1D1F;">No queries logged yet</div>'
            '<div class="sub">Run a calculation or membership audit to record entries in SQLite.</div></div>'
        )
    else:
        full = logs.dropna(subset=["probability"])
        avg_conf = full.probability.apply(confidence).mean() if not full.empty else None
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            kpi_card("Total Queries", f"{len(logs):,}", "Latest 500 entries", "blue")
        with k2:
            kpi_card("Avg Confidence", f"{avg_conf:.3f}" if avg_conf is not None else "—", "full_probability calls", "aqua")
        with k3:
            kpi_card("Positive Rate", f"{100 * logs.prediction.mean():.1f}%", "Class 1 predictions", "burgundy")
        with k4:
            kpi_card("Models Queried", logs.model_type.nunique(), "Distinct variants", "")

        f1, f2, f3 = st.columns(3)
        sel_size = f1.multiselect("Cohort", sorted(logs.hospital_size.unique()))
        sel_model = f2.multiselect("Model", sorted(logs.model_type.unique()))
        sel_mode = f3.multiselect("Response Mode", sorted(logs.response_mode.unique()))

        view = logs.copy()
        if sel_size:
            view = view[view.hospital_size.isin(sel_size)]
        if sel_model:
            view = view[view.model_type.isin(sel_model)]
        if sel_mode:
            view = view[view.response_mode.isin(sel_mode)]

        st.dataframe(
            view,
            width="stretch",
            hide_index=True,
            column_config={
                "id": st.column_config.NumberColumn("ID", width="small"),
                "timestamp": st.column_config.TextColumn("Timestamp"),
                "hospital_size": st.column_config.TextColumn("Cohort"),
                "model_type": st.column_config.TextColumn("Model"),
                "response_mode": st.column_config.TextColumn("Mode"),
                "prediction": st.column_config.NumberColumn("Pred", width="small"),
                "probability": st.column_config.ProgressColumn("P(Diabetes)", min_value=0.0, max_value=1.0, format="%.4f"),
                "response_label": st.column_config.TextColumn("Risk Tier"),
                "input_json": st.column_config.TextColumn("Input JSON", width="medium"),
            },
        )
