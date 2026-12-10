import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st

API = "http://localhost:8000"
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
# Exact model input order (data/model_schema.json -> feature_columns)
FEATURES = ["HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke", "HeartDiseaseorAttack",
            "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost",
            "GenHlth", "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income"]
# Hospital size -> number of training members (data/splits/<n>/members.csv)
SIZES = {"small": 500, "medium": 2000, "large": 10000}
DEMO_POOL = 150  # members + 150 non-members shown in the patient picker

AGE_CODES = {1: "18-24", 2: "25-29", 3: "30-34", 4: "35-39", 5: "40-44", 6: "45-49", 7: "50-54",
             8: "55-59", 9: "60-64", 10: "65-69", 11: "70-74", 12: "75-79", 13: "80+"}
GENHLTH_CODES = {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"}
EDU_CODES = {1: "Never attended / kindergarten", 2: "Grades 1-8", 3: "Grades 9-11",
             4: "Grade 12 / GED", 5: "College 1-3 years", 6: "College 4+ years"}
INCOME_CODES = {1: "< $10k", 2: "$10k-15k", 3: "$15k-20k", 4: "$20k-25k", 5: "$25k-35k",
                6: "$35k-50k", 7: "$50k-75k", 8: "≥ $75k"}
BINARY_GROUPS = {
    "Cardiometabolic history": {
        "HighBP": "High blood pressure", "HighChol": "High cholesterol",
        "CholCheck": "Cholesterol check in past 5 years", "Stroke": "Ever had a stroke",
        "HeartDiseaseorAttack": "Coronary heart disease / MI"},
    "Lifestyle": {
        "Smoker": "Smoked ≥ 100 cigarettes in life", "PhysActivity": "Physical activity in past 30 days",
        "Fruits": "Fruit ≥ 1 per day", "Veggies": "Vegetables ≥ 1 per day",
        "HvyAlcoholConsump": "Heavy alcohol consumption"},
    "Access to care & mobility": {
        "AnyHealthcare": "Has any health coverage", "NoDocbcCost": "Skipped doctor due to cost",
        "DiffWalk": "Difficulty walking / climbing stairs"},
}
DEFAULTS = dict(HighBP=1, HighChol=0, CholCheck=1, BMI=28.0, Smoker=0, Stroke=0, HeartDiseaseorAttack=0,
                PhysActivity=1, Fruits=1, Veggies=1, HvyAlcoholConsump=0, AnyHealthcare=1, NoDocbcCost=0,
                GenHlth=3, MentHlth=2, PhysHlth=3, DiffWalk=0, Sex=0, Age=8, Education=5, Income=6)
DP_MODELS = ["dp_eps_10.0", "dp_eps_5.0", "dp_eps_2.0", "dp_eps_1.0", "dp_eps_0.5"]
MODEL_TYPES = ["normal", "tuned"] + DP_MODELS
MODES = ["full_probability", "rounded_risk", "label_only"]

st.set_page_config(page_title="AGU Hospital — Diabetes Risk API & Privacy Audit Lab",
                   page_icon="🏥", layout="wide")

CSS = """
<style>
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {visibility: hidden; height: 0;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1250px;}
.hero {background: linear-gradient(135deg, #0C4A6E 0%, #0EA5E9 60%, #38BDF8 100%);
  border-radius: 20px; padding: 28px 34px; color: #fff; box-shadow: 0 10px 30px rgba(14,165,233,.25);}
.hero h1 {margin: 0; font-size: 1.9rem; font-weight: 800; letter-spacing: -.02em; color: #fff;}
.hero p {margin: 6px 0 0; opacity: .9; font-size: 1rem;}
.mini-grid {display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin: 16px 0 8px;}
.mini {border: 1px solid rgba(128,128,128,.25); background: rgba(128,128,128,.07);
  border-radius: 16px; padding: 14px 18px; box-shadow: 0 1px 3px rgba(0,0,0,.08);}
.mini .t {font-size: .75rem; text-transform: uppercase; letter-spacing: .06em; opacity: .65;}
.mini .v {font-size: 1.15rem; font-weight: 700; margin-top: 2px;}
.mini .s {font-size: .8rem; opacity: .7;}
.card {border: 1px solid rgba(128,128,128,.25); background: rgba(128,128,128,.06);
  border-radius: 16px; padding: 18px 22px; box-shadow: 0 2px 8px rgba(0,0,0,.08); margin-bottom: 12px;}
.card.red {border-color: rgba(239,68,68,.55); background: rgba(239,68,68,.07);}
.card.green {border-color: rgba(34,197,94,.55); background: rgba(34,197,94,.07);}
.card .label {font-size: .75rem; text-transform: uppercase; letter-spacing: .06em; opacity: .65;}
.card .value {font-size: 2.2rem; font-weight: 800; line-height: 1.15;}
.card .sub {font-size: .85rem; opacity: .7;}
.badge {display: inline-block; padding: 5px 12px; border-radius: 999px; font-size: .78rem;
  font-weight: 700; letter-spacing: .03em;}
.badge.red {background: #EF4444; color: #fff;} .badge.green {background: #16A34A; color: #fff;}
.badge.amber {background: #F59E0B; color: #fff;} .badge.sky {background: #0EA5E9; color: #fff;}
.bar {height: 12px; border-radius: 999px; background: rgba(128,128,128,.25); overflow: hidden; margin-top: 10px;}
.bar > div {height: 100%; border-radius: 999px;}
.pulse {display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 8px;}
.pulse.ok {background: #22C55E; animation: pulse-g 1.6s infinite;}
.pulse.bad {background: #EF4444; animation: pulse-r 1.6s infinite;}
@keyframes pulse-g {0% {box-shadow: 0 0 0 0 rgba(34,197,94,.7);} 70% {box-shadow: 0 0 0 10px rgba(34,197,94,0);} 100% {box-shadow: 0 0 0 0 rgba(34,197,94,0);}}
@keyframes pulse-r {0% {box-shadow: 0 0 0 0 rgba(239,68,68,.7);} 70% {box-shadow: 0 0 0 10px rgba(239,68,68,0);} 100% {box-shadow: 0 0 0 0 rgba(239,68,68,0);}}
.stButton > button {border-radius: 12px; font-weight: 600; padding: .55rem 1.2rem;}
.stTabs [data-baseweb="tab"] {font-weight: 600; padding: 10px 18px;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------- helpers ----------------
def html(s):
    st.markdown(s, unsafe_allow_html=True)


def api_health():
    try:
        r = requests.get(f"{API}/health", timeout=3)
        return r.json() if r.ok else None
    except requests.RequestException:
        return None


def predict(size, model_type, mode, features):
    r = requests.post(f"{API}/predict", timeout=15, json={
        "hospital_size": size, "model_type": model_type,
        "response_mode": mode, "features": features})
    r.raise_for_status()
    return r.json()


@st.cache_data
def load_split(n):
    """Role 1's disjoint member/non-member files for one hospital size, with ground truth."""
    base = DATA / "splits" / str(n)
    mem = pd.read_csv(base / "members.csv", encoding="utf-8-sig").assign(IsMember=1)
    non = pd.read_csv(base / "nonmembers.csv", encoding="utf-8-sig").assign(IsMember=0)
    return pd.concat([mem, non], ignore_index=True)


def patient_features(row):
    f = {k: int(row[k]) for k in FEATURES}
    f["BMI"] = float(row["BMI"])
    return f


def patient_label(row):
    return f"{row.synthetic_name} — {row.synthetic_id[:12]} ({row.record_id})"


def confidence(prob):
    return max(prob, 1 - prob)


def card(label, value, sub="", tone=""):
    html(f'<div class="card {tone}"><div class="label">{label}</div>'
         f'<div class="value">{value}</div><div class="sub">{sub}</div></div>')


def prob_bar(p, color="#0EA5E9"):
    return f'<div class="bar"><div style="width:{p * 100:.1f}%;background:{color}"></div></div>'


# ---------------- sidebar ----------------
health = api_health()
with st.sidebar:
    st.markdown("### 🏥 AGU Hospital")
    st.caption("Privacy Audit Lab")
    if health:
        html('<div class="card"><div class="label">API Health Status</div>'
             '<div style="font-weight:700;margin-top:6px"><span class="pulse ok"></span>Online</div></div>')
        card("Loaded Models", health["loaded_models_count"], "from models/*.joblib")
    else:
        html('<div class="card red"><div class="label">API Health Status</div>'
             '<div style="font-weight:700;margin-top:6px"><span class="pulse bad"></span>Offline</div>'
             '<div class="sub">Run <code>uvicorn backend.main:app --reload</code></div></div>')
    html('<div class="card"><div class="label">System Architecture</div>'
         '<div class="sub" style="margin-top:6px">Streamlit UI → FastAPI → scikit-learn models<br>'
         'Every query is written to a SQLite audit log.<br>Models: 3 sizes × (normal, tuned, 5 DP ε).</div></div>')

# ---------------- hero ----------------
n_models = health["loaded_models_count"] if health else 0
html(f"""
<div class="hero"><h1>AGU Hospital — Diabetes Risk API &amp; Privacy Audit Lab</h1>
<p>Prediction service, live membership inference attacks and differential privacy defences in one dashboard.</p></div>
<div class="mini-grid">
<div class="mini"><div class="t">Active Models</div><div class="v">{n_models} loaded</div><div class="s">CDC BRFSS 2015 · 21 features · 500 / 2k / 10k members</div></div>
<div class="mini"><div class="t">Differential Privacy Engine</div><div class="v">ε = 10 · 5 · 2 · 1 · 0.5</div><div class="s">5 privacy budgets per hospital</div></div>
<div class="mini"><div class="t">Audit Logging</div><div class="v">SQLite · every query</div><div class="s">live view in the Logs tab</div></div>
</div>
""")

if not health:
    st.error("The API is unreachable. Start the backend and reload this page.")
    st.stop()

tab1, tab2, tab3 = st.tabs(["🏥 Clinical Risk Calculator",
                            "🕵️ Live Membership Inference Audit",
                            "📜 API Audit Logs (SQLite)"])

# ---------------- Tab 1 ----------------
with tab1:
    left, right = st.columns([3, 2], gap="large")
    with left:
        with st.form("risk_form"):
            vals = {}
            st.markdown("**Demographics & body measures**")
            d1, d2, d3 = st.columns(3)
            vals["Sex"] = d1.selectbox("Sex", [0, 1], index=DEFAULTS["Sex"],
                                       format_func=lambda v: "Female" if v == 0 else "Male")
            vals["Age"] = d2.selectbox("Age group [years]", list(AGE_CODES), index=DEFAULTS["Age"] - 1,
                                       format_func=lambda v: AGE_CODES[v])
            vals["BMI"] = d3.number_input("BMI [kg/m²]", 10.0, 100.0, DEFAULTS["BMI"], step=0.5,
                                          help="Body mass index (clipped to [0, 100] by project policy)")
            d4, d5 = st.columns(2)
            vals["Education"] = d4.selectbox("Education", list(EDU_CODES), index=DEFAULTS["Education"] - 1,
                                             format_func=lambda v: EDU_CODES[v])
            vals["Income"] = d5.selectbox("Household income [USD / year]", list(INCOME_CODES),
                                          index=DEFAULTS["Income"] - 1, format_func=lambda v: INCOME_CODES[v])

            st.markdown("**Self-reported health status**")
            h1, h2, h3 = st.columns(3)
            vals["GenHlth"] = h1.selectbox("General health", list(GENHLTH_CODES), index=DEFAULTS["GenHlth"] - 1,
                                           format_func=lambda v: f"{v} — {GENHLTH_CODES[v]}")
            vals["MentHlth"] = h2.slider("Poor mental health [days / 30]", 0, 30, DEFAULTS["MentHlth"])
            vals["PhysHlth"] = h3.slider("Poor physical health [days / 30]", 0, 30, DEFAULTS["PhysHlth"])

            gcols = st.columns(len(BINARY_GROUPS))
            for col, (group, items) in zip(gcols, BINARY_GROUPS.items()):
                with col:
                    st.markdown(f"**{group}**")
                    for k, label in items.items():
                        vals[k] = int(st.checkbox(label, value=bool(DEFAULTS[k]), key=f"f_{k}"))

            st.markdown("**Query settings**")
            s1, s2, s3 = st.columns(3)
            size = s1.selectbox("Hospital size", list(SIZES),
                                format_func=lambda s: f"{s} ({SIZES[s]:,} patients)")
            mtype = s2.selectbox("Model type", MODEL_TYPES)
            mode = s3.selectbox("Response mode", MODES)
            go = st.form_submit_button("Calculate Risk", type="primary")
            vals = {k: vals[k] for k in FEATURES}  # keep schema order in the JSON preview
    with right:
        if go:
            try:
                res = predict(size, mtype, mode, vals)
                pos = res["prediction"] == 1
                tone = "red" if pos else "green"
                p = res["probability"]
                title = "Diabetes risk indicated" if pos else "Low diabetes risk"
                sub = f"{size}_{mtype} · mode: {mode}"
                color = "#EF4444" if pos else "#16A34A"
                bar = prob_bar(p, color) if p is not None else ""
                ptxt = f"{p * 100:.1f}%" if p is not None else (res["risk_label"] or "Hidden")
                html(f'<div class="card {tone}"><div class="label">Risk Assessment</div>'
                     f'<div class="value">{ptxt}</div><div class="sub">{title}</div>{bar}'
                     f'<div class="sub" style="margin-top:8px">{sub}</div>'
                     f'<div style="margin-top:10px"><span class="badge {"red" if pos else "green"}">'
                     f'{"POSITIVE" if pos else "NEGATIVE"}</span> '
                     f'<span class="badge sky">{res["risk_label"] or mode}</span></div></div>')
                st.caption("API response")
                st.code(json.dumps(res, indent=2), language="json")
            except requests.RequestException as e:
                st.error(f"API error: {e}")
        else:
            html('<div class="card"><div class="label">Risk Assessment</div>'
                 '<div class="sub">Enter clinical values and press <b>Calculate Risk</b>.</div></div>')

# ---------------- Tab 2 ----------------
with tab2:
    st.markdown("#### A · Single Patient Re-identification / Membership Audit")
    a1, a2, a3 = st.columns(3)
    size = a1.selectbox("Hospital size", list(SIZES), key="atk_size",
                        format_func=lambda s: f"{s} ({SIZES[s]:,} training patients)")
    thr = a2.slider("Confidence Threshold", 0.50, 1.00, 0.80, 0.01)
    dp_model = a3.selectbox("DP model to compare", DP_MODELS, index=3)

    df = load_split(SIZES[size])
    # Picker shows a balanced, shuffled demo pool (synthetic Faker identities only)
    pool = pd.concat([df[df.IsMember == 1].sample(DEMO_POOL, random_state=7),
                      df[df.IsMember == 0].sample(DEMO_POOL, random_state=7)]).sample(frac=1, random_state=7)
    labels = {i: patient_label(r) for i, r in pool.iterrows()}
    choice = st.selectbox("Patient (synthetic name — synthetic ID)", list(pool.index),
                          format_func=lambda i: labels[i])
    row = df.loc[choice]
    st.caption(f"Age {AGE_CODES[int(row.Age)]} · {'Male' if row.Sex == 1 else 'Female'} · BMI {row.BMI:g} · "
               f"General health: {GENHLTH_CODES[int(row.GenHlth)]} · High BP: {'yes' if row.HighBP else 'no'} · "
               f"{row.synthetic_city}")
    reveal = st.toggle("Reveal Ground Truth")
    if reveal:
        is_m = bool(row.IsMember)
        html(f'<span class="badge {"red" if is_m else "green"}">Ground truth: '
             f'{"TRAINING MEMBER" if is_m else "NOT A MEMBER"}</span>')

    if st.button("Launch Audit Attack", type="primary"):
        try:
            feats = patient_features(row)
            p_std = predict(size, "normal", "full_probability", feats)["probability"]
            p_dp = predict(size, dp_model, "full_probability", feats)["probability"]
            cs, cd = confidence(p_std), confidence(p_dp)
            L, R = st.columns(2, gap="large")
            with L:
                leak = cs >= thr
                badge = '<span class="badge red">MEMBER — PRIVACY LEAKED</span>' if leak \
                    else '<span class="badge amber">NOT A MEMBER</span>'
                html(f'<div class="card {"red" if leak else ""}"><div class="label">Vulnerable Standard Model</div>'
                     f'<div class="value">{cs:.3f}</div><div class="sub">Attack confidence (threshold {thr:.2f})</div>'
                     f'{prob_bar(cs, "#EF4444")}<div style="margin-top:12px">{badge}</div></div>')
            with R:
                leak = cd >= thr
                badge = '<span class="badge red">MEMBER — PRIVACY LEAKED</span>' if leak \
                    else '<span class="badge green">UNCERTAIN — PROTECTED</span>'
                html(f'<div class="card {"red" if leak else "green"}"><div class="label">DP Protected Model ({dp_model})</div>'
                     f'<div class="value">{cd:.3f}</div><div class="sub">Attack confidence (threshold {thr:.2f})</div>'
                     f'{prob_bar(cd, "#16A34A")}<div style="margin-top:12px">{badge}</div></div>')
        except requests.RequestException as e:
            st.error(f"API error: {e}")

    st.divider()
    st.markdown("#### B · Batch Attack Benchmark (50 Patients)")
    st.caption("25 true members + 25 non-members are queried against every model; "
               "the attacker predicts 'member' when confidence ≥ threshold.")
    if st.button("Run 50-Patient Benchmark"):
        mem = df[df.IsMember == 1].sample(25, random_state=1)
        non = df[df.IsMember == 0].sample(25, random_state=1)
        test = pd.concat([mem.assign(truth=1), non.assign(truth=0)])
        accs = {}
        bar = st.progress(0.0, text="Querying models...")
        try:
            for k, mt in enumerate(MODEL_TYPES):
                correct = 0
                for _, r in test.iterrows():
                    p = predict(size, mt, "full_probability", patient_features(r))["probability"]
                    correct += int((confidence(p) >= thr) == bool(r.truth))
                accs[mt] = 100 * correct / len(test)
                bar.progress((k + 1) / len(MODEL_TYPES), text=f"Finished {mt}")
            bar.empty()
            best_dp = min(accs[m] for m in DP_MODELS)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Standard model", f"{accs['normal']:.0f}%")
            m2.metric("Tuned model", f"{accs['tuned']:.0f}%")
            m3.metric("Best DP (lowest attack)", f"{best_dp:.0f}%")
            m4.metric("Leakage reduction", f"{accs['normal'] - best_dp:+.0f} pp")

            bg, fg = "#0F172A", "#E2E8F0"
            fig, ax = plt.subplots(figsize=(10, 4.8), dpi=200)
            fig.patch.set_facecolor(bg)
            ax.set_facecolor(bg)
            names_x = ["Standard", "Tuned"] + [f"DP ε={m.split('_')[-1]}" for m in DP_MODELS]
            colors = ["#EF4444", "#F59E0B"] + ["#0EA5E9"] * len(DP_MODELS)
            bars = ax.bar(names_x, list(accs.values()), color=colors, width=0.62)
            for b, v in zip(bars, accs.values()):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}%", ha="center",
                        color=fg, fontsize=10, fontweight="bold")
            ax.axhline(50, color="#F43F5E", linestyle="--", linewidth=1.6, label="50% Random Guess Baseline")
            ax.set_ylim(0, 105)
            ax.set_ylabel("Attack accuracy (%)", color=fg)
            ax.set_title(f"Membership Inference Attack Accuracy — {size} hospital, threshold {thr:.2f}",
                         color=fg, fontsize=12, fontweight="bold", pad=12)
            ax.tick_params(colors=fg)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color("#475569")
            ax.grid(axis="y", color="#334155", alpha=.5)
            ax.set_axisbelow(True)
            ax.legend(facecolor=bg, edgecolor="#475569", labelcolor=fg)
            st.pyplot(fig)
        except requests.RequestException as e:
            st.error(f"API error: {e}")

# ---------------- Tab 3 ----------------
with tab3:
    st.button("Refresh Logs")
    try:
        logs = pd.DataFrame(requests.get(f"{API}/logs", params={"limit": 500}, timeout=5).json())
    except requests.RequestException as e:
        logs = pd.DataFrame()
        st.error(f"API error: {e}")

    if logs.empty:
        st.info("No queries logged yet.")
    else:
        full = logs.dropna(subset=["probability"])
        avg_conf = (full.probability.apply(confidence).mean()) if not full.empty else None
        k1, k2, k3 = st.columns(3)
        with k1:
            card("Total Queries", len(logs), "last 500 shown")
        with k2:
            card("Avg Confidence Score", f"{avg_conf:.3f}" if avg_conf is not None else "n/a",
                 "full_probability queries")
        with k3:
            card("Positive Predictions", f"{100 * logs.prediction.mean():.0f}%", "share of class 1")

        f1, f2, f3 = st.columns(3)
        sel_size = f1.multiselect("Hospital size", sorted(logs.hospital_size.unique()))
        sel_model = f2.multiselect("Model type", sorted(logs.model_type.unique()))
        sel_mode = f3.multiselect("Response mode", sorted(logs.response_mode.unique()))
        view = logs
        if sel_size:
            view = view[view.hospital_size.isin(sel_size)]
        if sel_model:
            view = view[view.model_type.isin(sel_model)]
        if sel_mode:
            view = view[view.response_mode.isin(sel_mode)]
        st.dataframe(view, width="stretch", hide_index=True)
