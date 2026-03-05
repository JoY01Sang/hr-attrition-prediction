"""
HR Attrition Prediction — Streamlit App
Run: streamlit run app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import joblib
import os

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HR Attrition Predictor",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0f1923; color: #e0e0e0; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #0d1117;
        border-right: 1px solid #1e2a3a;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: #1a2744;
        border: 1px solid #028090;
        border-radius: 8px;
        padding: 12px;
    }
    [data-testid="stMetricLabel"]  { color: #8a9bb0 !important; font-size: 13px !important; }
    [data-testid="stMetricValue"]  { color: #00a896 !important; font-size: 26px !important; font-weight: 700 !important; }

    /* Headers */
    h1 { color: #00a896 !important; }
    h2, h3 { color: #e0e0e0 !important; }

    /* Divider */
    hr { border-color: #1e2a3a; }

    /* Slider labels */
    .stSlider label { color: #8a9bb0 !important; font-size: 13px !important; }

    /* Button */
    .stButton > button {
        background-color: #00a896;
        color: white;
        font-weight: 700;
        border: none;
        border-radius: 6px;
        width: 100%;
        padding: 10px;
        font-size: 15px;
        transition: background 0.2s;
    }
    .stButton > button:hover { background-color: #028090; }

    /* Risk badge */
    .risk-high   { background:#e63946; color:white; padding:8px 20px; border-radius:20px; font-weight:700; font-size:18px; display:inline-block; }
    .risk-medium { background:#f4a261; color:white; padding:8px 20px; border-radius:20px; font-weight:700; font-size:18px; display:inline-block; }
    .risk-low    { background:#00a896; color:white; padding:8px 20px; border-radius:20px; font-weight:700; font-size:18px; display:inline-block; }

    /* Info box */
    .info-box {
        background-color: #1a2744;
        border-left: 4px solid #00a896;
        padding: 12px 16px;
        border-radius: 0 8px 8px 0;
        margin: 8px 0;
        font-size: 14px;
    }
</style>
""", unsafe_allow_html=True)


# ── Load model artefacts ─────────────────────────────────────────────────────
@st.cache_resource
def load_artefacts():
    model    = joblib.load("rf_model.pkl")
    scaler   = joblib.load("scaler.pkl")
    encoder  = joblib.load("label_encoder.pkl")
    features = joblib.load("feature_names.pkl")
    return model, scaler, encoder, features

try:
    model, scaler, encoder, FEATURES = load_artefacts()
    model_loaded = True
except FileNotFoundError:
    model_loaded = False


# ── Colour palette ───────────────────────────────────────────────────────────
BG    = "#0f1923"
TEAL  = "#00a896"
RED   = "#e63946"
ORANGE= "#f4a261"
NAVY  = "#1a2744"
MUTED = "#8a9bb0"
MINT  = "#02c39a"


# ── Helper: gauge chart ──────────────────────────────────────────────────────
def make_gauge(prob):
    fig, ax = plt.subplots(figsize=(4, 2.8), subplot_kw=dict(aspect="equal"))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    # Arc segments: green → orange → red
    theta_green  = np.linspace(np.pi, np.pi * 0.62, 100)
    theta_orange = np.linspace(np.pi * 0.62, np.pi * 0.32, 100)
    theta_red    = np.linspace(np.pi * 0.32, 0, 100)

    for theta, color, alpha in [
        (theta_green,  TEAL,  0.85),
        (theta_orange, ORANGE, 0.85),
        (theta_red,    RED,   0.85),
    ]:
        ax.plot(np.cos(theta), np.sin(theta), lw=18, color=color,
                alpha=alpha, solid_capstyle="butt")

    # Needle
    needle_angle = np.pi * (1 - prob)
    ax.annotate("",
        xy=(0.78 * np.cos(needle_angle), 0.78 * np.sin(needle_angle)),
        xytext=(0, 0),
        arrowprops=dict(arrowstyle="-|>", color="white", lw=2.5,
                        mutation_scale=14))
    ax.add_patch(plt.Circle((0, 0), 0.06, color="white", zorder=5))

    # Score text
    pct = int(prob * 100)
    ax.text(0, -0.3, f"{pct}%", ha="center", va="center",
            color=RED if prob > 0.65 else ORANGE if prob > 0.40 else TEAL,
            fontsize=28, fontweight="bold", fontfamily="Arial")

    # Labels
    ax.text(-1.05, -0.05, "LOW",  ha="center", color=TEAL,  fontsize=9, fontweight="bold")
    ax.text( 0,    1.05,  "MED",  ha="center", color=ORANGE, fontsize=9, fontweight="bold")
    ax.text( 1.05, -0.05, "HIGH", ha="center", color=RED,   fontsize=9, fontweight="bold")

    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-0.5, 1.25)
    ax.axis("off")
    plt.tight_layout(pad=0)
    return fig


# ── Helper: feature importance bar (personalised) ────────────────────────────
def make_importance_bars(input_values, feature_importances):
    """Weight global importance by normalised input deviation from safe mean."""
    safe_means = {
        "satisfaction_level":    0.68,
        "last_evaluation":       0.70,
        "number_project":        3.8,
        "average_monthly_hours": 198,
        "time_spend_company":    3.2,
        "work_accident":         0,
        "promotion_last_5years": 0,
        "salary":                1.0,
        "workload_index":        52,
    }
    risk_weights = {}
    for feat, val in input_values.items():
        mean = safe_means.get(feat, val)
        deviation = abs(val - mean) / (abs(mean) + 1e-6)
        risk_weights[feat] = feature_importances.get(feat, 0) * (1 + deviation)

    total = sum(risk_weights.values()) + 1e-9
    norm  = {k: v / total for k, v in risk_weights.items()}
    sorted_items = sorted(norm.items(), key=lambda x: x[1], reverse=True)[:5]

    labels = [k.replace("_", " ").title() for k, _ in sorted_items]
    values = [v for _, v in sorted_items]

    fig, ax = plt.subplots(figsize=(5, 3))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    bar_colors = [RED, ORANGE, ORANGE, TEAL, TEAL]
    bars = ax.barh(labels[::-1], values[::-1],
                   color=bar_colors[::-1], height=0.55)
    for b, v in zip(bars, values[::-1]):
        ax.text(v + 0.005, b.get_y() + b.get_height()/2,
                f"{v*100:.1f}%", va="center", color="white", fontsize=9, fontweight="bold")

    ax.set_xlim(0, max(values) * 1.35)
    ax.set_xlabel("Relative Risk Contribution", color="white", fontsize=10)
    ax.set_title("Top Risk Drivers (This Employee)", color="white",
                 fontsize=11, fontweight="bold")
    ax.tick_params(colors="white", axis="y", labelsize=9)
    ax.tick_params(colors="white", axis="x")
    for s in ax.spines.values(): s.set_color("#333")
    ax.grid(axis="x", color="#1e2a3a", alpha=0.8)
    plt.tight_layout()
    return fig


# ════════════════════════════════════════════════════════════════════════════
# LAYOUT
# ════════════════════════════════════════════════════════════════════════════

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown("# 👥 HR Attrition Risk Predictor")
st.markdown("##### AI-powered early warning system for employee retention")
st.markdown("---")

if not model_loaded:
    st.error("⚠️ Model files not found. Please run `python train_model.py` first.")
    st.stop()

# ── Sidebar — employee inputs ─────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Employee Profile")
    st.markdown("---")

    satisfaction = st.slider(
        "Satisfaction Level", 0.0, 1.0, 0.50, 0.01,
        help="Employee's self-reported satisfaction (0 = very dissatisfied, 1 = very satisfied)"
    )
    evaluation = st.slider(
        "Last Evaluation Score", 0.0, 1.0, 0.70, 0.01,
        help="Manager's performance evaluation score"
    )
    num_projects = st.slider(
        "Number of Projects", 1, 10, 4, 1,
        help="Current number of projects assigned"
    )
    monthly_hours = st.slider(
        "Average Monthly Hours", 80, 320, 200, 5,
        help="Average hours worked per month"
    )
    tenure = st.slider(
        "Years at Company", 1, 10, 3, 1,
        help="Number of years the employee has been at the company"
    )
    work_accident = st.selectbox(
        "Work Accident in Last Year?",
        options=[0, 1],
        format_func=lambda x: "Yes" if x else "No"
    )
    promoted = st.selectbox(
        "Promoted in Last 5 Years?",
        options=[0, 1],
        format_func=lambda x: "Yes" if x else "No"
    )
    salary_label = st.selectbox(
        "Salary Level",
        options=["low", "medium", "high"]
    )

    st.markdown("---")
    predict_btn = st.button("🔍 Predict Attrition Risk")


# ── Main area ────────────────────────────────────────────────────────────────
col_gauge, col_details = st.columns([1, 1.4], gap="large")

# Salary encode
salary_map = {"low": 0, "medium": 1, "high": 2}
salary_enc = salary_map[salary_label]

# Workload index
workload_index = monthly_hours / max(num_projects, 1)

# Input dict (unscaled)
raw_inputs = {
    "satisfaction_level":    satisfaction,
    "last_evaluation":       evaluation,
    "number_project":        num_projects,
    "average_monthly_hours": monthly_hours,
    "time_spend_company":    tenure,
    "work_accident":         work_accident,
    "promotion_last_5years": promoted,
    "salary":                salary_enc,
    "workload_index":        workload_index,
}

input_df = pd.DataFrame([raw_inputs])[FEATURES]
input_scaled = scaler.transform(input_df)
prob = model.predict_proba(input_scaled)[0][1]

# Risk tier
if prob >= 0.65:
    risk_label = "HIGH RISK"
    risk_css   = "risk-high"
    risk_emoji = "🔴"
    advice = "Immediate intervention recommended. Schedule a 1-on-1 meeting, review workload and compensation."
elif prob >= 0.40:
    risk_label = "MEDIUM RISK"
    risk_css   = "risk-medium"
    risk_emoji = "🟡"
    advice = "Monitor closely. Consider career development discussion and workload review in the next 30 days."
else:
    risk_label = "LOW RISK"
    risk_css   = "risk-low"
    risk_emoji = "🟢"
    advice = "Employee appears stable. Continue regular check-ins and recognition programmes."

with col_gauge:
    st.markdown("### Risk Score")
    gauge_fig = make_gauge(prob)
    st.pyplot(gauge_fig, use_container_width=True)
    plt.close()

    st.markdown(
        f'<div style="text-align:center; margin-top:8px;">'
        f'<span class="{risk_css}">{risk_emoji} {risk_label}</span>'
        f'</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        f'<div class="info-box" style="margin-top:14px;">{advice}</div>',
        unsafe_allow_html=True
    )

with col_details:
    st.markdown("### Risk Factor Analysis")

    feat_imp = {f: float(v) for f, v in
                zip(FEATURES, model.feature_importances_)}
    imp_fig = make_importance_bars(raw_inputs, feat_imp)
    st.pyplot(imp_fig, use_container_width=True)
    plt.close()

    st.markdown("### Employee Summary")
    m1, m2, m3 = st.columns(3)
    m1.metric("Satisfaction",    f"{satisfaction:.2f}")
    m2.metric("Monthly Hours",   f"{monthly_hours}")
    m3.metric("Workload Index",  f"{workload_index:.1f}")

    m4, m5, m6 = st.columns(3)
    m4.metric("Tenure (yrs)",    f"{tenure}")
    m5.metric("Num Projects",    f"{num_projects}")
    m6.metric("Salary Tier",     salary_label.capitalize())

st.markdown("---")

# ── Bottom section — EDA charts ───────────────────────────────────────────────
with st.expander("📊 View Dataset EDA Charts", expanded=False):
    eda_files = [
        ("eda/1_satisfaction_histogram.png", "Satisfaction Level Distribution"),
        ("eda/2_hours_boxplot.png",           "Work Hours by Attrition Status"),
        ("eda/3_correlation_heatmap.png",     "Feature Correlation Heatmap"),
        ("eda/4_workload_attrition.png",      "Attrition by Workload Index Group"),
        ("eda/5_confusion_matrix.png",        "Confusion Matrix"),
        ("eda/6_roc_curve.png",               "ROC Curve — Model Comparison"),
        ("eda/7_feature_importance.png",      "Random Forest Feature Importance"),
        ("eda/8_model_comparison.png",        "Model Accuracy Comparison"),
    ]
    cols = st.columns(2)
    for i, (path, caption) in enumerate(eda_files):
        if os.path.exists(path):
            with cols[i % 2]:
                st.image(path, caption=caption, use_column_width=True)

st.markdown("---")
st.markdown(
    '<p style="color:#8a9bb0; font-size:12px; text-align:center;">'
    'AI-Driven HR Analytics — Mini Project | '
    'Random Forest Classifier | 14,999 Records | Accuracy: 91%'
    '</p>',
    unsafe_allow_html=True
)
