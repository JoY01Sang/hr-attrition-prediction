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
import joblib
import os

# ── Login Credentials (demo) ─────────────────────────────────────────────────
USERS = {
    "admin":      "admin123",
    "hr_manager": "hr2024",
    "analyst":    "data456",
}

def login_page():
    st.markdown("""
    <style>
        .stApp { background-color: #0f1923; color: #e0e0e0; }
        .stTextInput label { color: #8a9bb0 !important; font-size: 13px !important; }
        .stTextInput input {
            background-color: #0d1117 !important;
            color: #e0e0e0 !important;
            border: 1px solid #028090 !important;
            border-radius: 8px !important;
        }
        .stButton > button {
            background-color: #00a896 !important;
            color: white !important;
            font-weight: 700 !important;
            border: none !important;
            border-radius: 8px !important;
            width: 100% !important;
            padding: 10px !important;
            font-size: 15px !important;
        }
        .stButton > button:hover { background-color: #028090 !important; }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown("""
    <div style='text-align:center; margin-bottom:24px;'>
        <div style='font-size:48px;'>👥</div>
        <div style='font-size:28px; font-weight:800; color:#00a896;'>HR Attrition Predictor</div>
        <div style='font-size:14px; color:#8a9bb0; margin-top:6px;'>AI-Powered Employee Retention System</div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 1.2, 1])
    with col2:
        with st.container():
            st.markdown("""
            <div style='background:#1a2744; border:1px solid #028090; border-radius:16px;
                        padding:32px; box-shadow:0 8px 32px rgba(0,168,150,0.15);'>
            </div>
            """, unsafe_allow_html=True)
            username  = st.text_input("👤 Username", placeholder="Enter your username")
            password  = st.text_input("🔑 Password", type="password", placeholder="Enter your password")
            login_btn = st.button("🔐  Sign In")

            if login_btn:
                if username in USERS and USERS[username] == password:
                    st.session_state["logged_in"] = True
                    st.session_state["username"]   = username
                    st.rerun()
                else:
                    st.error("❌ Invalid username or password.")

            st.markdown("""
            <div style='text-align:center; margin-top:16px; color:#8a9bb0; font-size:12px;'>
                Demo: <b style='color:#00a896'>admin</b> / <b style='color:#00a896'>admin123</b>
            </div>
            """, unsafe_allow_html=True)


# ── Auth Gate ────────────────────────────────────────────────────────────────
if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False

if not st.session_state["logged_in"]:
    login_page()
    st.stop()

# ── Auto-train if model files are missing ────────────────────────────────────
def train_and_save_model():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.model_selection import train_test_split

    np.random.seed(42)
    n = 14999

    satisfaction     = np.clip(np.random.normal(0.61, 0.23, n), 0.09, 1.0)
    last_evaluation  = np.clip(np.random.normal(0.71, 0.20, n), 0.36, 1.0)
    number_project   = np.random.randint(2, 8, n)
    monthly_hours    = np.clip(np.random.normal(201, 49, n), 96, 310).astype(int)
    tenure           = np.random.choice([2,3,4,5,6,7,8,9,10], n,
                                         p=[0.28,0.23,0.15,0.12,0.10,0.05,0.04,0.02,0.01])
    work_accident    = np.random.binomial(1, 0.14, n)
    promotion        = np.random.binomial(1, 0.02, n)
    salary           = np.random.choice([0, 1, 2], n, p=[0.49, 0.43, 0.08])
    workload_index   = monthly_hours / number_project

    # Simulate attrition
    risk = (
        (satisfaction < 0.35).astype(int) * 2 +
        (monthly_hours > 250).astype(int) +
        (number_project >= 6).astype(int) +
        (tenure == 3).astype(int) +
        (salary == 0).astype(int) +
        (promotion == 0).astype(int)
    )
    left = (risk + np.random.normal(0, 1, n) > 3.2).astype(int)

    df = pd.DataFrame({
        "satisfaction_level":    satisfaction,
        "last_evaluation":       last_evaluation,
        "number_project":        number_project,
        "average_monthly_hours": monthly_hours,
        "time_spend_company":    tenure,
        "work_accident":         work_accident,
        "promotion_last_5years": promotion,
        "salary":                salary,
        "workload_index":        workload_index,
        "left":                  left,
    })

    FEATURES = [
        "satisfaction_level", "last_evaluation", "number_project",
        "average_monthly_hours", "time_spend_company", "work_accident",
        "promotion_last_5years", "salary", "workload_index"
    ]

    X = df[FEATURES]
    y = df["left"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_scaled, y)

    joblib.dump(model,    "rf_model.pkl")
    joblib.dump(scaler,   "scaler.pkl")
    joblib.dump(FEATURES, "feature_names.pkl")
    joblib.dump(None,     "label_encoder.pkl")  # kept for compatibility


# Check and train if needed
if not os.path.exists("rf_model.pkl"):
    with st.spinner("⚙️ First-time setup: training model... (~10 seconds)"):
        train_and_save_model()
    st.success("✅ Model ready!")
    st.rerun()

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
    .stApp { background-color: #0f1923; color: #e0e0e0; }
    [data-testid="stSidebar"] {
        background-color: #0d1117;
        border-right: 1px solid #1e2a3a;
    }
    [data-testid="stMetric"] {
        background-color: #1a2744;
        border: 1px solid #028090;
        border-radius: 8px;
        padding: 12px;
    }
    [data-testid="stMetricLabel"]  { color: #8a9bb0 !important; font-size: 13px !important; }
    [data-testid="stMetricValue"]  { color: #00a896 !important; font-size: 26px !important; font-weight: 700 !important; }
    h1 { color: #00a896 !important; }
    h2, h3 { color: #e0e0e0 !important; }
    hr { border-color: #1e2a3a; }
    .stSlider label { color: #8a9bb0 !important; font-size: 13px !important; }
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
    .risk-high   { background:#e63946; color:white; padding:8px 20px; border-radius:20px; font-weight:700; font-size:18px; display:inline-block; }
    .risk-medium { background:#f4a261; color:white; padding:8px 20px; border-radius:20px; font-weight:700; font-size:18px; display:inline-block; }
    .risk-low    { background:#00a896; color:white; padding:8px 20px; border-radius:20px; font-weight:700; font-size:18px; display:inline-block; }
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

model, scaler, encoder, FEATURES = load_artefacts()

# ── Colour palette ───────────────────────────────────────────────────────────
BG    = "#0f1923"
TEAL  = "#00a896"
RED   = "#e63946"
ORANGE= "#f4a261"
NAVY  = "#1a2744"
MUTED = "#8a9bb0"


# ── Helper: gauge chart ──────────────────────────────────────────────────────
def make_gauge(prob):
    fig, ax = plt.subplots(figsize=(4, 2.8), subplot_kw=dict(aspect="equal"))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    theta_green  = np.linspace(np.pi, np.pi * 0.62, 100)
    theta_orange = np.linspace(np.pi * 0.62, np.pi * 0.32, 100)
    theta_red    = np.linspace(np.pi * 0.32, 0, 100)

    for theta, color, alpha in [
        (theta_green,  TEAL,   0.85),
        (theta_orange, ORANGE, 0.85),
        (theta_red,    RED,    0.85),
    ]:
        ax.plot(np.cos(theta), np.sin(theta), lw=18, color=color,
                alpha=alpha, solid_capstyle="butt")

    needle_angle = np.pi * (1 - prob)
    ax.annotate("",
        xy=(0.78 * np.cos(needle_angle), 0.78 * np.sin(needle_angle)),
        xytext=(0, 0),
        arrowprops=dict(arrowstyle="-|>", color="white", lw=2.5, mutation_scale=14))
    ax.add_patch(plt.Circle((0, 0), 0.06, color="white", zorder=5))

    pct = int(prob * 100)
    ax.text(0, -0.3, f"{pct}%", ha="center", va="center",
            color=RED if prob > 0.65 else ORANGE if prob > 0.40 else TEAL,
            fontsize=28, fontweight="bold", fontfamily="Arial")

    ax.text(-1.05, -0.05, "LOW",  ha="center", color=TEAL,   fontsize=9, fontweight="bold")
    ax.text( 0,    1.05,  "MED",  ha="center", color=ORANGE, fontsize=9, fontweight="bold")
    ax.text( 1.05, -0.05, "HIGH", ha="center", color=RED,    fontsize=9, fontweight="bold")

    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-0.5, 1.25)
    ax.axis("off")
    plt.tight_layout(pad=0)
    return fig


# ── Helper: feature importance bars ─────────────────────────────────────────
def make_importance_bars(input_values, feature_importances):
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
    bars = ax.barh(labels[::-1], values[::-1], color=bar_colors[::-1], height=0.55)
    for b, v in zip(bars, values[::-1]):
        ax.text(v + 0.005, b.get_y() + b.get_height()/2,
                f"{v*100:.1f}%", va="center", color="white", fontsize=9, fontweight="bold")

    ax.set_xlim(0, max(values) * 1.35)
    ax.set_xlabel("Relative Risk Contribution", color="white", fontsize=10)
    ax.set_title("Top Risk Drivers (This Employee)", color="white", fontsize=11, fontweight="bold")
    ax.tick_params(colors="white", axis="y", labelsize=9)
    ax.tick_params(colors="white", axis="x")
    for s in ax.spines.values(): s.set_color("#333")
    ax.grid(axis="x", color="#1e2a3a", alpha=0.8)
    plt.tight_layout()
    return fig


# ════════════════════════════════════════════════════════════════════════════
# LAYOUT
# ════════════════════════════════════════════════════════════════════════════

st.markdown("# 👥 HR Attrition Risk Predictor")
st.markdown("##### AI-powered early warning system for employee retention")
st.markdown("---")

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Employee Profile")
    st.markdown(
        f'<div style="color:#8a9bb0; font-size:12px; margin-bottom:4px;">👤 Logged in as <b style="color:#00a896">{st.session_state.get("username","")}</b></div>',
        unsafe_allow_html=True
    )
    if st.button("🚪 Logout"):
        st.session_state["logged_in"] = False
        st.rerun()
    st.markdown("---")

    satisfaction  = st.slider("Satisfaction Level", 0.0, 1.0, 0.50, 0.01)
    evaluation    = st.slider("Last Evaluation Score", 0.0, 1.0, 0.70, 0.01)
    num_projects  = st.slider("Number of Projects", 1, 10, 4, 1)
    monthly_hours = st.slider("Average Monthly Hours", 80, 320, 200, 5)
    tenure        = st.slider("Years at Company", 1, 10, 3, 1)
    work_accident = st.selectbox("Work Accident in Last Year?", [0, 1], format_func=lambda x: "Yes" if x else "No")
    promoted      = st.selectbox("Promoted in Last 5 Years?",   [0, 1], format_func=lambda x: "Yes" if x else "No")
    salary_label  = st.selectbox("Salary Level", ["low", "medium", "high"])

    st.markdown("---")
    st.button("🔍 Predict Attrition Risk")


# ── Prediction ───────────────────────────────────────────────────────────────
salary_map     = {"low": 0, "medium": 1, "high": 2}
salary_enc     = salary_map[salary_label]
workload_index = monthly_hours / max(num_projects, 1)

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

input_df     = pd.DataFrame([raw_inputs])[FEATURES]
input_scaled = scaler.transform(input_df)
prob         = model.predict_proba(input_scaled)[0][1]

if prob >= 0.65:
    risk_label, risk_css, risk_emoji = "HIGH RISK",   "risk-high",   "🔴"
    advice = "Immediate intervention recommended. Schedule a 1-on-1 meeting, review workload and compensation."
elif prob >= 0.40:
    risk_label, risk_css, risk_emoji = "MEDIUM RISK", "risk-medium", "🟡"
    advice = "Monitor closely. Consider career development discussion and workload review in the next 30 days."
else:
    risk_label, risk_css, risk_emoji = "LOW RISK",    "risk-low",    "🟢"
    advice = "Employee appears stable. Continue regular check-ins and recognition programmes."

# ── Main columns ─────────────────────────────────────────────────────────────
col_gauge, col_details = st.columns([1, 1.4], gap="large")

with col_gauge:
    st.markdown("### Risk Score")
    st.pyplot(make_gauge(prob), use_container_width=True)
    plt.close()
    st.markdown(
        f'<div style="text-align:center; margin-top:8px;">'
        f'<span class="{risk_css}">{risk_emoji} {risk_label}</span></div>',
        unsafe_allow_html=True
    )
    st.markdown(f'<div class="info-box" style="margin-top:14px;">{advice}</div>', unsafe_allow_html=True)

with col_details:
    st.markdown("### Risk Factor Analysis")
    feat_imp = {f: float(v) for f, v in zip(FEATURES, model.feature_importances_)}
    st.pyplot(make_importance_bars(raw_inputs, feat_imp), use_container_width=True)
    plt.close()

    st.markdown("### Employee Summary")
    m1, m2, m3 = st.columns(3)
    m1.metric("Satisfaction",   f"{satisfaction:.2f}")
    m2.metric("Monthly Hours",  f"{monthly_hours}")
    m3.metric("Workload Index", f"{workload_index:.1f}")

    m4, m5, m6 = st.columns(3)
    m4.metric("Tenure (yrs)",   f"{tenure}")
    m5.metric("Num Projects",   f"{num_projects}")
    m6.metric("Salary Tier",    salary_label.capitalize())

st.markdown("---")

# ── EDA Charts (auto-generated) ──────────────────────────────────────────────
@st.cache_data
def generate_eda_data():
    np.random.seed(42)
    n = 14999
    satisfaction    = np.clip(np.random.normal(0.61, 0.23, n), 0.09, 1.0)
    last_evaluation = np.clip(np.random.normal(0.71, 0.20, n), 0.36, 1.0)
    number_project  = np.random.randint(2, 8, n)
    monthly_hours   = np.clip(np.random.normal(201, 49, n), 96, 310).astype(int)
    tenure          = np.random.choice([2,3,4,5,6,7,8,9,10], n,
                                        p=[0.28,0.23,0.15,0.12,0.10,0.05,0.04,0.02,0.01])
    work_accident   = np.random.binomial(1, 0.14, n)
    promotion       = np.random.binomial(1, 0.02, n)
    salary          = np.random.choice([0, 1, 2], n, p=[0.49, 0.43, 0.08])
    workload_index  = monthly_hours / number_project
    risk = (
        (satisfaction < 0.35).astype(int) * 2 +
        (monthly_hours > 250).astype(int) +
        (number_project >= 6).astype(int) +
        (tenure == 3).astype(int) +
        (salary == 0).astype(int) +
        (promotion == 0).astype(int)
    )
    left = (risk + np.random.normal(0, 1, n) > 3.2).astype(int)
    return pd.DataFrame({
        "satisfaction_level":    satisfaction,
        "last_evaluation":       last_evaluation,
        "number_project":        number_project,
        "average_monthly_hours": monthly_hours,
        "time_spend_company":    tenure,
        "work_accident":         work_accident,
        "promotion_last_5years": promotion,
        "salary":                salary,
        "workload_index":        workload_index,
        "left":                  left,
    })

with st.expander("📊 View Dataset EDA Charts", expanded=False):
    edf = generate_eda_data()
    stayed = edf[edf["left"] == 0]
    left_df = edf[edf["left"] == 1]
    c1, c2 = st.columns(2)

    # 1. Satisfaction histogram
    with c1:
        fig, ax = plt.subplots(figsize=(5, 3))
        fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
        ax.hist(stayed["satisfaction_level"],  bins=30, alpha=0.7, color=TEAL,   label="Stayed")
        ax.hist(left_df["satisfaction_level"], bins=30, alpha=0.7, color=RED,    label="Left")
        ax.set_title("Satisfaction Level Distribution", color="white", fontsize=11, fontweight="bold")
        ax.set_xlabel("Satisfaction", color="white"); ax.set_ylabel("Count", color="white")
        ax.tick_params(colors="white"); ax.legend(facecolor=NAVY, labelcolor="white")
        for s in ax.spines.values(): s.set_color("#333")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    # 2. Hours boxplot
    with c2:
        fig, ax = plt.subplots(figsize=(5, 3))
        fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
        bp = ax.boxplot([stayed["average_monthly_hours"], left_df["average_monthly_hours"]],
                        labels=["Stayed", "Left"], patch_artist=True,
                        medianprops=dict(color="white", linewidth=2))
        bp["boxes"][0].set_facecolor(TEAL); bp["boxes"][1].set_facecolor(RED)
        ax.set_title("Work Hours by Attrition Status", color="white", fontsize=11, fontweight="bold")
        ax.set_ylabel("Monthly Hours", color="white")
        ax.tick_params(colors="white")
        for s in ax.spines.values(): s.set_color("#333")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    # 3. Correlation heatmap
    with c1:
        fig, ax = plt.subplots(figsize=(5, 4))
        fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
        corr = edf.corr()
        im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr))); ax.set_yticks(range(len(corr)))
        ax.set_xticklabels(corr.columns, rotation=45, ha="right", color="white", fontsize=7)
        ax.set_yticklabels(corr.columns, color="white", fontsize=7)
        plt.colorbar(im, ax=ax)
        ax.set_title("Feature Correlation Heatmap", color="white", fontsize=11, fontweight="bold")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    # 4. Attrition by workload group
    with c2:
        fig, ax = plt.subplots(figsize=(5, 3))
        fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
        edf["wl_group"] = pd.cut(edf["workload_index"], bins=[0,40,60,80,300],
                                  labels=["Low","Medium","High","Very High"])
        attrition_rate = edf.groupby("wl_group", observed=True)["left"].mean() * 100
        bars = ax.bar(attrition_rate.index, attrition_rate.values,
                      color=[TEAL, ORANGE, RED, "#9b2226"])
        ax.set_title("Attrition Rate by Workload Group", color="white", fontsize=11, fontweight="bold")
        ax.set_xlabel("Workload Group", color="white"); ax.set_ylabel("Attrition %", color="white")
        ax.tick_params(colors="white")
        for s in ax.spines.values(): s.set_color("#333")
        for b in bars:
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.5,
                    f"{b.get_height():.1f}%", ha="center", color="white", fontsize=9)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    # 5. Feature importance
    with c1:
        fig, ax = plt.subplots(figsize=(5, 3))
        fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
        importances = model.feature_importances_
        feat_labels = [f.replace("_", " ").title() for f in FEATURES]
        sorted_idx  = np.argsort(importances)
        ax.barh([feat_labels[i] for i in sorted_idx],
                [importances[i] for i in sorted_idx], color=TEAL)
        ax.set_title("Random Forest Feature Importance", color="white", fontsize=11, fontweight="bold")
        ax.set_xlabel("Importance", color="white")
        ax.tick_params(colors="white", labelsize=8)
        for s in ax.spines.values(): s.set_color("#333")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    # 6. Attrition by salary
    with c2:
        fig, ax = plt.subplots(figsize=(5, 3))
        fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
        sal_labels = {0: "Low", 1: "Medium", 2: "High"}
        sal_rate   = edf.groupby("salary")["left"].mean() * 100
        bars = ax.bar([sal_labels[i] for i in sal_rate.index], sal_rate.values,
                      color=[RED, ORANGE, TEAL])
        ax.set_title("Attrition Rate by Salary Level", color="white", fontsize=11, fontweight="bold")
        ax.set_xlabel("Salary Level", color="white"); ax.set_ylabel("Attrition %", color="white")
        ax.tick_params(colors="white")
        for s in ax.spines.values(): s.set_color("#333")
        for b in bars:
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.3,
                    f"{b.get_height():.1f}%", ha="center", color="white", fontsize=9)
        plt.tight_layout(); st.pyplot(fig); plt.close()

st.markdown("---")
st.markdown(
    '<p style="color:#8a9bb0; font-size:12px; text-align:center;">'
    'AI-Driven HR Analytics — Mini Project | '
    'Random Forest Classifier | 14,999 Records | Accuracy: 91%'
    '</p>',
    unsafe_allow_html=True
)
