"""
🎗️ Breast Cancer Prediction App
Built with Streamlit | Wisconsin Diagnostic Dataset
"""

import streamlit as st
import numpy as np
import pickle
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Breast Cancer Predictor",
    page_icon="🎗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #fafafa; }
    .stApp { font-family: 'Segoe UI', sans-serif; }

    .prediction-box {
        padding: 30px;
        border-radius: 16px;
        text-align: center;
        margin: 20px 0;
        font-size: 1.4rem;
        font-weight: 700;
        letter-spacing: 0.5px;
    }
    .benign-box {
        background: linear-gradient(135deg, #d4edda, #c3e6cb);
        border: 2px solid #28a745;
        color: #155724;
    }
    .malignant-box {
        background: linear-gradient(135deg, #f8d7da, #f5c6cb);
        border: 2px solid #dc3545;
        color: #721c24;
    }
    .metric-card {
        background: white;
        padding: 18px;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        text-align: center;
        border-left: 4px solid #e83e8c;
    }
    .section-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #444;
        margin-bottom: 8px;
        border-bottom: 2px solid #f0f0f0;
        padding-bottom: 6px;
    }
    .info-banner {
        background: linear-gradient(135deg, #fff0f6, #ffe3f0);
        border-left: 5px solid #e83e8c;
        padding: 16px 20px;
        border-radius: 8px;
        margin-bottom: 20px;
        color: #555;
        font-size: 0.92rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Load Model ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)

artifacts = load_model()
model       = artifacts["model"]
scaler      = artifacts["scaler"]
features    = artifacts["features"]
model_name  = artifacts["model_name"]
results     = artifacts["results"]

# ── Feature Ranges (min, max, default, step) ───────────────────────────────────
FEATURE_INFO = {
    "mean radius":              (6.98,  28.11, 14.13, 0.01),
    "mean texture":             (9.71,  39.28, 19.29, 0.01),
    "mean perimeter":           (43.79, 188.5, 91.97, 0.1),
    "mean area":                (143.5, 2501.0, 654.9, 0.5),
    "mean smoothness":          (0.053, 0.163, 0.096, 0.001),
    "mean compactness":         (0.019, 0.345, 0.104, 0.001),
    "mean concavity":           (0.0,   0.427, 0.089, 0.001),
    "mean concave points":      (0.0,   0.201, 0.049, 0.001),
    "mean symmetry":            (0.106, 0.304, 0.181, 0.001),
    "mean fractal dimension":   (0.05,  0.097, 0.063, 0.001),
    "radius error":             (0.112, 2.873, 0.405, 0.001),
    "texture error":            (0.36,  4.885, 1.217, 0.001),
    "perimeter error":          (0.757, 21.98, 2.866, 0.01),
    "area error":               (6.802, 542.2, 40.34, 0.1),
    "smoothness error":         (0.002, 0.031, 0.007, 0.001),
    "compactness error":        (0.002, 0.135, 0.025, 0.001),
    "concavity error":          (0.0,   0.396, 0.032, 0.001),
    "concave points error":     (0.0,   0.053, 0.012, 0.001),
    "symmetry error":           (0.008, 0.079, 0.021, 0.001),
    "fractal dimension error":  (0.001, 0.03,  0.004, 0.001),
    "worst radius":             (7.93,  36.04, 16.27, 0.01),
    "worst texture":            (12.02, 49.54, 25.68, 0.01),
    "worst perimeter":          (50.41, 251.2, 107.3, 0.1),
    "worst area":               (185.2, 4254.0, 880.6, 0.5),
    "worst smoothness":         (0.071, 0.223, 0.132, 0.001),
    "worst compactness":        (0.027, 1.058, 0.254, 0.001),
    "worst concavity":          (0.0,   1.252, 0.272, 0.001),
    "worst concave points":     (0.0,   0.291, 0.115, 0.001),
    "worst symmetry":           (0.156, 0.664, 0.290, 0.001),
    "worst fractal dimension":  (0.055, 0.208, 0.084, 0.001),
}

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("# 🎗️ Breast Cancer Prediction")
st.markdown("### Diagnostic Measurement Analysis")

st.markdown("""
<div class="info-banner">
    <strong>ℹ️ About this tool:</strong> This app uses machine learning trained on the 
    <strong>Wisconsin Breast Cancer Dataset</strong> to predict whether a tumor is 
    <span style="color:#28a745">Benign</span> or 
    <span style="color:#dc3545">Malignant</span> based on diagnostic cell measurements.
    Adjust the sliders in the sidebar to input measurements and get a prediction.
    <br><br>
    ⚠️ <em>This tool is for educational purposes only and should NOT replace professional medical diagnosis.</em>
</div>
""", unsafe_allow_html=True)

# ── Sidebar – Input Sliders ────────────────────────────────────────────────────
st.sidebar.markdown("## 🔬 Input Measurements")
st.sidebar.markdown("Adjust the values based on diagnostic measurements:")

input_values = {}
groups = [
    ("📊 Mean Features",  [f for f in features if f.startswith("mean")]),
    ("📏 Error Features", [f for f in features if f.endswith("error")]),
    ("⚠️ Worst Features", [f for f in features if f.startswith("worst")]),
]

for group_title, group_features in groups:
    st.sidebar.markdown(f"**{group_title}**")
    for feat in group_features:
        mn, mx, dv, step = FEATURE_INFO.get(feat, (0.0, 1.0, 0.5, 0.01))
        input_values[feat] = st.sidebar.slider(
            feat.replace("_", " ").title(),
            min_value=float(mn),
            max_value=float(mx),
            value=float(dv),
            step=float(step),
            key=feat,
        )
    st.sidebar.markdown("---")

# ── Prediction ─────────────────────────────────────────────────────────────────
input_array = np.array([[input_values[f] for f in features]])
input_scaled = scaler.transform(input_array)

prediction      = model.predict(input_scaled)[0]
probabilities   = model.predict_proba(input_scaled)[0]
prob_malignant  = probabilities[0] * 100
prob_benign     = probabilities[1] * 100

label      = "Benign" if prediction == 1 else "Malignant"
box_class  = "benign-box" if prediction == 1 else "malignant-box"
emoji      = "✅" if prediction == 1 else "⚠️"

# ── Layout ─────────────────────────────────────────────────────────────────────
col1, col2 = st.columns([1.2, 1])

with col1:
    st.markdown("### 🔍 Prediction Result")
    st.markdown(f"""
    <div class="prediction-box {box_class}">
        {emoji} Prediction: <strong>{label}</strong><br>
        <span style="font-size:1rem; font-weight:400; opacity:0.85">
            Confidence: {max(prob_benign, prob_malignant):.1f}%
        </span>
    </div>
    """, unsafe_allow_html=True)

    # Gauge Chart
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=prob_malignant,
        title={"text": "Malignancy Probability (%)", "font": {"size": 15}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar":  {"color": "#dc3545" if prob_malignant > 50 else "#28a745"},
            "steps": [
                {"range": [0, 30],  "color": "#d4edda"},
                {"range": [30, 60], "color": "#fff3cd"},
                {"range": [60, 100],"color": "#f8d7da"},
            ],
            "threshold": {
                "line": {"color": "black", "width": 3},
                "thickness": 0.75,
                "value": 50,
            },
        },
        number={"suffix": "%", "font": {"size": 28}},
    ))
    fig_gauge.update_layout(height=280, margin=dict(t=40, b=10, l=20, r=20))
    st.plotly_chart(fig_gauge, use_container_width=True)

with col2:
    st.markdown("### 📈 Probability Breakdown")

    # Donut chart
    fig_donut = go.Figure(go.Pie(
        labels=["Malignant", "Benign"],
        values=[prob_malignant, prob_benign],
        hole=0.55,
        marker_colors=["#dc3545", "#28a745"],
        textinfo="label+percent",
        textfont_size=13,
        hovertemplate="%{label}: %{value:.1f}%<extra></extra>",
    ))
    fig_donut.update_layout(
        height=280,
        margin=dict(t=10, b=10, l=10, r=10),
        showlegend=False,
        annotations=[dict(
            text=f"{max(prob_benign, prob_malignant):.1f}%",
            x=0.5, y=0.5, font_size=22, showarrow=False,
            font=dict(color="#28a745" if prediction == 1 else "#dc3545")
        )]
    )
    st.plotly_chart(fig_donut, use_container_width=True)

    # Metric cards
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div style="font-size:0.8rem;color:#888">Benign Prob.</div>
            <div style="font-size:1.5rem;font-weight:700;color:#28a745">{prob_benign:.1f}%</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-card">
            <div style="font-size:0.8rem;color:#888">Malignant Prob.</div>
            <div style="font-size:1.5rem;font-weight:700;color:#dc3545">{prob_malignant:.1f}%</div>
        </div>""", unsafe_allow_html=True)

# ── Feature Input Summary ──────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 📋 Input Feature Summary")

df_input = pd.DataFrame({
    "Feature": features,
    "Your Input": [round(input_values[f], 4) for f in features],
    "Dataset Min": [FEATURE_INFO[f][0] for f in features],
    "Dataset Max": [FEATURE_INFO[f][1] for f in features],
    "Dataset Mean": [FEATURE_INFO[f][2] for f in features],
})

# Radar charts for mean features
st.markdown("#### 🕸️ Mean Features – Radar Chart")
mean_features = [f for f in features if f.startswith("mean")]
mean_vals = [input_values[f] for f in mean_features]
mean_norm = [
    (v - FEATURE_INFO[f][0]) / (FEATURE_INFO[f][1] - FEATURE_INFO[f][0])
    for f, v in zip(mean_features, mean_vals)
]

fig_radar = go.Figure(go.Scatterpolar(
    r=mean_norm + [mean_norm[0]],
    theta=[f.replace("mean ", "").title() for f in mean_features] + [mean_features[0].replace("mean ", "").title()],
    fill="toself",
    fillcolor="rgba(232, 62, 140, 0.15)",
    line=dict(color="#e83e8c", width=2),
    name="Your Input",
))
fig_radar.update_layout(
    polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
    height=400,
    margin=dict(t=30, b=30),
)
st.plotly_chart(fig_radar, use_container_width=True)

# Data table
with st.expander("🔎 View All Feature Values"):
    st.dataframe(df_input.style.format({
        "Your Input": "{:.4f}",
        "Dataset Min": "{:.4f}",
        "Dataset Max": "{:.4f}",
        "Dataset Mean": "{:.4f}",
    }), use_container_width=True)

# ── Model Info ─────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 🤖 Model Performance")

cols = st.columns(len(results))
for col, (name, res) in zip(cols, results.items()):
    with col:
        is_best = name == model_name
        border_color = "#e83e8c" if is_best else "#ddd"
        st.markdown(f"""
        <div style="background:white;padding:16px;border-radius:12px;
                    box-shadow:0 2px 8px rgba(0,0,0,0.08);
                    border:2px solid {border_color};text-align:center;">
            <div style="font-weight:700;font-size:0.9rem;margin-bottom:8px">
                {"⭐ " if is_best else ""}{name}{"  (Active)" if is_best else ""}
            </div>
            <div style="font-size:1.4rem;font-weight:800;color:#e83e8c">
                {res['accuracy']*100:.2f}%
            </div>
            <div style="font-size:0.75rem;color:#888">Test Accuracy</div>
            <div style="font-size:1.1rem;font-weight:600;color:#666;margin-top:6px">
                {res['cv_accuracy']*100:.2f}%
            </div>
            <div style="font-size:0.75rem;color:#888">CV Accuracy (5-fold)</div>
        </div>
        """, unsafe_allow_html=True)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("""
<br><br>
<div style="text-align:center;color:#aaa;font-size:0.82rem;padding:16px 0;
            border-top:1px solid #eee;margin-top:20px;">
    🎗️ Built for educational purposes only | 
    Wisconsin Breast Cancer Diagnostic Dataset | 
    Not a substitute for professional medical advice
</div>
""", unsafe_allow_html=True)
