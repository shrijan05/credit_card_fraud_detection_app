import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import joblib
import shap
import xgboost
import plotly.graph_objects as go
# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)
# =====================================================
# CUSTOM CSS
# =====================================================
st.markdown("""
<style>
/* Main Layout */
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 0rem;
    padding-left: 1.2rem;
    padding-right: 1.2rem;
}
/* Background */
.main {
    background-color: #f5f7fa;
}
/* Dashboard Title */
.title-text {
    font-size: 34px;
    font-weight: 700;
    color: #111827;
    margin-bottom: 0px;
}
.subtitle-text {
    font-size: 18px;
    color: #6b7280;
    margin-top: -8px;
    margin-bottom: 5px;
}
/* Button */
.stButton > button {
    width: 75%;
    height: 42px;
    border-radius: 12px;
    border: none;
    background: linear-gradient(90deg,#2563eb,#1d4ed8);
    color: white;
    font-size: 18px;
    font-weight: 400;
    transition: 0.3s;
}
.stButton > button:hover {
    transform: scale(1.01);
}
/* Metric Cards */
.metric-card {
    background: white;
    padding: 12px;
    border-radius: 16px;
    box-shadow: 0px 3px 12px rgba(0,0,0,0.08);
    text-align: center;
}
/* Responsive */
@media (max-width: 768px) {
    .block-container {
        padding-left: 0.6rem !important;
        padding-right: 0.6rem !important;
    }
    .title-text {
        font-size: 24px;
    }
    .subtitle-text {
        font-size: 13px;
    }
    iframe {
        width: 100% !important;
    }
    .stButton > button {
        width: 100%;
    }
}
</style>
""", unsafe_allow_html=True)
# =====================================================
# LOAD MODELS
# =====================================================
try:
    rf = joblib.load("models/rf_model.pkl")
    xgb = joblib.load("models/xgb_model.pkl")
    iso = joblib.load("models/iso_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
except Exception as e:
    st.error(f"Error loading models: {e}")
    st.stop()
# =====================================================
# LOAD DATASET
# =====================================================
try:
    df = pd.read_csv("data/creditcard.csv")
except Exception as e:
    st.error(f"Dataset loading error: {e}")
    st.stop()
# =====================================================
# DATA PREPARATION
# =====================================================
feature_columns = df.drop("Class", axis=1).columns
fraud_df = df[df["Class"] == 1]
legit_df = df[df["Class"] == 0]
# =====================================================
# TITLE
# =====================================================
st.markdown("""
<style>
h1 {
    font-size: 2.2rem !important;
    padding-top: 0rem !important;
    margin-top: 0rem !important;
    margin-bottom: 0.1rem !important;
}
@media (max-width: 768px) {
    h1 {
        font-size: 1.6rem !important;
    }
}
</style>
""", unsafe_allow_html=True)
st.title(" Hybrid Credit Card Fraud Detection Dashboard")
st.caption(
    "AI-powered real-time fraud detection using "
    "Random Forest, XGBoost, Isolation Forest and SHAP Explainability."
)
st.markdown("---")
# =====================================================
# SIDEBAR
# =====================================================
st.sidebar.header("Transaction Input")
sample_type = st.sidebar.selectbox(
    "Choose Transaction Type",
    [
        "Select Option",
        "Manual Input",
        "Real Legit Transaction",
        "Real Fraud Transaction"
    ]
)
sample = None
# =====================================================
# LOAD SAMPLE
# =====================================================
if sample_type == "Real Fraud Transaction":

    sample = fraud_df.sample(1).drop("Class", axis=1)
elif sample_type == "Real Legit Transaction":

    sample = legit_df.sample(1).drop("Class", axis=1)
elif sample_type == "Manual Input":
    sample = pd.DataFrame(
        np.zeros((1, len(feature_columns))),
        columns=feature_columns
    )
# =====================================================
# MANUAL INPUTS
# =====================================================
features = []
if sample_type == "Manual Input":
    st.sidebar.markdown("---")
    st.sidebar.subheader("Enter Features")
    for col in sample.columns:
        val = st.sidebar.number_input(
            col,
            value=0.0,
            step=0.1,
            format="%.4f"
        )
        features.append(val)
    input_data = np.array(features).reshape(1, -1)
elif sample is not None:
    input_data = sample.values
# =====================================================
# ANALYZE BUTTON
# =====================================================
left, center, right = st.columns([1,2,1])
with center:
    analyze = st.button(
        " Analyze Transaction",
        use_container_width=True
    )
# =====================================================
# MAIN ANALYSIS
# =====================================================
if analyze and sample_type != "Select Option":
    # Scale Data
    scaled = scaler.transform(input_data)
    # Predictions
    rf_prob = rf.predict_proba(scaled)[0][1]
    xgb_prob = xgb.predict_proba(scaled)[0][1]
    iso_score = iso.decision_function(scaled)[0]
    iso_score = (iso_score + 1) / 2
    # Ensemble Score
    fraud_score = (
        0.60 * xgb_prob +
        0.30 * rf_prob +
        0.10 * (1 - iso_score)
    )
    # =====================================================
    # TOP GRID
    # =====================================================
    left_col, right_col = st.columns(
        [1.15, 1],
        gap="medium"
    )
    # =====================================================
    # RESULT CARD
    # =====================================================
    with left_col:
        if fraud_score > 0.5:
            card_html = f"""
            <div style="
                background: linear-gradient(135deg,#ff9a9e,#fecfef);
                padding: 18px;
                border-radius: 20px;
                box-shadow: 0px 5px 16px rgba(0,0,0,0.12);
                min-height: 200px;
                display:flex;
                flex-direction:column;
                justify-content:center;
                align-items:center;
            ">
                <h1 style="
                    font-size:34px;
                    color:#b91c1c;
                    margin-bottom:6px;
                    text-align:center;
                ">
                     FRAUDULENT
                </h1>
                <h3 style="
                    color:#7f1d1d;
                    text-align:center;
                ">
                    High Risk Transaction Detected
                </h3>
                <h2 style="
                    margin-top:10px;
                    color:#991b1b;
                    text-align:center;
                ">
                    Risk Score: {fraud_score*100:.2f}%
                </h2>
            </div>
            """
        else:
            card_html = f"""
            <div style="
                background: linear-gradient(135deg,#d4fc79,#96e6a1);
                padding: 18px;
                border-radius: 20px;
                box-shadow: 0px 5px 16px rgba(0,0,0,0.12);
                min-height: 200px;
                display:flex;
                flex-direction:column;
                justify-content:center;
                align-items:center;
            ">
                <h1 style="
                    font-size:34px;
                    color:#166534;
                    margin-bottom:6px;
                    text-align:center;
                ">
                     LEGITIMATE
                </h1>
                <h3 style="
                    color:#14532d;
                    text-align:center;
                ">
                    Transaction Appears Safe
                </h3>
                <h2 style="
                    margin-top:10px;
                    color:#166534;
                    text-align:center;
                ">
                    Risk Score: {fraud_score*100:.2f}%
                </h2>
            </div>
            """
        components.html(card_html, height=210, scrolling=False)
    # =====================================================
    # RISK METER
    # =====================================================
    with right_col:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=fraud_score * 100,
            number={'suffix': "%"},
            title={'text': "Fraud Risk Meter"},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "#111111"},
                'steps': [
                    {'range': [0, 40], 'color': "#00d84a"},
                    {'range': [40, 70], 'color': "#fff200"},
                    {'range': [70, 100], 'color': "#ff4d4d"}
                ]
            }
        ))
        fig.update_layout(
            height=240,
            margin=dict(l=10, r=10, t=40, b=0)
        )
        st.plotly_chart(
            fig,
            use_container_width=True
        )
    # =====================================================
    # MODEL SCORES
    # =====================================================
    st.markdown("##  Model Scores")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <h3> Random Forest</h3>
            <h2>{rf_prob*100:.2f}%</h2>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-card">
            <h3> XGBoost</h3>
            <h2>{xgb_prob*100:.2f}%</h2>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="metric-card">
            <h3> Isolation Forest</h3>
            <h2>{(1-iso_score)*100:.2f}%</h2>
        </div>
        """, unsafe_allow_html=True)
    # =====================================================
    # SECOND GRID
    # =====================================================
    left2, right2 = st.columns([1.1,1])
    # Transaction Preview
    with left2:
        st.markdown("##  Transaction Preview")
        preview_df = pd.DataFrame(
            [input_data[0]],
            columns=feature_columns
        )
        st.table(
            preview_df.style.format("{:.4f}")
        )
    # SHAP Explainability
    with right2:
        st.markdown("##  SHAP Explainability")
        try:
            explainer = shap.TreeExplainer(xgb)
            shap_values = explainer.shap_values(scaled)
            if isinstance(shap_values, list):
                shap_values = shap_values[0]
            shap_df = pd.DataFrame({
                "Feature": feature_columns,
                "SHAP Value": shap_values[0]
            })
            shap_df["Impact"] = shap_df["SHAP Value"].abs()
            shap_df = shap_df.sort_values(
                by="Impact",
                ascending=False
            ).head(10)
            st.bar_chart(
                shap_df.set_index("Feature")["Impact"],
                height=320
            )
        except Exception as e:
            st.warning(f"SHAP explanation unavailable: {e}")
    # =====================================================
    # FEATURE DISTRIBUTION
    # =====================================================
    st.markdown("##  Feature Distribution")
    comparison_df = pd.DataFrame({
        "Feature": feature_columns,
        "Value": input_data[0]
    })
    st.line_chart(
        comparison_df.set_index("Feature"),
        height=260
    )
# =====================================================
# NO OPTION SELECTED
# =====================================================
elif analyze:
    st.warning("Please select a transaction type first.")
# =====================================================
# FOOTER
# =====================================================
st.markdown("---")
st.caption(
    "Built using Streamlit, Machine Learning, Explainable AI and Ensemble Models."
)