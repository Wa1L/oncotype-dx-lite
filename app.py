# app.py
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go

# Ensure model is cached so it doesn't reload on every input change
@st.cache_resource
def load_saved_model():
    with open('cox_model.pkl', 'rb') as f:
        return pickle.load(f)

try:
    model = load_saved_model()
except FileNotFoundError:
    st.error("Model file 'cox_model.pkl' not found. Please run 'train.py' first.")
    st.stop()

# Page configuration
st.set_page_config(page_title="Oncotype DX Lite", layout="wide")

st.title("🧬 Oncotype DX Lite")
st.markdown("""
This tool uses a machine learning survival analysis model (Cox Proportional Hazards) trained on TCGA Breast Cancer (BRCA) genomic and clinical profiles.
**Note:** This is a simplified educational tool and is not intended for official clinical decision-making.
""")

# Sidebar inputs
st.sidebar.header("Clinical & Genomic Inputs")

st.sidebar.subheader("Clinical Parameters")
age = st.sidebar.slider("Age at Diagnosis", min_value=20, max_value=90, value=55, step=1)
tumor_stage = st.sidebar.selectbox("Tumor Stage", options=[1, 2, 3, 4], format_func=lambda x: f"Stage {x}")

st.sidebar.subheader("Genomic Z-Scores")
st.sidebar.markdown(
    "<small>Z-scores reflect expression relative to a diploid tumor group. 0 indicates standard median expression.</small>", 
    unsafe_allow_html=True
)

esr1 = st.sidebar.slider("ESR1 (Hormone Pathway)", -4.0, 4.0, 0.0, 0.1)
pgr = st.sidebar.slider("PGR (Hormone Pathway)", -4.0, 4.0, 0.0, 0.1)
erbb2 = st.sidebar.slider("ERBB2 (HER2 Target)", -4.0, 4.0, 0.0, 0.1)
mki67 = st.sidebar.slider("MKI67 (Cell Division Index)", -4.0, 4.0, 0.0, 0.1)
aurka = st.sidebar.slider("AURKA (Mitotic Regulator)", -4.0, 4.0, 0.0, 0.1)

# Compile inputs to match training dataframe configuration
user_features = pd.DataFrame({
    'AGE': [age],
    'TUMOR_STAGE': [tumor_stage],
    'ESR1': [esr1],
    'PGR': [pgr],
    'ERBB2': [erbb2],
    'MKI67': [mki67],
    'AURKA': [aurka]
})

# Calculate predictions
# predict_survival_function returns survival probability curves indexed by months
survival_curve = model.predict_survival_function(user_features)
survival_curve.index = survival_curve.index / 12.0  # Convert timeline scale to years

# Find survival probability closest to 5 years (60 months)
idx_5_yr = np.abs(survival_curve.index - 5.0).argmin()
prob_5_yr = survival_curve.iloc[idx_5_yr, 0]

# UI layout split
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Prognosis Evaluation")
    st.metric(
        label="Predicted 5-Year Survival Probability",
        value=f"{prob_5_yr * 100:.1f}%"
    )
    
    # Establish arbitrary thresholds based on survival distributions
    if prob_5_yr >= 0.85:
        st.success("Low Prognostic Risk Group")
    elif prob_5_yr >= 0.60:
        st.warning("Intermediate Prognostic Risk Group")
    else:
        st.error("High Prognostic Risk Group")
        
    st.markdown("""
    **General Risk Interpretations:**
    * **Low Risk Group (≥ 85%)**: Characteristic of tumors with strong hormone receptor expressions (ESR1, PGR) and low mitotic markers.
    * **Intermediate Risk Group (60% - 84%)**: Often seen with elevated clinical stages or moderate proliferative metrics.
    * **High Risk Group (< 60%)**: Strong correlation with advanced stage, high mitotic rates (MKI67, AURKA), or depressed receptor expressions.
    """)

with col2:
    st.subheader("10-Year Predicted Survival Curve")
    
    # Plotly dynamic plot construction
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=survival_curve.index,
        y=survival_curve.iloc[:, 0],
        mode='lines',
        name='Survival Probability',
        line=dict(color='#ff4b4b', width=3)
    ))
    
    # Add coordinates marking 5-year point
    fig.add_shape(
        type="line", x0=5, y0=0, x1=5, y1=prob_5_yr,
        line=dict(color="gray", width=1, dash="dash")
    )
    fig.add_shape(
        type="line", x0=0, y0=prob_5_yr, x1=5, y1=prob_5_yr,
        line=dict(color="gray", width=1, dash="dash")
    )
    
    fig.update_layout(
        xaxis_title="Years Post Diagnosis",
        yaxis_title="Probability of Survival",
        yaxis=dict(range=[0, 1.05]),
        xaxis=dict(range=[0, 10]),
        height=400,
        template='plotly_white',
        margin=dict(l=10, r=10, t=10, b=10)
    )
    
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
with st.expander("Biological Significance of Selected Biomarkers"):
    st.markdown("""
    * **ESR1 (Estrogen Receptor 1)**: Primary pathway element for Estrogen-driven cellular growth. Tumors with elevated expression generally indicate Luminal subtypes, which often respond to targeted therapies (like Tamoxifen) and maintain better overall baseline prognosis.
    * **PGR (Progesterone Receptor)**: Functional down-stream output of Estrogen Receptor signaling. Its presence validates a fully intact hormone-responsive pathway, reflecting lower overall baseline risk.
    * **ERBB2 (HER2)**: An oncogene driving aggressive tumor proliferation when amplified. High ERBB2 levels imply a HER2-positive subtype. Historically aggressive, but highly treatable with HER2-targeted agents (e.g., Trastuzumab).
    * **MKI67 (Ki-67)**: Classic clinical marker tracking tumor division rates. High levels signal high tumor grading and rapid recurrence profiles.
    * **AURKA (Aurora Kinase A)**: Key mitotic cell cycle regulator. High expression leads to chromosomal instability and is associated with more aggressive tumor types and poorer survival outcomes.
    """)