import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf


# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="ChurnSense | Customer Churn Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# Custom styling
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 8% 2%, rgba(59,130,246,.12), transparent 26%),
            radial-gradient(circle at 95% 8%, rgba(16,185,129,.10), transparent 24%),
            #0b1220;
        color: #edf2f7;
    }

    [data-testid="stHeader"] {
        background: rgba(11,18,32,.75);
    }

    [data-testid="stSidebar"] {
        background: #101b2d;
        border-right: 1px solid rgba(148,163,184,.14);
    }

    .hero {
        padding: 1.7rem 1.9rem;
        border: 1px solid rgba(148,163,184,.18);
        border-radius: 24px;
        background: linear-gradient(120deg, rgba(30,58,138,.42), rgba(15,118,110,.20));
        box-shadow: 0 18px 50px rgba(0,0,0,.20);
        margin-bottom: 1.4rem;
    }

    .eyebrow {
        color: #93c5fd;
        text-transform: uppercase;
        letter-spacing: .16em;
        font-size: .72rem;
        font-weight: 700;
        margin-bottom: .65rem;
    }

    .hero h1 {
        font-family: 'Manrope', sans-serif;
        color: #f8fafc;
        font-size: clamp(2rem, 4vw, 3.1rem);
        line-height: 1.1;
        margin: 0 0 .7rem 0;
        font-weight: 800;
    }

    .hero p {
        color: #cbd5e1;
        font-size: 1rem;
        max-width: 760px;
        margin: 0;
        line-height: 1.65;
    }

    .section-title {
        color: #f1f5f9;
        font-family: 'Manrope', sans-serif;
        font-size: 1.15rem;
        font-weight: 750;
        margin: .4rem 0 .25rem 0;
    }

    .section-subtitle {
        color: #94a3b8;
        font-size: .88rem;
        margin-bottom: 1rem;
    }

    div[data-testid="stForm"] {
        border: 1px solid rgba(148,163,184,.18);
        border-radius: 20px;
        padding: 1.25rem 1.35rem 1.1rem 1.35rem;
        background: rgba(15,23,42,.78);
    }

    div[data-testid="stMetric"] {
        background: rgba(15,23,42,.82);
        border: 1px solid rgba(148,163,184,.16);
        border-radius: 18px;
        padding: 1rem 1.1rem;
    }

    div[data-testid="stMetricLabel"] {
        color: #94a3b8;
    }

    div[data-testid="stMetricValue"] {
        color: #f8fafc;
    }

    .result-card {
        border-radius: 20px;
        padding: 1.25rem 1.4rem;
        border: 1px solid rgba(148,163,184,.18);
        background: rgba(15,23,42,.86);
        margin-top: .8rem;
    }

    .result-high {
        border-left: 5px solid #fb7185;
    }

    .result-low {
        border-left: 5px solid #34d399;
    }

    .small-muted {
        color: #94a3b8;
        font-size: .84rem;
    }

    .footer {
        color: #64748b;
        text-align: center;
        font-size: .78rem;
        padding: 2rem 0 .5rem 0;
    }

    .stButton > button, div[data-testid="stFormSubmitButton"] > button {
        border: 0;
        border-radius: 12px;
        min-height: 3rem;
        font-weight: 700;
        color: white;
        background: linear-gradient(90deg, #2563eb, #0d9488);
        width: 100%;
        transition: .2s ease;
    }

    .stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {
        border: 0;
        filter: brightness(1.12);
        transform: translateY(-1px);
    }

    label, p, span {
        color: inherit;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Artifact loading
# Keep these files in the same folder as app.py
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "churn_model.keras"
SCALER_PATH = BASE_DIR / "scaler.pkl"
FEATURES_PATH = BASE_DIR / "feature_columns.pkl"


@st.cache_resource
def load_artifacts():
    missing = [
        path.name for path in (MODEL_PATH, SCALER_PATH, FEATURES_PATH)
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing required file(s): "
            + ", ".join(missing)
            + ". Place app.py, churn_model.keras, scaler.pkl, and "
              "feature_columns.pkl in the same project folder."
        )

    trained_model = tf.keras.models.load_model(MODEL_PATH)
    fitted_scaler = joblib.load(SCALER_PATH)
    feature_names = joblib.load(FEATURES_PATH)

    return trained_model, fitted_scaler, feature_names


# ---------------------------------------------------------
# Header
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">AI-powered customer analytics</div>
        <h1>ChurnSense</h1>
        <p>
            Explore customer details and estimate the likelihood of churn
            using a trained Artificial Neural Network.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## 📊 ChurnSense")
    st.caption("Customer churn prediction")
    st.divider()
    st.markdown("### How it works")
    st.markdown(
        """
        1. Enter a customer's profile.
        2. The app prepares the same 11 model features used during training.
        3. The saved scaler transforms the inputs.
        4. The trained ANN estimates churn probability.
        """
    )
    st.divider()
    st.markdown("### Model information")
    st.markdown(
        """
        - **Model:** Artificial Neural Network
        - **Framework:** TensorFlow / Keras
        - **Task:** Binary classification
        - **Output:** Churn probability
        """
    )
    st.caption("Educational project based on the Churn_Modelling dataset.")


# ---------------------------------------------------------
# Load model and preprocessing objects
# ---------------------------------------------------------
try:
    model, scaler, feature_columns = load_artifacts()
except Exception as exc:
    st.error(f"Could not load the model files: {exc}")
    st.info(
        "Check that all three saved files are in the same folder as app.py."
    )
    st.stop()


# Expected feature names based on the notebook's preprocessing.
# The saved feature_columns.pkl remains the source of truth for ordering.
expected_features = [
    "CreditScore",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
    "Geography_France",
    "Geography_Germany",
    "Geography_Spain",
    "Gender_Female",
    "Gender_Male",
]

if list(feature_columns) != expected_features:
    st.warning(
        "The saved feature order differs from the expected order in this app. "
        "The app will use your saved feature_columns.pkl order, but verify "
        "that it matches the columns used when training the model."
    )

if len(feature_columns) != int(model.input_shape[-1]):
    st.error(
        f"Feature mismatch: the saved model expects {model.input_shape[-1]} "
        f"features, but feature_columns.pkl contains {len(feature_columns)}."
    )
    st.stop()


# ---------------------------------------------------------
# Input form
# Age and Tenure are intentionally not included because
# the notebook excluded them from X before training.
# ---------------------------------------------------------
st.markdown('<div class="section-title">Customer profile</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-subtitle">Enter the details below, then run the prediction.</div>',
    unsafe_allow_html=True,
)

with st.form("customer_churn_form"):
    st.markdown("#### 🧾 Account and financial details")
    col1, col2, col3 = st.columns(3)

    with col1:
        credit_score = st.number_input(
            "Credit score",
            min_value=300,
            max_value=900,
            value=650,
            step=1,
            help="Customer's credit score.",
        )

    with col2:
        balance = st.number_input(
            "Account balance",
            min_value=0.0,
            max_value=300000.0,
            value=75000.0,
            step=1000.0,
            help="Customer's account balance.",
        )

    with col3:
        estimated_salary = st.number_input(
            "Estimated salary",
            min_value=0.0,
            max_value=300000.0,
            value=100000.0,
            step=1000.0,
            help="Estimated annual salary.",
        )

    st.markdown("#### 🏦 Customer relationship")
    col4, col5, col6 = st.columns(3)

    with col4:
        geography = st.selectbox(
            "Geography",
            ["France", "Germany", "Spain"],
        )

    with col5:
        gender = st.selectbox(
            "Gender",
            ["Female", "Male"],
        )

    with col6:
        num_products = st.selectbox(
            "Number of products",
            [1, 2, 3, 4],
            index=0,
        )

    col7, col8 = st.columns(2)
    with col7:
        has_credit_card = st.selectbox(
            "Has credit card?",
            ["Yes", "No"],
        )

    with col8:
        is_active_member = st.selectbox(
            "Active member?",
            ["Yes", "No"],
        )

    st.markdown("")
    submitted = st.form_submit_button(
        "✨ Predict customer churn",
        use_container_width=True,
    )


# ---------------------------------------------------------
# Prediction
# ---------------------------------------------------------
if submitted:
    # Build all features using the exact dummy-column names
    # created in the training notebook.
    input_data = {
        "CreditScore": float(credit_score),
        "Balance": float(balance),
        "NumOfProducts": int(num_products),
        "HasCrCard": 1 if has_credit_card == "Yes" else 0,
        "IsActiveMember": 1 if is_active_member == "Yes" else 0,
        "EstimatedSalary": float(estimated_salary),
        "Geography_France": 1 if geography == "France" else 0,
        "Geography_Germany": 1 if geography == "Germany" else 0,
        "Geography_Spain": 1 if geography == "Spain" else 0,
        "Gender_Female": 1 if gender == "Female" else 0,
        "Gender_Male": 1 if gender == "Male" else 0,
    }

    # Reorder columns to exactly match the model's training order.
    input_df = pd.DataFrame([input_data]).reindex(
        columns=feature_columns,
        fill_value=0,
    )

    # Apply the already-fitted scaler. Do NOT fit it again here.
    input_scaled = scaler.transform(input_df)

    # Model output is the probability of class 1 (Exited).
    probability = float(np.asarray(model.predict(input_scaled, verbose=0)).reshape(-1)[0])
    probability = float(np.clip(probability, 0.0, 1.0))

    prediction = 1 if probability >= 0.5 else 0

    st.divider()
    st.markdown(
        '<div class="section-title">Prediction result</div>',
        unsafe_allow_html=True,
    )

    metric1, metric2 = st.columns(2)
    metric1.metric("Estimated churn probability", f"{probability:.1%}")
    metric2.metric(
        "Model prediction",
        "Likely to churn" if prediction == 1 else "Likely to stay",
    )

    st.progress(probability)

    if prediction == 1:
        st.markdown(
            f"""
            <div class="result-card result-high">
                <h3 style="color:#fda4af; margin:0 0 .4rem 0;">
                    ⚠️ Higher churn likelihood
                </h3>
                <p style="color:#e2e8f0; margin:0;">
                    The model estimates a <b>{probability:.1%}</b> probability
                    that this customer will leave.
                </p>
                <p class="small-muted" style="margin:.65rem 0 0 0;">
                    Consider reviewing the customer's experience and offering
                    appropriate support or retention options.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="result-card result-low">
                <h3 style="color:#6ee7b7; margin:0 0 .4rem 0;">
                    ✅ Lower churn likelihood
                </h3>
                <p style="color:#e2e8f0; margin:0;">
                    The model estimates a <b>{probability:.1%}</b> probability
                    that this customer will leave.
                </p>
                <p class="small-muted" style="margin:.65rem 0 0 0;">
                    Continue monitoring the relationship and maintaining
                    a positive customer experience.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander("View the model input features"):
        st.dataframe(input_df, use_container_width=True)
        st.caption(
            "These are the 11 encoded features supplied to the saved scaler "
            "and ANN. Age and Tenure are omitted because they were excluded "
            "from the training features in the notebook."
        )

    st.caption(
        "The 0.50 cutoff is a default classification threshold. "
        "This prediction is an estimate from the trained model, not a guarantee."
    )


# ---------------------------------------------------------
# Footer
# ---------------------------------------------------------
st.markdown(
    """
    <div class="footer">
        Built with Streamlit, TensorFlow &amp; Keras · ChurnSense
        <br>
        For learning and demonstration purposes.
    </div>
    """,
    unsafe_allow_html=True,
)
