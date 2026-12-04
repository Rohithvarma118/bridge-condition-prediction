
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Bridge Condition Prediction",
    page_icon="🌉",
    layout="centered"
)

# Load trained ML pipeline
MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "bridge_condition_final_model.pkl"
)

def add_bridge_features(X):
    X = X.copy()
    cols = {c.lower(): c for c in X.columns}
    age = cols["age_of_bridge"]
    traffic = cols["traffic_volume"]

    X["age_traffic_interaction"] = X[age] * X[traffic]
    X["traffic_per_age"] = X[traffic] / (X[age] + 1)

    return X

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# Application title
st.title("🌉 Bridge Condition Prediction")
st.write(
    "Enter bridge details to predict its condition."
)

st.divider()

# User inputs
st.subheader("Enter Bridge Details")

age = st.number_input(
    "Age of Bridge (years)",
    min_value=0,
    max_value=500,
    value=20
)

traffic = st.number_input(
    "Traffic Volume",
    min_value=0,
    value=1000
)

material = st.text_input(
    "Material Type",
    placeholder="Enter the material used"
)

maintenance = st.text_input(
    "Maintenance Level",
    placeholder="Enter the maintenance level"
)

# Prediction button
if st.button("Predict Bridge Condition"):

    if not material.strip() or not maintenance.strip():
        st.error("Please enter all bridge details.")

    else:
        input_data = pd.DataFrame({
            "age_of_bridge": [age],
            "traffic_volume": [traffic],
            "material_type": [material.strip()],
            "maintenance_level": [maintenance.strip()]
        })

        prediction = model.predict(input_data)[0]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.success("Bridge Condition: GOOD")
        else:
            st.error("Bridge Condition: POOR")

        st.write("Prediction completed successfully.")

        with st.expander("View Submitted Details"):
            st.dataframe(input_data)
