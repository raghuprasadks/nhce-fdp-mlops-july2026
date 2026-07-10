import os
import requests
import streamlit as st

st.set_page_config(page_title="MLflow Regression UI", layout="centered")
st.title("MLflow Regression Model UI")
st.write("Use this interface to send input to the registered MLflow model through the API.")

FEATURES_BY_DATASET = {
    "California Housing": [
        "MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population",
        "AveOccup", "Latitude", "Longitude"
    ],
    "Boston Housing": [
        "CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM", "AGE", "DIS", "RAD", "TAX",
        "PTRATIO", "B", "LSTAT"
    ],
}

API_BASE_URL = os.getenv("API_URL", "http://127.0.0.1:5001")
API_PREDICT_URL = f"{API_BASE_URL}/predict"
API_HEALTH_URL = f"{API_BASE_URL}/health"


@st.cache_data(show_spinner=False)
def get_model_info():
    response = requests.get(API_HEALTH_URL, timeout=10)
    response.raise_for_status()
    return response.json()


try:
    model_info = get_model_info()
    st.success("Connected to MLflow model API")
    st.subheader("Registered model")
    col1, col2, col3 = st.columns(3)
    col1.metric("Status", model_info.get("status", "unknown"))
    col2.metric("Model name", model_info.get("model_name", "unknown"))
    col3.metric("Version", model_info.get("model_version", "unknown"))
except Exception as exc:
    st.error(f"Could not reach the API: {exc}")
    st.caption("Start the API first with: python 8_mlflow_registered_model_api.py")
    st.stop()

selected_dataset = st.selectbox("Dataset", list(FEATURES_BY_DATASET.keys()))
feature_names = FEATURES_BY_DATASET[selected_dataset]

with st.form("prediction_form"):
    values = []
    for feature in feature_names:
        value = st.number_input(feature, value=0.0, format="%.6f")
        values.append(value)

    submitted = st.form_submit_button("Predict")

if submitted:
    payload = {"feature_names": feature_names, "features": [values]}
    try:
        response = requests.post(API_PREDICT_URL, json=payload, timeout=10)
        response.raise_for_status()
        result = response.json()
        st.success("Prediction successful")
        st.write(result)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
