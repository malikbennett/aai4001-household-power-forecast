import pandas as pd
import requests
import streamlit as st
import os
from dotenv import load_dotenv

load_dotenv()

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/predict-csv")
# Page configuration
st.set_page_config(
    page_title="Smart Meter Load Forecaster",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Household Electricity 1-Hour Load Forecaster")
st.markdown(
    "Upload a **24-hour smart meter CSV** containing `timestamp` and `Global_active_power` data to predict electricity consumption for the next hour."
)

with st.sidebar:
    st.header("System Status")
    try:
        with st.spinner("Connecting to FastAPI backend (Render may take ~30s to wake up)..."):
            health = requests.get(f"{API_URL}/", timeout=60)
        backend_online = health.status_code == 200
    except requests.RequestException:
        backend_online = False

    if backend_online:
        st.sidebar.success("FastAPI Backend: Online")
    else:
        st.sidebar.warning("FastAPI Backend: Waking up or offline — refresh in 30s.")

    st.divider()
    st.caption("Model: Ridge Regression Pipeline (36 Engineered Features)")

# File uploader widget
uploaded_file = st.file_uploader(
    "Upload Smart Meter Telemetry (24-Row CSV)",
    type=["csv"],
)

if uploaded_file is not None:
    # Read CSV locally to preview the 24-hour trend
    df = pd.read_csv(uploaded_file)

    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("Past 24 Hours Meter Telemetry")
        if {"timestamp", "Global_active_power"}.issubset(df.columns):
            chart_df = df.copy()
            chart_df["timestamp"] = pd.to_datetime(chart_df["timestamp"])
            chart_df = chart_df.sort_values("timestamp").set_index("timestamp")
            st.line_chart(chart_df["Global_active_power"], y_label="Active Power (kW)")
        else:
            st.error("CSV must contain 'timestamp' and 'Global_active_power' columns.")

    with col2:
        st.subheader("Next-Hour Forecast")
        if st.button("Generate 1-Hour Forecast", type="primary", use_container_width=True):
            with st.spinner("Sending telemetry to FastAPI..."):
                # Send the raw file bytes as multipart/form-data to FastAPI
                files = {
                    "file": (uploaded_file.name, uploaded_file.getvalue(), "text/csv")
                }
                try:
                    response = requests.post(f"{API_URL}/predict-csv", files=files, timeout=10)

                    if response.status_code == 200:
                        result = response.json()
                        pred_kw = result["predicted_global_active_power_kw"]
                        latest_kw = result["latest_known_load_kw"]
                        delta_kw = round(pred_kw - latest_kw, 4)

                        st.metric(
                            label=f"Forecast for {result['forecast_target_timestamp']}",
                            value=f"{pred_kw:.3f} kW",
                            delta=f"{delta_kw:+.3f} kW vs. last hour",
                        )
                        st.info(
                            f"**Latest Meter Reading:** {latest_kw:.3f} kW "
                            f"at `{result['latest_meter_reading_timestamp']}`"
                        )
                    else:
                        st.error(f"API Error ({response.status_code}): {response.json().get('detail', response.text)}")

                except requests.exceptions.ConnectionError:
                    st.error("Could not connect to API")

    with st.expander("View Raw 24-Hour CSV Data"):
        st.dataframe(df, use_container_width=True)
