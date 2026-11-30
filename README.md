# Household Power Consumption Forecaster

Final project for **AAI4001 – Supervised Machine Learning**.

The goal here is to predict the next hour's household electricity usage (`Global_active_power` in kW) using the past 24 hours of smart meter readings. Instead of just leaving the model in a notebook, we built a FastAPI backend that takes a 24-row CSV of recent readings, builds the 36 lag/rolling/time featuresy, and sends the forecast to a Streamlit dashboard.

## Group Members

| Name               | ID      |
| :----------------- | :------ |
| Malik Bennett      | 2404813 |
| Renae Bailey       | 2305814 |
| Kenisha Stephenson | 2306684 |
| Nathaniel Williams | 2304916 |

## Project Files

```text
aai4001-household-power-forecast/
├── app/
│   ├── AAI4001_FinalProject_GroupX_fastapi.py
│   └── AAI4001_FinalProject_GroupX_frontend.py
├── data/
│   ├── household_power_consumption.zip
│   ├── smart_meter_24h_sample.csv
│   ├── smart_meter_24h_sample_2.csv
│   └── smart_meter_24h_sample_3.csv
├── models/
│   └── AAI4001_FinalProject_GroupX_pipeline.joblib
├── notebooks/
│   └── AAI4001_FinalProject_GroupX_IndustrialML.ipynb
├── report/
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Dataset

Individual Household Electric Power Consumption dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption). Resampled from 1-minute intervals to hourly averages, with 24 lag features, rolling means/stds (3h, 6h, 12h, 24h), and calendar features.

## Setup & Running Locally

1. **Clone and install dependencies:**

   ```bash
   git clone https://github.com/malikbennett/aai4001-household-power-forecast.git
   cd aai4001-household-power-forecast
   pip install -r requirements.txt
   ```

2. **Start the FastAPI backend (Terminal 1):**

   ```bash
   uvicorn app.AAI4001_FinalProject_GroupX_fastapi:app --reload
   ```

   Runs at `http://127.0.0.1:8000` (API docs at `/docs`).

3. **Start the Streamlit frontend (Terminal 2):**
   ```bash
   streamlit run app/AAI4001_FinalProject_GroupX_frontend.py
   ```
   Opens at `http://localhost:8501`.

## How to Use

1. Upload a 24-row CSV containing `timestamp` and `Global_active_power` (representing the last 24 hours from a smart meter).
2. Click **Generate 1-Hour Forecast**.
3. The app sends the CSV to the `/predict-csv` endpoint, computes the 36 features, and returns the predicted kW usage for the 25th hour.
