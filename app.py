"""Streamlit front end for the trained NYC taxi fare ANN."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from datetime import datetime


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "ann_output_comple1"
MODEL_PATH = ARTIFACTS / "taxi_fare_ann.keras"
PREPROCESSOR_PATH = ARTIFACTS / "preprocessing_pipeline.pkl"

FEATURES = [
    "VendorID", "passenger_count", "trip_distance", "pickup_longitude",
    "pickup_latitude", "RateCodeID", "store_and_fwd_flag", "dropoff_longitude",
    "dropoff_latitude", "payment_type", "day_pickup", "hour_pickup",
    "minute_pickup", "second_pickup", "month_drop", "day_drop", "hour_drop",
    "minute_drop", "second_drop",
]


st.set_page_config(page_title="NYC Taxi Fare Estimator", page_icon="🚕", layout="centered")

st.markdown(
    """
    <style>
    :root {
      --taxi-yellow: #f4c542;
      --ink: #102033;
      --muted-ink: #52647a;
    }
    .stApp {
      background:
        radial-gradient(ellipse at 8% 12%, rgba(244, 197, 66, .20), transparent 30%),
        radial-gradient(ellipse at 92% 28%, rgba(44, 116, 160, .22), transparent 34%),
        radial-gradient(ellipse at 50% 100%, rgba(20, 47, 75, .34), transparent 52%),
        linear-gradient(140deg, #0c1623 0%, #142b40 52%, #111e2e 100%);
      background-attachment: fixed;
    }
    [data-testid="stHeader"] { background: transparent; }
    .main .block-container {
      max-width: 1080px;
      padding-top: 2.5rem;
      padding-bottom: 3rem;
    }
    h1, h2, h3, p, label, [data-testid="stMarkdownContainer"] {
      font-family: Inter, "Segoe UI", sans-serif;
    }
    h1 { letter-spacing: -.035em; font-weight: 760 !important; }
    h2, h3 { letter-spacing: -.02em; }
    .hero-kicker {
      display: inline-block;
      color: #f8d972;
      background: rgba(244, 197, 66, .11);
      border: 1px solid rgba(244, 197, 66, .25);
      border-radius: 999px;
      padding: .38rem .78rem;
      margin-bottom: .6rem;
      font-size: .78rem;
      font-weight: 700;
      letter-spacing: .1em;
      text-transform: uppercase;
    }
    div[data-testid="stForm"] {
      background: rgba(10, 22, 36, .58);
      border: 1px solid rgba(225, 236, 248, .15);
      border-radius: 22px;
      padding: 1.25rem 1.35rem 1rem;
      backdrop-filter: blur(18px);
      box-shadow: 0 22px 65px rgba(0, 0, 0, .24);
    }
    div[data-testid="stForm"] h2, div[data-testid="stForm"] h3 {
      color: #f4c542;
    }
    div[data-testid="stForm"] label { color: #e2e9f0; }
    div[data-testid="stForm"] input,
    div[data-testid="stForm"] [data-baseweb="select"] > div {
      background: rgba(255, 255, 255, .94);
      border-radius: 10px;
    }
    div[data-testid="stForm"] input,
    div[data-testid="stForm"] [data-baseweb="select"] input,
    div[data-testid="stForm"] [data-baseweb="select"] span,
    div[data-testid="stForm"] [data-baseweb="select"] div {
      color: #17283b !important;
      -webkit-text-fill-color: #17283b !important;
      caret-color: #17283b;
    }
    div[data-testid="stForm"] input::placeholder {
      color: #68798b !important;
      -webkit-text-fill-color: #68798b !important;
    }
    div[data-testid="stForm"] button[kind="primary"] {
      background: linear-gradient(100deg, #f4c542, #ffd96c);
      color: #1d2630;
      border: 0;
      border-radius: 11px;
      min-height: 2.8rem;
      font-weight: 750;
      box-shadow: 0 8px 24px rgba(244, 197, 66, .2);
    }
    div[data-testid="stForm"] button[kind="primary"]:hover {
      background: #ffe083;
      border: 0;
    }
    [data-testid="stMetric"] {
      background: rgba(12, 26, 42, .68);
      border: 1px solid rgba(244, 197, 66, .32);
      border-radius: 18px;
      padding: 1rem 1.25rem;
      backdrop-filter: blur(16px);
    }
    [data-testid="stMetricValue"] { color: #ffe083; }
    [data-testid="stAlert"] { border-radius: 14px; }
    hr { border-color: rgba(220, 232, 243, .18); }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="hero-kicker">NYC · Yellow Taxi · Fare Model</div>', unsafe_allow_html=True)

@st.cache_resource
def load_artifacts(artifact_version):
    """Load the trained Keras model and fitted sklearn preprocessing pipeline once."""
    if not MODEL_PATH.exists() or not PREPROCESSOR_PATH.exists():
        return None, None
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    return model, preprocessor


st.title("NYC Taxi Base Fare Estimator")
st.write(
    "Enter trip details to estimate the **base fare (`fare_amount`)**. "
    "The estimate excludes tips, tolls, taxes, and surcharges."
)

artifact_version = tuple(
    path.stat().st_mtime_ns if path.exists() else None
    for path in (MODEL_PATH, PREPROCESSOR_PATH)
)
model, preprocessor = load_artifacts(artifact_version)
if model is None:
    st.error("The trained model files are not present yet.")
    st.markdown(
        "Train the model first so these files exist:\n"
        "- `ann_output_comple1/taxi_fare_ann.keras`\n"
        "- `ann_output_comple1/preprocessing_pipeline.pkl`"
    )
    st.info(
        "Open `comple (1).ipynb` in VS Code, run the ANN cells and the final "
        "artifact-saving cell, then restart this app."
    )
    st.stop()

with st.form("trip_inputs"):
    st.subheader("Trip details")
    left, right = st.columns(2)
    with left:
        trip_distance = st.number_input("Trip distance (miles)", min_value=0.1, max_value=50.0, value=2.0, step=0.1)
        trip_minutes = st.number_input("Estimated trip duration (minutes)", min_value=1.0, max_value=180.0, value=15.0, step=1.0)
        passenger_count = st.number_input("Passengers", min_value=1, max_value=6, value=1, step=1)
        pickup_date = st.date_input("Pickup date", value=pd.Timestamp("2015-01-15").date())
        pickup_time = st.time_input("Pickup time", value=pd.Timestamp("12:00").time())
    with right:
        vendor_id = st.selectbox("Vendor ID", [1, 2])
        rate_code_id = st.selectbox("Rate code", [1, 2, 3, 4, 5, 6])
        store_flag = st.selectbox("Store and forward flag", ["N", "Y"])
        payment_type = st.selectbox(
            "Payment type", [1, 2, 3, 4],
            format_func=lambda code: {1: "Credit card", 2: "Cash", 3: "No charge", 4: "Dispute"}[code],
        )

    st.subheader("Pickup and drop-off coordinates")
    p1, p2 = st.columns(2)
    with p1:
        pickup_longitude = st.number_input("Pickup longitude", min_value=-74.5, max_value=-72.5, value=-73.9855, format="%.6f")
        pickup_latitude = st.number_input("Pickup latitude", min_value=40.0, max_value=41.5, value=40.7580, format="%.6f")
    with p2:
        dropoff_longitude = st.number_input("Drop-off longitude", min_value=-74.5, max_value=-72.5, value=-73.9851, format="%.6f")
        dropoff_latitude = st.number_input("Drop-off latitude", min_value=40.0, max_value=41.5, value=40.7484, format="%.6f")

    st.form_submit_button("Update estimate", type="primary")

pickup_datetime = datetime.combine(pickup_date, pickup_time)
dropoff_datetime = pickup_datetime + pd.to_timedelta(trip_minutes, unit="m")
row = pd.DataFrame([{
    "VendorID": vendor_id,
    "passenger_count": passenger_count,
    "trip_distance": trip_distance,
    "pickup_longitude": pickup_longitude,
    "pickup_latitude": pickup_latitude,
    "RateCodeID": rate_code_id,
    "store_and_fwd_flag": store_flag,
    "dropoff_longitude": dropoff_longitude,
    "dropoff_latitude": dropoff_latitude,
    "payment_type": payment_type,
    "day_pickup": pickup_datetime.day,
    "hour_pickup": pickup_datetime.hour,
    "minute_pickup": pickup_datetime.minute,
    "second_pickup": pickup_datetime.second,
    "month_drop": dropoff_datetime.month,
    "day_drop": dropoff_datetime.day,
    "hour_drop": dropoff_datetime.hour,
    "minute_drop": dropoff_datetime.minute,
    "second_drop": dropoff_datetime.second,
}], columns=FEATURES)

try:
    transformed = preprocessor.transform(row)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed, dtype=np.float32)
    prediction = float(np.asarray(model.predict(transformed, verbose=0)).reshape(-1)[0])
    if not np.isfinite(prediction):
        st.error("The model returned an invalid prediction. Check that the model artifacts match the training code.")
    elif prediction < 0:
        st.warning(f"The model predicted ${prediction:.2f}. Negative fares are not practical; review model quality before using this estimate.")
    else:
        st.metric("Estimated base fare", f"${prediction:.2f}")
        st.caption("This is a model estimate. Adjust the inputs and select **Update estimate** to recalculate.")
except Exception as exc:
    st.exception(exc)

st.divider()
st.caption(
    "This model uses an entered trip duration, payment type, and pickup/drop-off coordinates. "
    "It was trained on January 2015 trips and is a project estimate, not a current official fare quote."
)
