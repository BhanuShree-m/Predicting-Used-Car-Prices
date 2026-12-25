from pathlib import Path
import sys
import json
import streamlit as st
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.predict import load_model, predict_price
from src.data import load_clean_data, DEFAULT_INPUT

st.set_page_config(page_title="Used Car Price Estimator", page_icon="🚗", layout="centered")
st.title("Used Car Price Estimator")
st.caption("A machine-learning estimate of a used-car listing price in Indian rupees. Not a professional valuation.")

@st.cache_resource
def get_model():
    return load_model()

@st.cache_data
def get_options():
    df = load_clean_data(DEFAULT_INPUT)
    def options(col):
        return sorted(df[col].dropna().astype(str).unique().tolist())
    return df, {c: options(c) for c in ["Company", "Model", "FuelType", "TransmissionType", "Owner"]}

try:
    df, choices = get_options()
    model = get_model()
except Exception as exc:
    st.error(f"The app could not load the data or trained model: {exc}")
    st.info("From the project root, run `python -m src.train`, then restart Streamlit.")
    st.stop()

with st.form("car_inputs"):
    col1, col2 = st.columns(2)
    with col1:
        company = st.selectbox("Brand", choices["Company"])
        models = sorted(df.loc[df["Company"].astype(str) == company, "Model"].dropna().astype(str).unique().tolist())
        model_name = st.selectbox("Model", models or choices["Model"])
        year = st.number_input("Model year", min_value=1980, max_value=2026, value=2018, step=1)
        km = st.number_input("Kilometres driven", min_value=0, max_value=1_000_000, value=50000, step=1000)
    with col2:
        fuels = choices["FuelType"] or ["PETROL"]
        fuel = st.selectbox("Fuel type", fuels)
        transmissions = choices["TransmissionType"] or ["Manual"]
        transmission = st.selectbox("Transmission", transmissions)
        owners = choices["Owner"] or ["1st Owner"]
        owner = st.selectbox("Ownership", owners)
    asking = st.number_input("Seller's asking price (₹, optional — enter 0 to skip)", min_value=0, max_value=100_000_000, value=0, step=10000)
    submitted = st.form_submit_button("Estimate price", type="primary")

if submitted:
    payload = {"Company": company, "Model": model_name, "FuelType": fuel, "TransmissionType": transmission, "Owner": owner, "Kilometer": km, "ModelYear": year}
    estimate = predict_price(payload, model=model)
    st.subheader("Estimated listing price")
    st.metric("Model estimate", f"₹{estimate:,.0f}")
    st.caption("This is a point estimate. This version does not provide a calibrated prediction interval.")
    if asking > 0:
        delta = asking - estimate
        if asking < estimate * 0.90:
            label = "Below estimate — investigate further"
        elif asking > estimate * 1.10:
            label = "Above estimate — compare alternatives"
        else:
            label = "Close to estimate"
        st.write(f"**Asking-price comparison:** {label}")
        st.write(f"Asking price differs from the estimate by ₹{delta:,.0f}.")
        st.caption("This simple comparison is not a guarantee that a listing is a good deal or overpriced.")
