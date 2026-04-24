import streamlit as st
import joblib
import numpy as np
import pandas as pd
import plotly.express as px

# -----------------------------
# LOAD MODEL FILES
# -----------------------------
import os

# Set paths based on current directory to ensure it works properly
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_dir = os.path.join(base_dir, "saved_models")
data_dir = os.path.join(base_dir, "data")

model = joblib.load(os.path.join(model_dir, "model.pkl"))
scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))
feature_cols = joblib.load(os.path.join(model_dir, "features.pkl"))

st.title("📱 Mobile Price Prediction")

# -----------------------------
# USER INPUT SECTION
# -----------------------------
st.header("Enter Mobile Specifications")

ram = st.slider("RAM (GB)", 1, 16)
battery = st.slider("Battery (mAh)", 1000, 7000)
display = st.slider("Display (inches)", 4.0, 7.5)
spec = st.slider("Spec Score", 50, 100)
rating = st.slider("Rating", 1.0, 5.0)
storage = st.slider("Inbuilt Memory (GB)", 16, 512)
charging = st.slider("Fast Charging (W)", 10, 120)
android = st.slider("Android Version", 5.0, 14.0)

company = st.selectbox("Company", ["Samsung", "Other"])

# -----------------------------
# PREDICTION
# -----------------------------
if st.button("Predict Price"):

    # Base input
    input_dict = {
        'Rating': rating,
        'Spec_score': spec,
        'Ram': ram,
        'Battery': battery,
        'Display': display,
        'Inbuilt_memory': storage,
        'fast_charging': charging,
        'Android_version': android
    }

    input_df = pd.DataFrame([input_dict])

    # Add missing columns (important for matching model)
    for col in feature_cols:
        if col not in input_df.columns:
            input_df[col] = 0

    # Handle company encoding
    if company != "Samsung":
        col_name = f"company_{company}"
        if col_name in input_df.columns:
            input_df[col_name] = 1

    # Reorder columns
    input_df = input_df[feature_cols]

    # Scale
    input_scaled = scaler.transform(input_df)

    # Predict
    prediction = model.predict(input_scaled)

    st.success(f"💰 Predicted Price: ₹{int(prediction[0])}")

# -----------------------------
# INTERACTIVE VISUALIZATION 🔥
# -----------------------------
st.header("📊 Data Visualization")

df = pd.read_csv(os.path.join(data_dir, "mobile_data.csv"))

# Minimal cleaning for plots
df['Price'] = df['Price'].str.replace(',', '').astype(float)
df['Ram'] = df['Ram'].str.extract(r'(\d+)').astype(float)
df['Battery'] = df['Battery'].str.extract(r'(\d+)').astype(float)
df['Display'] = df['Display'].str.extract(r'(\d+\.?\d*)').astype(float)

plot_type = st.selectbox("Choose Plot", [
    "RAM vs Price",
    "Battery vs Price",
    "Display vs Price",
    "Spec Score vs Price",
    "Rating vs Price"
])

if plot_type == "RAM vs Price":
    fig = px.scatter(df, x="Ram", y="Price", title="RAM vs Price")
    st.plotly_chart(fig)

elif plot_type == "Battery vs Price":
    fig = px.scatter(df, x="Battery", y="Price", title="Battery vs Price")
    st.plotly_chart(fig)

elif plot_type == "Display vs Price":
    fig = px.scatter(df, x="Display", y="Price", title="Display vs Price")
    st.plotly_chart(fig)

elif plot_type == "Spec Score vs Price":
    fig = px.scatter(df, x="Spec_score", y="Price", title="Spec Score vs Price")
    st.plotly_chart(fig)

elif plot_type == "Rating vs Price":
    fig = px.scatter(df, x="Rating", y="Price", title="Rating vs Price")
    st.plotly_chart(fig)