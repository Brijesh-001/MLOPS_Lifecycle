import streamlit as st
import joblib
import numpy as np

model = joblib.load("model/model.pkl")

st.title("📱 Mobile Price Prediction")

ram = st.slider("RAM (GB)", 1, 16)
battery = st.slider("Battery (mAh)", 1000, 7000)
display = st.slider("Display (inches)", 4.0, 7.5)
spec = st.slider("Spec Score", 50, 100)

if st.button("Predict Price"):
    data = np.array([[ram, battery, display, spec]])
    prediction = model.predict(data)
    st.success(f"Predicted Price: ₹{int(prediction[0])}")