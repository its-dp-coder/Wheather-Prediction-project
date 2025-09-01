import streamlit as st
import numpy as np
import pickle
import warnings
warnings.filterwarnings("ignore")

st.title("🌦 Weather Predictor")

st.write("Enter weather parameters below:")

# Input fields
precipitation = st.number_input("Precipitation (mm)", min_value=0.0, step=0.1)
max_temp = st.number_input("Max Temperature (°C)", step=0.1)
min_temp = st.number_input("Min Temperature (°C)", step=0.1)
wind = st.number_input("Wind Speed (km/h)", min_value=0.0, step=0.1)

btn = st.button("Predict")

if btn:
    try:
        # Load ML model
        model = pickle.load(open("wp.pkl", "rb"))

        # Prepare features
        features = np.array([[precipitation, max_temp, min_temp, wind]])

        # Predict
        prediction = model.predict(features)

        st.subheader("Prediction Result:")
        st.success(f"Predicted Weather: {prediction[0]}")

    except:
        st.error("⚠️ Model not found! Please train and save 'weather_model.pkl' first.")
