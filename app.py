import streamlit as st
import pandas as pd
import joblib

# Load model and objects
model = joblib.load("heart_model.pkl")

columns = joblib.load("columns.pkl")

st.set_page_config(page_title="Heart Disease Predictor", layout="centered")

st.title(" Heart Disease Prediction")

# Input fields
age = st.number_input("Age", 1, 120, 40)
sex = st.selectbox("Sex", ["M", "F"])
chest = st.selectbox("Chest Pain Type", ["ATA", "NAP", "ASY", "TA"])
bp = st.number_input("Resting BP", 50, 250, 120)
chol = st.number_input("Cholesterol", 0, 700, 200)
fbs = st.selectbox("Fasting Blood Sugar", [0, 1])
ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
maxhr = st.number_input("Max Heart Rate", 50, 250, 150)
angina = st.selectbox("Exercise Angina", ["Y", "N"])
oldpeak = st.number_input("Oldpeak", 0.0, 10.0, 1.0)
slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

# Predict button
if st.button("Predict"):

    sample = pd.DataFrame({
        "Age": [age],
        "Sex": [sex],
        "ChestPainType": [chest],
        "RestingBP": [bp],
        "Cholesterol": [chol],
        "FastingBS": [fbs],
        "RestingECG": [ecg],
        "MaxHR": [maxhr],
        "ExerciseAngina": [angina],
        "Oldpeak": [oldpeak],
        "ST_Slope": [slope]
    })

    # Encode input
    sample = pd.get_dummies(sample)
    sample = sample.reindex(columns=columns, fill_value=0)



    # Prediction
    prediction = model.predict(sample)

    if prediction[0] == 1:
        st.error("Prediction: Heart Disease Detected")
    else:
        st.success("Prediction: No Heart Disease")