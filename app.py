import streamlit as st
import pandas as pd
import pickle
import numpy as np
from PIL import Image

# ---------------------------
# Load model and encoders
# ---------------------------
with open("obesity_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("encoders.pkl", "rb") as f:
    encoders = pickle.load(f)

# ---------------------------
# Streamlit UI Setup
# ---------------------------
st.set_page_config(page_title="Obesity Prediction System", layout="wide")

# Background Styling
page_bg_img = """
<style>
[data-testid="stAppViewContainer"] {
    background-image: url("https://img.freepik.com/free-photo/healthy-lifestyle-fitness-food-background_1150-39574.jpg");
    background-size: cover;
    background-repeat: no-repeat;
    background-attachment: fixed;
}

[data-testid="stHeader"] {
    background: rgba(0, 0, 0, 0);
}

.stApp {
    background: rgba(255, 255, 255, 0.85);
    border-radius: 20px;
    padding: 25px;
}

h1, h3, h4, label, p {
    color: #0b2239 !important;
    font-weight: 700;
}

.stSelectbox label, .stSlider label, .stNumberInput label {
    font-size: 18px !important;
    color: #0b2239 !important;
    font-weight: 600 !important;
}

.stButton>button {
    background-color: #0077b6;
    color: white;
    font-size: 18px;
    font-weight: 600;
    border-radius: 10px;
    padding: 10px 24px;
    border: none;
}

.stButton>button:hover {
    background-color: #023e8a;
    color: white;
}
</style>
"""
st.markdown(page_bg_img, unsafe_allow_html=True)

# Title
st.title("🏋️‍♀️ Obesity Prediction System")
st.markdown("### Analyze your lifestyle habits and predict your **obesity risk level** using machine learning.")

# ---------------------------
# Input Form
# ---------------------------
with st.form("input_form"):
    col1, col2 = st.columns(2)

    with col1:
        Gender = st.selectbox("Gender", ["Male", "Female"])
        Age = st.slider("Age", 10, 80, 25)
        Height = st.number_input("Height (in meters)", min_value=1.0, max_value=2.5, value=1.7, step=0.01)
        Weight = st.number_input("Weight (in kg)", min_value=30.0, max_value=200.0, value=70.0, step=0.5)
        family_history_with_overweight = st.selectbox("Family History with Overweight", ["yes", "no"])
        FAVC = st.selectbox("Do you eat high-calorie food frequently?", ["yes", "no"])
        FCVC = st.slider("Frequency of Vegetable Consumption", 1, 3, 2)

    with col2:
        NCP = st.slider("Number of main meals", 1, 4, 3)
        CAEC = st.selectbox("Food consumption between meals", ["no", "Sometimes", "Frequently", "Always"])
        SMOKE = st.selectbox("Do you smoke?", ["yes", "no"])
        CH2O = st.slider("Water intake (liters/day)", 1, 3, 2)
        SCC = st.selectbox("Do you monitor calories?", ["yes", "no"])
        FAF = st.slider("Physical activity frequency", 0, 3, 2)
        TUE = st.slider("Time using technology devices (hours/day)", 0, 2, 1)
        CALC = st.selectbox("Do you consume alcohol?", ["no", "Sometimes", "Frequently", "Always"])
        MTRANS = st.selectbox("Transportation used", ["Walking", "Bike", "Public_Transportation", "Automobile", "Motorbike"])

    submitted = st.form_submit_button("🔍 Predict Obesity Level")

# ---------------------------
# Prediction Logic
# ---------------------------
if submitted:
    try:
        # Calculate BMI (for user display)
        bmi = Weight / (Height ** 2)
        st.info(f"📏 Calculated BMI: **{bmi:.2f}**")

        # Create DataFrame (16 features)
        input_data = pd.DataFrame([{
            'Gender': Gender,
            'Age': Age,
            'Height': Height,
            'Weight': Weight,
            'family_history_with_overweight': family_history_with_overweight,
            'FAVC': FAVC,
            'FCVC': FCVC,
            'NCP': NCP,
            'CAEC': CAEC,
            'SMOKE': SMOKE,
            'CH2O': CH2O,
            'SCC': SCC,
            'FAF': FAF,
            'TUE': TUE,
            'CALC': CALC,
            'MTRANS': MTRANS
        }])

        # Encode categorical columns safely
        for col in input_data.columns:
            if col in encoders:
                encoder = encoders[col]
                input_data[col] = input_data[col].apply(
                    lambda x: x if x in encoder.classes_ else encoder.classes_[0]
                )
                input_data[col] = encoder.transform(input_data[col])

        # Predict
        prediction = model.predict(input_data)[0]
        st.success(f"### 🩺 Predicted Obesity Level: **{prediction}**")

    except Exception as e:
        st.error(f"Error during prediction: {e}")
