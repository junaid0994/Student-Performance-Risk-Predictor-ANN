# app.py - Simple web app to predict student performance with the saved ANN
# Run from the project folder:   streamlit run app.py

import numpy as np
import pandas as pd
import joblib
import streamlit as st
from tensorflow import keras

LABELS = ["Low", "Medium", "High"]   # 0 -> Low, 1 -> Medium, 2 -> High (same as training)


# Load the model and scaler only once (cache), not on every button click
@st.cache_resource
def load_files():
    model = keras.models.load_model("models/student_performance.keras")
    scaler = joblib.load("models/scaler.pkl")
    return model, scaler


model, scaler = load_files()

st.title("🎓 Student Performance Predictor")
st.write("Enter the student's details and click **Predict**.")

# Input boxes: st.number_input(label, min, max, default value)
age = st.number_input("Age", 17, 24, 20)
attendance = st.number_input("Attendance (%)", 0.0, 100.0, 82.0)
study = st.number_input("Study hours per week", 0.0, 40.0, 15.0)
previous = st.number_input("Previous score", 0.0, 100.0, 71.0)
assignment = st.number_input("Assignment completion (%)", 0.0, 100.0, 80.0)
internal = st.number_input("Internal assessment score", 0.0, 100.0, 68.0)
participation = st.number_input("Participation score (out of 10)", 0.0, 10.0, 7.0)
sleep = st.number_input("Sleep hours per day", 0.0, 12.0, 7.0)
extra = st.number_input("Extracurricular hours per week", 0.0, 20.0, 4.0)
failed = st.number_input("Failed subjects", 0, 5, 0)

if st.button("Predict"):
    # Same column names and order as the training data
    student = pd.DataFrame([{
        "age": age,
        "attendance_pct": attendance,
        "study_hours_per_week": study,
        "previous_score": previous,
        "assignment_completion_pct": assignment,
        "internal_assessment_score": internal,
        "participation_score": participation,
        "sleep_hours_per_day": sleep,
        "extracurricular_hours_per_week": extra,
        "failed_subjects": failed,
    }])

    scaled = scaler.transform(student)          # scale exactly like training data
    probs = model.predict(scaled, verbose=0)[0] # 3 probabilities, e.g. [0.05, 0.15, 0.80]
    predicted = LABELS[np.argmax(probs)]        # class with the highest probability

    st.success(f"Predicted Performance: **{predicted}**")
    st.write(f"Prediction Probability: **{probs.max() * 100:.1f}%**")

    # Show all 3 probabilities as a small bar chart
    st.bar_chart(pd.DataFrame({"Probability": probs}, index=LABELS))
