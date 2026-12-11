# api.py - Prediction API that returns JSON
# Run from the project folder:   uvicorn api:app --reload
# Then open in browser:          http://127.0.0.1:8000/docs   (to test it)

import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI
from pydantic import BaseModel
from tensorflow import keras

LABELS = ["Low", "Medium", "High"]

# Load the saved model and scaler once, when the API starts
model = keras.models.load_model("models/student_performance.keras")
scaler = joblib.load("models/scaler.pkl")

app = FastAPI(title="Student Performance Predictor API")


# Describes what JSON the API expects. FastAPI checks the types automatically.
class Student(BaseModel):
    age: int
    attendance_pct: float
    study_hours_per_week: float
    previous_score: float
    assignment_completion_pct: float
    internal_assessment_score: float
    participation_score: float
    sleep_hours_per_day: float
    extracurricular_hours_per_week: float
    failed_subjects: int


@app.get("/")
def home():
    return {"message": "API is running. Send POST requests to /predict"}


@app.post("/predict")
def predict(student: Student):
    data = pd.DataFrame([student.model_dump()])   # JSON -> 1-row table (same column order)
    scaled = scaler.transform(data)               # scale like training data
    probs = model.predict(scaled, verbose=0)[0]   # 3 probabilities
    idx = int(np.argmax(probs))                   # index of the highest probability

    return {
        "predicted_performance": LABELS[idx],
        "probability": round(float(probs[idx]) * 100, 1),
        "all_probabilities": {LABELS[i]: round(float(p) * 100, 1) for i, p in enumerate(probs)},
    }
