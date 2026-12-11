# 🎓 Student Performance Risk Predictor (ANN)

An Artificial Neural Network built with **Keras / TensorFlow** that predicts a student's performance category: **Low**, **Medium** or **High**, from academic and behavioural data. The trained model is served through a **Streamlit web app** and a **FastAPI** endpoint that returns JSON.

---

## 📌 Problem Statement

Educational institutions collect data such as attendance, study hours, previous scores, assignment completion and participation. This project uses that data to train a feed-forward ANN that classifies each student into one of three performance categories, so that at-risk students can be identified early.

---

## 📊 Dataset

| Property | Value |
|---|---|
| Rows | 15,000 students |
| Columns | 12 |
| Missing values | None |
| Duplicate rows | None |
| Target | `performance_category` (Low / Medium / High) |
| Class balance | Medium 5,100 · Low 4,950 · High 4,950 (balanced) |

**Input features (10):**

| Feature | Description |
|---|---|
| `age` | Age of the student (17–24) |
| `attendance_pct` | Class attendance (%) |
| `study_hours_per_week` | Weekly study hours |
| `previous_score` | Score in previous exams |
| `assignment_completion_pct` | Assignments completed (%) |
| `internal_assessment_score` | Internal assessment marks |
| `participation_score` | Class participation (out of 10) |
| `sleep_hours_per_day` | Average daily sleep |
| `extracurricular_hours_per_week` | Weekly extracurricular hours |
| `failed_subjects` | Number of failed subjects |

`student_id` is dropped because it is only an identifier.

---

## ⚙️ Preprocessing

1. Dropped `student_id` and separated the target column.
2. Encoded the target: Low → 0, Medium → 1, High → 2.
3. Stratified train/test split (80% / 20%).
4. Scaled the features with `StandardScaler` (fitted on training data only, to avoid data leakage).
5. Saved the scaler (`models/scaler.pkl`) so the app and API scale new inputs exactly like the training data.

---

## 🧠 ANN Architecture

```
Input (10 features)
      ↓
Dense (32 neurons, ReLU)
      ↓
Dense (16 neurons, ReLU)
      ↓
Dense (3 neurons, Softmax)  →  P(Low), P(Medium), P(High)
```

**Why this design:**
- Only 10 numeric inputs, so a small network is enough; a bigger one would overfit.
- Layers narrow step by step (32 → 16 → 3) to compress the inputs into class scores.
- **ReLU** in the hidden layers: simple, fast, the standard choice.
- **Softmax** in the output layer gives one probability per class, adding up to 1.

**Training setup:**

| Setting | Value |
|---|---|
| Optimizer | Adam |
| Loss | Sparse categorical cross-entropy |
| Max epochs | 100 |
| Batch size | 32 |
| Validation split | 20% of training data |
| Early stopping | patience = 10, restores best weights |

---

## 📈 Results (test set: 3,000 students)

| Model | Accuracy | F1 (macro) |
|---|---|---|
| Logistic Regression (baseline) | 69.87% | 0.6996 |
| ANN | XX.XX% | 0.XXXX |

**Baseline per-class results:**

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Low | 0.75 | 0.78 | 0.77 |
| Medium | 0.57 | 0.56 | 0.57 |
| High | 0.78 | 0.75 | 0.77 |

**Observations:**
- Low and High are predicted well; **Medium is the hardest class**, because it sits between the other two and overlaps with both.
- ANN vs baseline: _(write one line comparing your results here)_

---

## 📁 Project Structure

```
Student_Performance/
├── month_3_ann_student_performance_dataset_15000.csv   # dataset
├── ann_training.ipynb          # analysis, preprocessing, baseline, ANN, evaluation
├── models/
│   ├── student_performance.keras   # trained ANN
│   └── scaler.pkl                  # fitted StandardScaler
├── app.py                      # Streamlit prediction app
├── api.py                      # FastAPI prediction endpoint
├── requirements.txt
└── README.md
```

---

## 🚀 Setup

```bash
git clone https://github.com/junaid0994/Student-Performance-Risk-Predictor-ANN.git
cd Student-Performance-Risk-Predictor-ANN
pip install -r requirements.txt
```

Python 3.10–3.13 is recommended (check TensorFlow's supported Python versions before using a newer one).

---

## ▶️ Usage

### 1. Train the model
Open `ann_training.ipynb` in Jupyter and run all cells. This creates the files in `models/`.

### 2. Web app
```bash
streamlit run app.py
```
Enter a student's details and click **Predict** to see the predicted category and its probability.

### 3. API
```bash
uvicorn api:app --reload
```
Open `http://127.0.0.1:8000/docs` to test it, or send a POST request to `/predict`:

**Request:**
```json
{
  "age": 20,
  "attendance_pct": 82,
  "study_hours_per_week": 20,
  "previous_score": 71,
  "assignment_completion_pct": 80,
  "internal_assessment_score": 68,
  "participation_score": 7,
  "sleep_hours_per_day": 7,
  "extracurricular_hours_per_week": 4,
  "failed_subjects": 0
}
```

**Response:**
```json
{
  "predicted_performance": "High",
  "probability": 80.0,
  "all_probabilities": {"Low": 5.0, "Medium": 15.0, "High": 80.0}
}
```
_(Example output; actual values depend on the trained model.)_

---

## 🛠️ Tech Stack

Python · Pandas · NumPy · Scikit-learn · TensorFlow / Keras · Matplotlib · Seaborn · Streamlit · FastAPI · Uvicorn

---

## 🔮 Future Improvements

- Tune the number of layers and neurons and compare the results
- Add dropout to reduce overfitting
- Explain individual predictions (e.g. feature importance with SHAP)

---

## 👤 Author

**Junaid Ashraf**
- GitHub: [junaid0994](https://github.com/junaid0994)
- LinkedIn: [Junaid Ashraf](https://www.linkedin.com/in/junaid-ashraf-53123b37a/)
