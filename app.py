"""Web app. Run: streamlit run app.py (after train.py)"""
import os
import subprocess
import sys

import joblib
import pandas as pd
import streamlit as st

os.chdir(os.path.dirname(os.path.abspath(__file__)))
if not os.path.exists("model.joblib"):
    with st.spinner("First run: training the models..."):
        subprocess.run([sys.executable, "train.py"], check=True)

saved = joblib.load("model.joblib")
inputs = saved["inputs"]

st.title("Student Performance Prediction")
st.caption("Prediction made after the first grading period. Guidance only: "
           "it does not replace a lecturer's judgement.")

LABELS = {
    "school": "School (GP or MS)", "sex": "Sex", "age": "Age",
    "address": "Home area (U = urban, R = rural)",
    "famsize": "Family size (LE3 = 3 or fewer, GT3 = more than 3)",
    "Pstatus": "Parents (T = together, A = apart)",
    "Medu": "Mother's education (0 to 4)", "Fedu": "Father's education (0 to 4)",
    "Mjob": "Mother's job", "Fjob": "Father's job",
    "reason": "Reason for choosing school", "guardian": "Guardian",
    "traveltime": "Travel time (1 = short, 4 = long)",
    "studytime": "Weekly study time (1 = low, 4 = high)",
    "failures": "Past class failures", "schoolsup": "Extra school support",
    "famsup": "Family study support", "paid": "Paid extra classes",
    "activities": "Extra-curricular activities", "nursery": "Attended nursery school",
    "higher": "Wants higher education", "internet": "Internet at home",
    "romantic": "In a romantic relationship",
    "famrel": "Family relationship (1 = bad, 5 = excellent)",
    "freetime": "Free time (1 to 5)", "goout": "Going out with friends (1 to 5)",
    "Dalc": "Weekday alcohol use (1 to 5)", "Walc": "Weekend alcohol use (1 to 5)",
    "health": "Health (1 = bad, 5 = very good)", "G1": "First period grade (0 to 20)",
}

with st.form("student"):
    values = {}
    for col in inputs.columns:
        if pd.api.types.is_numeric_dtype(inputs[col]):
            low, high = int(inputs[col].min()), int(inputs[col].max())
            if col == "G1":
                low, high = 0, 20
            values[col] = st.number_input(LABELS[col], low, high, int(inputs[col].median()))
        else:
            values[col] = st.selectbox(LABELS[col], sorted(inputs[col].unique()))
    submitted = st.form_submit_button("Predict")

if submitted:
    result = saved["model"].predict(pd.DataFrame([values]))[0]
    st.subheader(f"Predicted category: {result}")
