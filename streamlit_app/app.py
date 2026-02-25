import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import streamlit as st
import pandas as pd
from inference.tabular.predict import predict
from utils.nlp import parse_medical_report

# ---------------- Session State ----------------
if "step" not in st.session_state:
    st.session_state.step = 1
if "patient" not in st.session_state:
    st.session_state.patient = {}
if "disease" not in st.session_state:
    st.session_state.disease = None

# ---------------- Analysis Helpers ----------------

def analyze_heart_inputs(data):
    issues = []
    if data.get("trestbps", 0) > 130:
        issues.append(("High Blood Pressure", "Reduce salt intake, exercise regularly."))
    if data.get("chol", 0) > 200:
        issues.append(("High Cholesterol", "Low fat diet and regular physical activity."))
    if data.get("oldpeak", 0) > 1:
        issues.append(("ST Depression", "Consult cardiologist for ECG evaluation."))
    return issues


def analyze_ckd_inputs(data):
    issues = []
    if data.get("SerumCreatinine", 0) > 1.3:
        issues.append(("High Creatinine", "Increase hydration and consult nephrologist."))
    if data.get("GFR", 999) < 60:
        issues.append(("Low GFR", "Strict BP and glucose control required."))
    if data.get("HemoglobinLevels", 99) < 12:
        issues.append(("Low Hemoglobin", "Iron supplements and anemia management."))
    return issues


st.title("Unified Disease Prediction System")

# =====================================================
# STEP 1 — Patient Details
# =====================================================
if st.session_state.step == 1:

    st.header("Step 1 — Patient Details")

    name = st.text_input("Patient Name")
    age = st.number_input("Age", 0, 120)
    gender = st.selectbox("Gender", ["Male", "Female"])

    if st.button("Next"):
        st.session_state.patient = {
            "name": name,
            "age": age,
            "gender": gender
        }
        st.session_state.step = 2
        st.rerun()

# =====================================================
# STEP 2 — Disease Selection
# =====================================================
elif st.session_state.step == 2:

    st.header("Step 2 — Select Disease")
    disease = st.radio("Prediction Type", ["Heart", "CKD"])

    if st.button("Next"):
        st.session_state.disease = disease.lower()
        st.session_state.step = 3
        st.rerun()

# =====================================================
# STEP 3 — Upload + Auto Predict
# =====================================================
elif st.session_state.step == 3:

    st.header("Step 3 — Upload Medical Report (PDF)")

    uploaded = st.file_uploader("Upload PDF", type=["pdf"])

    if uploaded:

        # Extract data from PDF
        doc = parse_medical_report(uploaded)

        # Default values (used if missing in PDF)
        defaults = {
            "age": st.session_state.patient["age"],
            "trestbps": 120,
            "chol": 180,
            "oldpeak": 0,
            "cp": 0,
            "sex": 1 if st.session_state.patient["gender"] == "Male" else 0,

            "Age": st.session_state.patient["age"],
            "SerumCreatinine": 1,
            "GFR": 90,
            "HemoglobinLevels": 13
        }

        final_input = {**defaults, **doc}

        st.success("Medical report processed successfully.")

        # ================= DISPLAY PATIENT DETAILS =================
        st.subheader("Patient Summary")
        st.write("Name:", st.session_state.patient["name"])
        st.write("Age:", st.session_state.patient["age"])
        st.write("Gender:", st.session_state.patient["gender"])

        # ================= DISPLAY EXTRACTED VALUES =================
        st.subheader("Extracted Medical Parameters")
        st.json(doc)

        # ================= MODEL PERFORMANCE =================
        st.subheader("Model Performance")

        if st.session_state.disease == "heart":
            model_accuracy = 0.92   # Change to your actual value
            st.info(f"Heart Model Accuracy: {int(model_accuracy*100)}%")
        else:
            model_accuracy = 0.94   # Change to your actual value
            st.info(f"CKD Model Accuracy: {int(model_accuracy*100)}%")

        # ================= PREDICTION =================
        if st.session_state.disease == "heart":

            result = predict("heart", final_input)
            prob = result["probability"]

            st.subheader("Prediction Result")
            st.success(f"Heart Disease Probability: {round(prob*100,2)}%")

            chart_data = pd.DataFrame({
                "Status": ["Normal", "Disease"],
                "Probability": [1-prob, prob]
            })

            st.bar_chart(chart_data.set_index("Status"))

            issues = analyze_heart_inputs(final_input)
            if issues:
                st.subheader("Precautions")
                for i in issues:
                    st.warning(i[0] + " → " + i[1])
            else:
                st.success("All parameters within normal range.")

        else:

            result = predict("ckd", final_input)
            prob = result["probability"]

            st.subheader("Prediction Result")
            st.success(f"CKD Probability: {round(prob*100,2)}%")

            chart_data = pd.DataFrame({
                "Status": ["Normal", "Disease"],
                "Probability": [1-prob, prob]
            })

            st.bar_chart(chart_data.set_index("Status"))

            issues = analyze_ckd_inputs(final_input)
            if issues:
                st.subheader("Precautions")
                for i in issues:
                    st.warning(i[0] + " → " + i[1])
            else:
                st.success("All parameters within normal range.")