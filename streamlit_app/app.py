import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import streamlit as st
from inference.tabular.predict import predict

# ================= ANALYSIS HELPERS =================

def analyze_heart_inputs(data):
    issues = []

    if data["trestbps"] > 130:
        issues.append(("High Blood Pressure", "Reduce salt intake, exercise regularly, consult cardiologist."))

    if data["chol"] > 200:
        issues.append(("High Cholesterol", "Avoid fatty foods, increase fiber, consider statins."))

    if data["thalach"] < 120:
        issues.append(("Low Max Heart Rate", "Cardio exercise and cardiac evaluation recommended."))

    if data["oldpeak"] > 1:
        issues.append(("ST Depression", "Possible ischemia – ECG & cardiology visit advised."))

    return issues


def analyze_ckd_inputs(data):
    issues = []

    if data["SerumCreatinine"] > 1.3:
        issues.append(("High Creatinine", "Hydration, avoid NSAIDs, nephrologist consultation."))

    if data["BUNLevels"] > 20:
        issues.append(("High BUN", "Reduce protein load, kidney function tests."))

    if data["GFR"] < 60:
        issues.append(("Low GFR", "Stage CKD – strict BP & glucose control."))

    if data["HemoglobinLevels"] < 12:
        issues.append(("Low Hemoglobin", "Iron supplements, anemia evaluation."))

    return issues

# ================= UI =================

st.set_page_config(page_title="Heart & CKD Predictor")

st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "Heart Disease", "CKD"])

st.title("Disease Prediction System")

if page == "Home":
    st.write("Heart Disease & Chronic Kidney Disease Prediction")

# ================= HEART =================
elif page == "Heart Disease":
    st.header("Heart Disease Prediction")

    name = st.text_input("Patient Name")

    age = st.number_input("Age", 0, 120)
    trestbps = st.number_input("Resting BP")
    chol = st.number_input("Cholesterol")
    thalach = st.number_input("Max Heart Rate")
    oldpeak = st.number_input("ST Depression")
    cp = st.selectbox("Chest Pain Type", [0,1,2,3])
    sex = st.selectbox("Sex (0=Female,1=Male)", [0,1])
    fbs = st.selectbox("Fasting Blood Sugar >120", [0,1])
    exang = st.selectbox("Exercise Induced Angina", [0,1])
    ca = st.selectbox("Major Vessels", [0,1,2,3])

    if st.button("Predict Heart Disease"):
        input_data = {
            "age": age,
            "trestbps": trestbps,
            "chol": chol,
            "thalach": thalach,
            "oldpeak": oldpeak,
            "cp": cp,
            "sex": sex,
            "fbs": fbs,
            "exang": exang,
            "ca": ca
        }

        result = predict("heart", input_data)

        st.success(f"Patient: {name}")
        st.success(f"Probability: {round(result['probability']*100,2)}%")
        st.success(f"Risk Level: {result['risk']}")

        issues = analyze_heart_inputs(input_data)

        if issues:
            st.error("⚠ Abnormal Parameters Detected:")
            for i in issues:
                st.warning(f"{i[0]} → {i[1]}")
        else:
            st.success("All entered parameters are within normal range.")

# ================= CKD =================
elif page == "CKD":
    st.header("Chronic Kidney Disease Prediction")

    name = st.text_input("Patient Name")

    age = st.number_input("Age", 0, 120)
    creat = st.number_input("Serum Creatinine")
    bun = st.number_input("BUN Levels")
    gfr = st.number_input("GFR")
    hgb = st.number_input("Hemoglobin")
    sbp = st.number_input("Systolic BP")
    dbp = st.number_input("Diastolic BP")

    if st.button("Predict CKD"):
        input_data = {
            "Age": age,
            "SerumCreatinine": creat,
            "BUNLevels": bun,
            "GFR": gfr,
            "HemoglobinLevels": hgb,
            "SystolicBP": sbp,
            "DiastolicBP": dbp
        }

        result = predict("ckd", input_data)

        st.success(f"Patient: {name}")
        st.success(f"Probability: {round(result['probability']*100,2)}%")
        st.success(f"Risk Level: {result['risk']}")

        issues = analyze_ckd_inputs(input_data)

        if issues:
            st.error("⚠ Abnormal Parameters Detected:")
            for i in issues:
                st.warning(f"{i[0]} → {i[1]}")
        else:
            st.success("All entered parameters are within normal range.")
