import joblib
import pandas as pd


# ================= LOAD MODEL =================
def load_model(disease):
    if disease == "heart":
        return joblib.load("models/tabular/heart/heart_model.pkl")

    elif disease == "ckd":
        return joblib.load("models/tabular/ckd/ckd_model.pkl")

    else:
        raise ValueError("Invalid disease type")


# ================= LABEL MAPPINGS =================
HEART_LABELS = {
    0: "Healthy",
    1: "Mild CAD",
    2: "Moderate CAD",
    3: "Severe CAD",
    4: "Critical CAD"
}

CKD_LABELS = {
    1: "Stage 1 – Normal kidney function",
    2: "Stage 2 – Mild kidney damage",
    3: "Stage 3 – Moderate kidney disease",
    4: "Stage 4 – Severe kidney disease",
    5: "Stage 5 – Kidney failure"
}


# ================= PREDICTION FUNCTION =================
def predict(disease, input_data: dict):

    model = load_model(disease)

    # Get expected input columns from trained pipeline
    expected_cols = model.named_steps["prep"].feature_names_in_

    # Build complete input row
    full_input = {}

    for col in expected_cols:
        if col in input_data:
            full_input[col] = input_data[col]
        else:
            full_input[col] = 0

    df = pd.DataFrame([full_input])

    # Predict class
    prediction = model.predict(df)[0]

    # Predict probabilities
    probabilities = model.predict_proba(df)[0]
    confidence = float(max(probabilities))

    # Map labels
    if disease == "heart":
        label = HEART_LABELS.get(int(prediction), str(prediction))

    elif disease == "ckd":
        label = CKD_LABELS.get(int(prediction), str(prediction))

    else:
        label = str(prediction)

    return {
        "class": int(prediction),
        "label": label,
        "confidence": confidence
    }