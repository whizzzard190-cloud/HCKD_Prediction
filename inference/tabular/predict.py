import joblib
import pandas as pd

def load_model(disease):
    if disease == "heart":
        model = joblib.load("models/tabular/heart/heart_model.pkl")
    elif disease == "ckd":
        model = joblib.load("models/tabular/ckd/ckd_model.pkl")
    else:
        raise ValueError("Invalid disease type")
    return model


def predict(disease, input_data: dict):

    model = load_model(disease)

    # Get all expected columns from trained model
    expected_cols = model.named_steps["prep"].feature_names_in_

    # Create full dataframe with all required columns
    full_input = {}

    for col in expected_cols:
        if col in input_data:
            full_input[col] = input_data[col]
        else:
            full_input[col] = 0  # default value for missing features

    df = pd.DataFrame([full_input])

    prob = model.predict_proba(df)[0][1]

    if prob < 0.3:
        risk = "Low"
    elif prob < 0.7:
        risk = "Medium"
    else:
        risk = "High"

    return {
        "prediction": int(prob >= 0.5),
        "probability": float(prob),
        "risk": risk
    }
