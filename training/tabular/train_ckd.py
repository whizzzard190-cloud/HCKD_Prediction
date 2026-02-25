import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline   # IMPORTANT

from preprocessing.tabular.preprocess import build_preprocessor, save_preprocessor


# ================= LOAD DATA =================
df = pd.read_csv("datasets/ckd/tabular/ckd.csv")
target = "Diagnosis"

df[target] = pd.to_numeric(df[target], errors="coerce")
df = df.dropna(subset=[target])

X, y, preprocessor = build_preprocessor(df, target)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ================= PIPELINE (PREP → SMOTE → XGB) =================
pipeline = Pipeline([
    ("prep", preprocessor),
    ("smote", SMOTE(random_state=42)),
    ("model", XGBClassifier(eval_metric="logloss", random_state=42))
])

# ================= GRID SEARCH =================
param_grid = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [3, 6],
    "model__learning_rate": [0.05, 0.1]
}

grid = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    scoring="roc_auc",
    n_jobs=-1
)

# ================= TRAIN =================
grid.fit(X_train, y_train)

best_model = grid.best_estimator_

print("\nBest Parameters:", grid.best_params_)
print("Best CV AUC:", grid.best_score_)

# ================= TEST SET EVALUATION =================
prob = best_model.predict_proba(X_test)[:, 1]
pred = best_model.predict(X_test)

print("\nTest Evaluation (CKD)")
print("AUC:", roc_auc_score(y_test, prob))
print("Accuracy:", accuracy_score(y_test, pred))
print("Precision:", precision_score(y_test, pred))
print("Recall:", recall_score(y_test, pred))
print("F1:", f1_score(y_test, pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, pred))

# ================= CROSS VALIDATION FULL DATA =================
print("\nCross Validation (Full Dataset)")
print("Mean CV AUC:", cross_val_score(best_model, X, y, cv=5, scoring="roc_auc").mean())
print("Mean CV Accuracy:", cross_val_score(best_model, X, y, cv=5, scoring="accuracy").mean())

# ================= SAVE MODEL =================
joblib.dump(best_model, "models/tabular/ckd/ckd_model.pkl")
save_preprocessor(preprocessor, "models/tabular/ckd/ckd_preprocessor.pkl")

print("\nCKD model saved.")

# ================= FEATURE IMPORTANCE =================
feature_names = best_model.named_steps["prep"].get_feature_names_out()
importances = best_model.named_steps["model"].feature_importances_

fi = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
}).sort_values(by="importance", ascending=False)

print("\nTop 10 CKD Features:")
print(fi.head(10))

fi.to_csv("models/tabular/ckd/ckd_feature_importance.csv", index=False)