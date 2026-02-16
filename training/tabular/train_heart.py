from sklearn.pipeline import Pipeline
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score
import joblib

from preprocessing.tabular.preprocess import build_preprocessor, save_preprocessor

df = pd.read_csv("datasets/heart/tabular/heart.csv")

target = "target"

X, y, preprocessor = build_preprocessor(df, target)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "logreg": LogisticRegression(max_iter=1000),
    "rf": RandomForestClassifier(),
    "svm": SVC(probability=True),
    "xgb": XGBClassifier(eval_metric="logloss")
}

best_model = None
best_auc = 0

for name, model in models.items():

    pipe = Pipeline([
        ("prep", preprocessor),
        ("model", model)
    ])

    pipe.fit(X_train, y_train)

    preds = pipe.predict_proba(X_test)[:,1]
    auc = roc_auc_score(y_test, preds)

    print(name, "AUC:", auc)

    if auc > best_auc:
        best_auc = auc
        best_model = pipe

joblib.dump(best_model, "models/tabular/heart/heart_model.pkl")
save_preprocessor(preprocessor, "models/tabular/heart/heart_preprocessor.pkl")
