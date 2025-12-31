# scripts/train.py
import json, pathlib, joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_recall_curve
)

# Define paths relative to this script's location
BASE_DIR = pathlib.Path(__file__).resolve().parent.parent
DATA = BASE_DIR / "data" / "creditcard.csv"
MODELS = BASE_DIR / "models"
MODELS.mkdir(parents=True, exist_ok=True)

def load_data():
    df = pd.read_csv(DATA)
    # Features: V1..V28 + 'Time' + 'Amount'
    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int)
    return X, y

def build_pipeline():
    # Scale all features (PCA comps + Amount/Time)
    scaler = StandardScaler(with_mean=True, with_std=True)
    # LogisticRegression with class_weight balances rare fraud class
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", n_jobs=None)
    return Pipeline([("scaler", scaler), ("clf", clf)])

def pick_threshold(y_true, y_score, target_recall=0.90):
    # Tune threshold to reach desired recall
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    # find first threshold achieving target recall (descending)
    idx = np.where(recall >= target_recall)[0]
    thr = thresholds[idx[-1]] if len(idx) else 0.5
    return float(thr)

def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    pipe = build_pipeline().fit(X_train, y_train)

    # Scores for metrics
    y_proba = pipe.predict_proba(X_test)[:, 1]
    roc = roc_auc_score(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)

    thr = pick_threshold(y_test, y_proba, target_recall=0.90)
    y_pred = (y_proba >= thr).astype(int)

    # Save pipeline + meta
    joblib.dump(pipe, MODELS / "fraud_pipeline.joblib")
    meta = {
        "roc_auc": roc,
        "pr_auc": pr_auc,
        "threshold": thr,
        "notes": "LogReg(class_weight=balanced) + StandardScaler"
    }
    with open(MODELS / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"ROC-AUC: {roc:.4f} | PR-AUC: {pr_auc:.4f} | thr={thr:.4f}")

if __name__ == "__main__":
    main()