import json, joblib, pathlib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import List, Dict

MODELS = pathlib.Path("models")
PIPE = joblib.load(MODELS / "fraud_pipeline.joblib")
META = json.load(open(MODELS / "meta.json"))
THRESHOLD = META["threshold"]

# Pydantic schema expects the dataset feature names (V1..V28, Time, Amount)
FEATURES = [*(f"V{i}" for i in range(1,29)), "Time", "Amount"]

class Transaction(BaseModel):
    # Allow missing keys; we will align order below
    data: Dict[str, float] = Field(..., description="Map of feature -> value")

class Batch(BaseModel):
    items: List[Transaction]

app = FastAPI(title="Fraud Detector API", version="0.1")

@app.get("/health")
def health():
    return {"status": "ok", "model": "fraud_pipeline", "threshold": THRESHOLD}

@app.post("/predict")
def predict(txn: Transaction):
    row = np.array([[txn.data.get(f, 0.0) for f in FEATURES]])
    proba = float(PIPE.predict_proba(row)[0,1])
    label = int(proba >= THRESHOLD)
    return {"fraud_proba": proba, "fraud_flag": label, "threshold": THRESHOLD}

@app.post("/predict_batch")
def predict_batch(batch: Batch):
    X = np.array([[item.data.get(f, 0.0) for f in FEATURES] for item in batch.items])
    probas = PIPE.predict_proba(X)[:,1]
    labels = (probas >= THRESHOLD).astype(int).tolist()
    return {"fraud_probas": probas.tolist(), "fraud_flags": labels, "threshold": THRESHOLD}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)