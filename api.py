import json
import pathlib

import joblib
from fastapi import FastAPI
app = FastAPI(title="Fraud Detector API", version="0.1")

MODELS = pathlib.Path("models")
PIPE = joblib.load(MODELS / "fraud_pipeline.joblib")
META = json.load(open(MODELS / "meta.json"))
THRESHOLD = META["threshold"]

@app.get("/health")
def health():
    return {"status": "ok", "model": "fraud_pipeline", "threshold": THRESHOLD}