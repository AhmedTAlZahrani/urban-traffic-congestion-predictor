from fastapi import FastAPI
from pydantic import BaseModel
from pathlib import Path
import joblib, numpy as np
import pandas as pd

app = FastAPI(title="Urban Congestion Predictor")

bundle = joblib.load(Path("models/artifacts") / "xgb_bundle.joblib")
clf, reg, enc = bundle["clf"], bundle["reg"], bundle["encoder"]
num_cols, cat_cols = bundle["num_cols"], bundle["cat_cols"]

class RequestRow(BaseModel):
    hour: int
    dow: int
    is_weekend: int
    temp_c: float
    rain_mm: float
    wind_kph: float
    segment_id: str
    congestion_score_lag5: float | None = None
    congestion_score_lag10: float | None = None
    congestion_score_lag15: float | None = None
    congestion_score_lag30: float | None = None
    congestion_score_lag60: float | None = None
    congestion_score_rmean3: float | None = None
    congestion_score_rmean6: float | None = None
    congestion_score_rmean12: float | None = None

@app.post("/predict_one")
def predict_one(row: RequestRow):
    d = row.dict()
    df = pd.DataFrame([d])
    X_cat = enc.transform(df[cat_cols])
    X_num = df[num_cols].astype(float).values
    X = np.hstack([X_num, X_cat])
    return {
        "pred_class": str(clf.predict(X)[0]),
        "pred_score": float(reg.predict(X)[0])
    }
