"""
FastAPI scoring service
POST /score-slots
Request:
{
  "studentId": 1,
  "lecturerId": 2,
  "candidates": [
     {
       "day":"Mon",
       "slot_index":3,
       "student_free_rate":0.62,
       "lecturer_free_rate":0.54,
       "success_count":4,
       "student_pref_morning":0.7,
       "lecturer_pref_morning":0.6
     }
  ]
}
Response: { "scores":[0.81, ...] }
"""

from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import List, Optional
import joblib
import pandas as pd
import os
import traceback
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("score_service")

MODEL_PATH = "ml/model.joblib"
DAY_VALUES = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']

app = FastAPI(title="Slot Scoring Service", version="1.1.0")

# -------- Pydantic Models --------
class Candidate(BaseModel):
    day: str
    slot_index: int
    student_free_rate: float = Field(default=0.5, ge=0, le=1)
    lecturer_free_rate: float = Field(default=0.5, ge=0, le=1)
    success_count: Optional[int] = 0
    student_pref_morning: Optional[float] = 0.5
    lecturer_pref_morning: Optional[float] = 0.5

class ScoreRequest(BaseModel):
    studentId: int
    lecturerId: int
    candidates: List[Candidate]

class ScoreResponse(BaseModel):
    scores: List[float]

# -------- Model Load --------
model = None
columns: List[str] = []

def load_model():
    global model, columns
    if not os.path.exists(MODEL_PATH):
        logger.warning("Model file not found: %s (using fallback)", MODEL_PATH)
        model, columns = None, []
        return
    blob = joblib.load(MODEL_PATH)
    # blob 可能为 {'model': pipeline/logistic, 'columns': [...] } 或直接 pipeline
    if isinstance(blob, dict) and 'model' in blob:
        model = blob['model']
        columns = blob.get('columns', [])
    else:
        model = blob
        columns = getattr(model, 'feature_names_in_', [])
    logger.info("Model loaded. Columns=%s", columns)

load_model()

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "columns": columns,
        "version": "1.1.0"
    }

# -------- Utility --------
def normalize_day(d: str) -> str:
    d = d.strip()[:3].title()
    return d if d in DAY_VALUES else 'Mon'

def build_dataframe(candidates: List[Candidate]) -> pd.DataFrame:
    rows = []
    for c in candidates:
        day_norm = normalize_day(c.day)
        row = {
            'slot_index': c.slot_index,
            'student_free_rate': c.student_free_rate,
            'lecturer_free_rate': c.lecturer_free_rate,
            'success_count': c.success_count or 0,
            'student_pref_morning': c.student_pref_morning if c.student_pref_morning is not None else 0.5,
            'lecturer_pref_morning': c.lecturer_pref_morning if c.lecturer_pref_morning is not None else 0.5
        }
        # one-hot day
        for d in DAY_VALUES:
            row['day_' + d] = 1 if day_norm == d else 0
        rows.append(row)

    df = pd.DataFrame(rows)

    # 如果模型声明了固定 columns，保证顺序和缺失列补 0
    if columns:
        for col in columns:
            if col not in df.columns:
                df[col] = 0
        # 丢弃多余列
        df = df[[c for c in columns]]

    return df

def predict_probs(df: pd.DataFrame) -> List[float]:
    if model is None:
        return [0.5] * len(df)
    try:
        # pipeline 或模型有 predict_proba
        if hasattr(model, "predict_proba"):
            return model.predict_proba(df)[:, 1].tolist()
        # 若无 predict_proba，尝试 decision_function -> sigmoid
        if hasattr(model, "decision_function"):
            import numpy as np
            scores = model.decision_function(df)
            probs = 1/(1+np.exp(-scores))
            return probs.tolist()
        logger.warning("Model has no predict_proba/decision_function; using 0.5 fallback")
        return [0.5] * len(df)
    except Exception:
        logger.error("Prediction failed:\n%s", traceback.format_exc())
        return [0.5] * len(df)

# -------- Endpoint --------
@app.post("/score-slots", response_model=ScoreResponse)
def score_slots(req: ScoreRequest):
    if not req.candidates:
        return ScoreResponse(scores=[])
    df = build_dataframe(req.candidates)
    probs = predict_probs(df)
    return ScoreResponse(scores=probs)

# Optional reload endpoint (disabled by default)
@app.post("/_reload-model")
def reload_model():
    load_model()
    return {"reloaded": True, "model_loaded": model is not None, "columns": columns}