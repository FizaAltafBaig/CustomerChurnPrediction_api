"""
Customer Churn Prediction API - FastAPI Backend
Recieves customer input via HTTP POST, constructs engineered features, scales data,executes model interference using Random Forest,logs results to SQLite, and returns structured JSON responses.

Run comand:
    uvicorn main:app --reload
"""
from fastapi import FastAPI, Depends, HTTPException
from pydantic import BaseModel, Field
from  sqlalchemy.orm import Session
import joblib
import numpy as np
import pandas as pd
from database import SessionLocal, ChurnLog

app = FastAPI(title="Customer Churn Prediction API")

# Load model and scaler artifacts
model = joblib.load("churn_model.joblib")
scaler = joblib.load("scaler.joblib")

# Database dependency
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# Request body validation schema
class ChurnRequest(BaseModel):
    tenure: int = Field(..., ge=1, le=100, description="Tenure in months (1-100)")
    monthly_charges: float = Field(..., ge=0.0, description="Monthly charges ($)")
    total_charges: float = Field(..., ge=0.0, description="Total charges ($)")
    contract_type: int = Field(..., ge=0, le=2, description="0: Month-to-month, 1: One year, 2: Two year")

@app.get("/")
def home():
    return {"message": "Customer Churn Prediction API is running!"}

@app.post("/predict")
def predict_churn(request: ChurnRequest, db: Session = Depends(get_db)):
    # 1. Feature Engineering (Matches train_model.py)
    avg_monthly_spend = request.total_charges / (request.tenure + 1e-5)
    is_month_to_month = 1 if request.contract_type == 0 else 0

    # 2. Build feature matrix
    input_df = pd.DataFrame([{
        'tenure': request.tenure,
        'monthly_charges': request.monthly_charges,
        'total_charges': request.total_charges,
        'contract_type': request.contract_type,
        'avg_monthly_spend': avg_monthly_spend,
        'is_month_to_month': is_month_to_month
    }])

    # 3. Scale and Predict
    scaled_input = scaler.transform(input_df)
    prediction = int(model.predict(scaled_input)[0])
    probability = float(model.predict_proba(scaled_input)[0][1])

    # 4. Log to Database
    db_log = ChurnLog(
        tenure=request.tenure,
        monthly_charges=request.monthly_charges,
        total_charges=request.total_charges,
        contract_type=request.contract_type,
        churn_prediction=prediction,
        churn_probability=round(probability, 4)
    )
    db.add(db_log)
    db.commit()
    db.refresh(db_log)

    return {
        "churn_prediction": prediction,
        "churn_status": "Churn Risk" if prediction == 1 else "Stay Risk (Safe)",
        "churn_probability": round(probability, 4),
        "log_id": db_log.id
    }