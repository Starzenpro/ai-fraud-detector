from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
from typing import List, Optional, Dict
import os
import sys
import time
from datetime import datetime

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from app.models.predict import FraudPredictor

# Initialize FastAPI
app = FastAPI(
    title="Fraud Detection API",
    description="Real-time transaction fraud detection API",
    version="1.0.0"
)

# Initialize predictor
predictor = FraudPredictor()

# Load model on startup
@app.on_event("startup")
async def load_model():
    model_path = os.getenv('MODEL_PATH', 'data/models/fraud_model.pkl')
    try:
        if os.path.exists(model_path):
            predictor.load_model(model_path)
            print(f"✅ Model loaded from {model_path}")
        else:
            print(f"⚠️ Model not found at {model_path}. Please train the model first.")
    except Exception as e:
        print(f"❌ Error loading model: {e}")

# Pydantic models
class Transaction(BaseModel):
    transaction_id: str
    timestamp: str
    customer_id: str
    merchant_id: str
    merchant_category: str
    customer_type: str
    amount: float
    distance_from_home: float
    distance_from_last_transaction: float
    ratio_to_median_purchase_price: float
    repeat_retailer: int
    used_chip: int
    used_pin_number: int
    online_order: int

class TransactionBatch(BaseModel):
    transactions: List[Transaction]

class PredictionResponse(BaseModel):
    transaction_id: str
    is_fraud: int
    fraud_probability: float
    risk_level: str
    processing_time_ms: float

class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]
    summary: Dict

@app.get("/")
async def root():
    return {
        "service": "Fraud Detection API",
        "status": "active",
        "model_loaded": predictor.model is not None,
        "timestamp": datetime.now().isoformat()
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "model_loaded": predictor.model is not None
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict_single(transaction: Transaction):
    """
    Predict fraud for a single transaction
    """
    if predictor.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please train the model first.")
    
    start_time = time.time()
    
    try:
        # Convert to dict and predict
        txn_dict = transaction.dict()
        result = predictor.predict_single(txn_dict)
        
        processing_time = (time.time() - start_time) * 1000  # in ms
        
        return PredictionResponse(
            transaction_id=transaction.transaction_id,
            is_fraud=result['is_fraud'],
            fraud_probability=result['probability'],
            risk_level=result['risk_level'],
            processing_time_ms=round(processing_time, 2)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(batch: TransactionBatch):
    """
    Predict fraud for multiple transactions (batch processing)
    """
    if predictor.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please train the model first.")
    
    start_time = time.time()
    
    try:
        # Convert to DataFrame
        transactions_list = [t.dict() for t in batch.transactions]
        df = pd.DataFrame(transactions_list)
        
        # Make predictions
        predictions = []
        fraud_count = 0
        
        for _, row in df.iterrows():
            result = predictor.predict_single(row.to_dict())
            predictions.append(PredictionResponse(
                transaction_id=row['transaction_id'],
                is_fraud=result['is_fraud'],
                fraud_probability=result['probability'],
                risk_level=result['risk_level'],
                processing_time_ms=0  # Individual timing not needed for batch
            ))
            if result['is_fraud']:
                fraud_count += 1
        
        processing_time = (time.time() - start_time) * 1000
        
        summary = {
            "total_transactions": len(batch.transactions),
            "fraud_detected": fraud_count,
            "fraud_rate": round(fraud_count / len(batch.transactions), 4),
            "batch_processing_time_ms": round(processing_time, 2),
            "avg_time_per_transaction_ms": round(processing_time / len(batch.transactions), 2)
        }
        
        return BatchPredictionResponse(
            predictions=predictions,
            summary=summary
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

@app.get("/model/info")
async def model_info():
    """
    Get model information and feature importance
    """
    if predictor.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "model_type": type(predictor.model).__name__,
        "n_features": len(predictor.feature_columns) if predictor.feature_columns else 0,
        "features": predictor.feature_columns[:10] if predictor.feature_columns else [],  # First 10
        "feature_importance": predictor.get_feature_importance(10),
        "n_estimators": predictor.model.n_estimators,
        "max_depth": predictor.model.max_depth if hasattr(predictor.model, 'max_depth') else None,
    }
