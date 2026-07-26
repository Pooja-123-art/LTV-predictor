"""
Customer Lifetime Value (LTV) Prediction API
FastAPI Backend - Deploy to Render
"""

import os
import joblib
import numpy as np
from typing import List, Dict, Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

# ============================================================
# Configuration
# ============================================================
APP_TITLE = "Customer LTV Prediction API"
APP_VERSION = "1.0.0"
MODEL_PATH = os.path.join(os.path.dirname(__file__), "ltv_model.pkl")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "scaler.pkl")

# ============================================================
# Initialize FastAPI App
# ============================================================
app = FastAPI(
    title=APP_TITLE,
    version=APP_VERSION,
    description="Predict Customer Lifetime Value tiers using Random Forest ML",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Enable CORS for Vercel frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://*.vercel.app",
        "http://localhost:3000",
        "http://127.0.0.1:5500",
        "http://localhost:8080",
        "*",  # Remove in production if you want stricter control
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# ============================================================
# Load Model & Scaler at Startup
# ============================================================
model = None
scaler = None
feature_columns = [
    "tenure_months",
    "monthly_spend",
    "total_transactions",
    "support_tickets",
    "avg_order_value",
    "days_since_last_purchase",
    "referral_count",
    "discount_usage_rate",
]

@app.on_event("startup")
def load_model_and_scaler():
    """Load the trained model and scaler on startup."""
    global model, scaler
    
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    if not os.path.exists(SCALER_PATH):
        raise FileNotFoundError(f"Scaler file not found: {SCALER_PATH}")
    
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    
    print("✅ Model and Scaler loaded successfully!")
    print(f"   Model classes: {model.classes_}")
    print(f"   Features: {feature_columns}")

# ============================================================
# Pydantic Models
# ============================================================
class CustomerFeatures(BaseModel):
    tenure_months: int = Field(..., ge=1, le=120, description="Customer tenure in months")
    monthly_spend: float = Field(..., ge=0, le=10000, description="Average monthly spend in USD")
    total_transactions: int = Field(..., ge=0, le=1000, description="Total number of transactions")
    support_tickets: int = Field(..., ge=0, le=100, description="Number of support tickets raised")
    avg_order_value: float = Field(..., ge=0, le=5000, description="Average order value in USD")
    days_since_last_purchase: int = Field(..., ge=0, le=365, description="Days since last purchase")
    referral_count: int = Field(..., ge=0, le=50, description="Number of referrals made")
    discount_usage_rate: float = Field(..., ge=0, le=1, description="Discount usage rate (0-1)")

    class Config:
        json_schema_extra = {
            "example": {
                "tenure_months": 24,
                "monthly_spend": 150.0,
                "total_transactions": 45,
                "support_tickets": 2,
                "avg_order_value": 120.0,
                "days_since_last_purchase": 15,
                "referral_count": 3,
                "discount_usage_rate": 0.3
            }
        }

class PredictionResponse(BaseModel):
    predicted_tier: str
    confidence_scores: Dict[str, float]
    tier_color: str
    tier_emoji: str
    top_features: List[Dict[str, Any]]
    input_summary: Dict[str, Any]

class HealthResponse(BaseModel):
    status: str
    version: str
    model_loaded: bool
    scaler_loaded: bool

# ============================================================
# Helper Functions
# ============================================================
def get_tier_styling(tier: str) -> tuple:
    """Return color and emoji based on LTV tier."""
    styling = {
        "High Value": ("green", "💎", "bg-green-100 text-green-800 border-green-300"),
        "Medium Value": ("yellow", "⭐", "bg-yellow-100 text-yellow-800 border-yellow-300"),
        "Low Value": ("red", "⚠️", "bg-red-100 text-red-800 border-red-300"),
    }
    return styling.get(tier, ("gray", "❓", "bg-gray-100 text-gray-800 border-gray-300"))

def get_feature_importance() -> List[Dict[str, Any]]:
    """Return feature importance from the model."""
    importances = model.feature_importances_
    features_with_importance = [
        {"feature": feature, "importance": round(float(imp), 4)}
        for feature, imp in zip(feature_columns, importances)
    ]
    return sorted(features_with_importance, key=lambda x: x["importance"], reverse=True)

# ============================================================
# API Endpoints
# ============================================================
@app.get("/", response_model=HealthResponse)
def health_check():
    """Root endpoint for health checks."""
    return HealthResponse(
        status="healthy",
        version=APP_VERSION,
        model_loaded=model is not None,
        scaler_loaded=scaler is not None
    )

@app.get("/health", response_model=HealthResponse)
def health_check_alt():
    """Alternative health check endpoint."""
    return health_check()

@app.post("/predict", response_model=PredictionResponse)
def predict_ltv(features: CustomerFeatures):
    """
    Predict Customer Lifetime Value tier based on input features.
    
    Returns the predicted tier with confidence scores and feature importance.
    """
    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Model or scaler not loaded")
    
    try:
        # Extract features in correct order
        input_array = np.array([[
            features.tenure_months,
            features.monthly_spend,
            features.total_transactions,
            features.support_tickets,
            features.avg_order_value,
            features.days_since_last_purchase,
            features.referral_count,
            features.discount_usage_rate,
        ]])
        
        # Scale features
        input_scaled = scaler.transform(input_array)
        
        # Predict
        prediction = model.predict(input_scaled)[0]
        probabilities = model.predict_proba(input_scaled)[0]
        
        # Build confidence scores
        confidence_scores = {
            str(cls): round(float(prob), 4)
            for cls, prob in zip(model.classes_, probabilities)
        }
        
        # Get tier styling
        color, emoji, _ = get_tier_styling(prediction)
        
        # Get feature importance
        top_features = get_feature_importance()
        
        # Build input summary
        input_summary = features.model_dump()
        
        return PredictionResponse(
            predicted_tier=str(prediction),
            confidence_scores=confidence_scores,
            tier_color=color,
            tier_emoji=emoji,
            top_features=top_features,
            input_summary=input_summary
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.post("/predict-batch")
def predict_batch(features_list: List[CustomerFeatures]):
    """
    Batch prediction endpoint for multiple customers.
    """
    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Model or scaler not loaded")
    
    try:
        input_arrays = []
        for features in features_list:
            input_arrays.append([
                features.tenure_months,
                features.monthly_spend,
                features.total_transactions,
                features.support_tickets,
                features.avg_order_value,
                features.days_since_last_purchase,
                features.referral_count,
                features.discount_usage_rate,
            ])
        
        input_array = np.array(input_arrays)
        input_scaled = scaler.transform(input_array)
        
        predictions = model.predict(input_scaled)
        probabilities = model.predict_proba(input_scaled)
        
        results = []
        for i, (pred, probs) in enumerate(zip(predictions, probabilities)):
            color, emoji, _ = get_tier_styling(pred)
            results.append({
                "customer_index": i,
                "predicted_tier": str(pred),
                "confidence_scores": {
                    str(cls): round(float(prob), 4)
                    for cls, prob in zip(model.classes_, probs)
                },
                "tier_color": color,
                "tier_emoji": emoji
            })
        
        return {"batch_results": results, "total_processed": len(results)}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {str(e)}")

# ============================================================
# Run Server (for local development)
# ============================================================
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)