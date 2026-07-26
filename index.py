from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import os

# Important: Vercel-ku path correctly load aaga os.path use pannanum
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model and scaler using absolute path
model = joblib.load(os.path.join(BASE_DIR, "ltv_model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))

class CustomerInput(BaseModel):
    tenure_months: int
    monthly_spend: float
    total_transactions: int
    support_tickets: int
    avg_order_value: float
    days_since_last_purchase: int
    referral_count: int
    discount_usage_rate: float

@app.get("/api/health")
def health():
    return {"status": "ok"}

@app.post("/api/predict")
def predict(data: CustomerInput):
    # Model prediction logic
    input_data = [[
        data.tenure_months, data.monthly_spend, data.total_transactions,
        data.support_tickets, data.avg_order_value, data.days_since_last_purchase,
        data.referral_count, data.discount_usage_rate
    ]]
    scaled_data = scaler.transform(input_data)
    prediction = model.predict(scaled_data)
    
    return {"predicted_ltv_tier": str(prediction[0])}
