"""Local Swiggy Care Copilot API."""
from datetime import date
from threading import RLock
from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from typing import Annotated
from src.predict import predict_one, load_model
from src.text import classify_ticket
from src.agent import run_agent
from src.memory import Memory

app = FastAPI(title='Swiggy Care Copilot', version='2.0')
NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]

class OrderInput(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    order_id: str = Field(pattern=r'^ORD[0-9]{6}$')
    customer_id: NonEmpty
    order_date: date
    order_hour: int = Field(ge=0, le=23)
    city: NonEmpty
    city_tier: Literal['Metro', 'Tier-2']
    cuisine_category: Literal['Biryani','Chinese','Desserts','Fast Food','North Indian','South Indian']
    membership_level: Literal['Basic','Silver','Gold']
    payment_mode: Literal['Card','Cash on Delivery','UPI','Wallet']
    weather: Literal['Clear','Rain']
    items_count: int = Field(gt=0)
    order_value_inr: float = Field(ge=0)
    delivery_distance_km: float = Field(ge=0)
    promised_eta_min: float = Field(gt=0)
    actual_delivery_min: float = Field(ge=0)
    restaurant_rating: float = Field(ge=0, le=5)
    customer_age: float = Field(ge=0, le=120)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(ge=0)
    high_value_outlier: int = Field(ge=0, le=1)

class TicketInput(BaseModel):
    text: NonEmpty

class AskInput(BaseModel):
    message: NonEmpty
    session_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]

sessions: dict[str, Memory] = {}
session_lock = RLock()

@app.get('/health')
def health():
    bundle = load_model('v2')
    return {'status': 'ok', 'model_version': bundle['version']}

@app.post('/predict-risk')
def risk(order: OrderInput):
    try:
        return predict_one(order.model_dump(mode='json'))
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

@app.post('/triage')
def triage(ticket: TicketInput):
    return classify_ticket(ticket.text)

@app.post('/ask')
def ask(request: AskInput):
    # Serialize access to mutable session memory in this local demo.
    with session_lock:
        if request.session_id not in sessions:
            sessions[request.session_id] = Memory()
        result = run_agent(request.message, sessions[request.session_id])
    return {'answer': result['answer'], 'trace': result['trace']}
