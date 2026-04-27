from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
from backend.services.prediction_service import predict_future, predict_next_day

router = APIRouter()


class FuturePredictionRequest(BaseModel):
    symbol: str
    days_ahead: int


@router.get("/predict/next-day/{symbol}")
def get_next_day_prediction(symbol: str):
    """Get prediction for next trading day"""
    try:
        result = predict_next_day(symbol.upper())
        if result is None:
            raise HTTPException(status_code=404, detail="Could not generate prediction")
        return {"prediction": result}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/predict/future")
def get_future_prediction(request: FuturePredictionRequest):
    """Get predictions for multiple days ahead (1-14 days)"""
    try:
        if request.days_ahead < 1 or request.days_ahead > 14:
            raise HTTPException(status_code=400, detail="Days must be between 1 and 14")
        
        result = predict_future(request.symbol.upper(), request.days_ahead)
        return {"predictions": result}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))