from fastapi import APIRouter, HTTPException, Query
from backend.services.hourly_service import predict_hourly, get_model_info

router = APIRouter()


@router.get("/predict/hourly/{symbol}")
def get_hourly_prediction(
    symbol: str,
    hours: int = Query(6, ge=1, le=12, description="Number of hours to predict (1-12)")
):
    """
    Get hourly stock price predictions
    
    Args:
        symbol: Stock symbol (e.g., RELIANCE.NS)
        hours: Number of hours to predict (default 6, max 12)
    
    Returns:
        Dictionary with actual data and predictions
    """
    try:
        result = predict_hourly(symbol.upper(), hours_ahead=hours)
        return result
    except Exception as e:
        print(f"ERROR in hourly prediction: {e}")
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/hourly/model-info")
def hourly_model_info():
    """Get information about the hourly prediction model"""
    try:
        return get_model_info()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))