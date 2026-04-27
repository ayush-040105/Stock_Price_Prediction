from fastapi import APIRouter, HTTPException, Query
from backend.services.sentiment_service import combined_prediction

router = APIRouter()


@router.get("/predict/combined/{symbol}")
def get_combined_prediction(
    symbol: str,
    days_ahead: int = Query(1, ge=1, le=14, description="Days ahead to predict")
):
    """
    Get combined price prediction + sentiment analysis
    
    Args:
        symbol: Stock symbol
        days_ahead: Number of days to predict (1-14)
    
    Returns:
        Combined result with price prediction, sentiment score, and trading signal
    """
    try:
        result = combined_prediction(symbol.upper(), days_ahead)
        if "error" in result:
            raise HTTPException(status_code=400, detail=result["error"])
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))