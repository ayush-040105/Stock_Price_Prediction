# ===============================================
# Daily Prediction Service (Fixed & Enhanced)
# Uses trained CatBoost model + Live yfinance data
# ===============================================

import yfinance as yf
import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ----------------------------------
# CONFIG
# ----------------------------------

MODEL_PATH = "ml_models/catboost_model.pkl"
MAX_FORECAST_DAYS = 14

# ----------------------------------
# LOAD MODEL
# ----------------------------------

try:
    model_data = joblib.load(MODEL_PATH)
    model = model_data["model"]
    feature_cols = model_data["features"]
    target_cols = model_data["targets"]
    print("✅ Daily prediction model loaded successfully")
except Exception as e:
    print(f"⚠️ Warning: Daily model not found: {e}")
    model = None
    feature_cols = []
    target_cols = ["Open", "High", "Low", "Close"]


# ----------------------------------
# TECHNICAL INDICATORS
# ----------------------------------

def add_indicators(df):
    """Add technical indicators for daily data"""
    
    close = df["Close"]
    
    # Simple Moving Averages
    df["SMA_7"] = close.rolling(window=7, min_periods=1).mean()
    df["SMA_14"] = close.rolling(window=14, min_periods=1).mean()
    df["SMA_21"] = close.rolling(window=21, min_periods=1).mean()
    
    # Exponential Moving Averages
    df["EMA_7"] = close.ewm(span=7, adjust=False).mean()
    df["EMA_14"] = close.ewm(span=14, adjust=False).mean()
    df["EMA_21"] = close.ewm(span=21, adjust=False).mean()
    
    # RSI calculation
    delta = close.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df["RSI_14"] = 100 - (100 / (1 + rs))
    
    # Volatility
    df["Volatility_14"] = close.rolling(window=14).std()
    df["Volatility_7"] = close.rolling(window=7).std()
    
    # Price Rate of Change
    df["ROC_5"] = close.pct_change(periods=5) * 100
    df["ROC_10"] = close.pct_change(periods=10) * 100
    
    # Volume indicators
    df["Volume_SMA_7"] = df["Volume"].rolling(window=7, min_periods=1).mean()
    df["Volume_Ratio"] = df["Volume"] / df["Volume_SMA_7"]
    
    # Price range indicators
    df["High_Low_Ratio"] = (df["High"] - df["Low"]) / df["Close"] * 100
    df["Close_Open_Ratio"] = (df["Close"] - df["Open"]) / df["Open"] * 100
    
    # Bollinger Bands (simplified)
    df["BB_Upper"] = close.rolling(window=20).mean() + (close.rolling(window=20).std() * 2)
    df["BB_Lower"] = close.rolling(window=20).mean() - (close.rolling(window=20).std() * 2)
    
    return df


# ----------------------------------
# CREATE LAG FEATURES
# ----------------------------------

def create_lag_features(df, lag_days=30):
    """Create lag features for daily prediction"""
    
    feature_base = [
        "Open", "High", "Low", "Close", "Volume",
        "SMA_7", "SMA_14", "SMA_21",
        "EMA_7", "EMA_14", "EMA_21",
        "RSI_14", "Volatility_14", "Volatility_7",
        "ROC_5", "ROC_10", "Volume_Ratio",
        "High_Low_Ratio", "Close_Open_Ratio"
    ]
    
    # Filter to existing columns
    feature_base = [col for col in feature_base if col in df.columns]
    
    for lag in range(1, lag_days + 1):
        for col in feature_base:
            df[f"{col}_lag_{lag}"] = df[col].shift(lag)
    
    return df


# ----------------------------------
# FETCH COMPANY DATA
# ----------------------------------

def fetch_company_data(symbol, period="6mo"):
    """
    Fetch daily stock data for a company
    
    Args:
        symbol: Stock symbol (e.g., "RELIANCE.NS")
        period: Period to fetch (default "6mo")
    
    Returns:
        DataFrame with daily data
    """
    try:
        df = yf.download(symbol, period=period, progress=False)
        
        if df.empty:
            raise ValueError(f"No stock data found for {symbol}")
        
        # Fix MultiIndex columns
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        
        df.reset_index(inplace=True)
        df["Company"] = symbol
        
        # Ensure required columns exist
        required_cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"Required column {col} not found")
        
        # Select only needed columns
        df = df[["Date", "Company", "Open", "High", "Low", "Close", "Volume"]]
        
        # Add indicators and lag features
        df = add_indicators(df)
        df = create_lag_features(df)
        
        # Drop NaN values
        df.dropna(inplace=True)
        
        print(f"✅ Fetched {len(df)} daily records for {symbol}")
        return df
    
    except Exception as e:
        print(f"❌ Error fetching data for {symbol}: {e}")
        raise


# ----------------------------------
# PREPARE LATEST FEATURES
# ----------------------------------

def prepare_latest_features(df):
    """Prepare feature vector from latest row"""
    
    latest_row = df.iloc[-1]
    
    # Ensure all feature columns exist
    for col in feature_cols:
        if col not in latest_row.index:
            latest_row[col] = 0
    
    X = latest_row[feature_cols].values.reshape(1, -1)
    
    return X


# ----------------------------------
# RECURSIVE FORECAST (FIXED)
# ----------------------------------

def predict_future(symbol, days_ahead):
    """
    Predict stock prices for future days
    
    Args:
        symbol: Stock symbol
        days_ahead: Number of days to predict (1-14)
    
    Returns:
        List of predictions with date, open, high, low, close
    """
    
    if model is None:
        raise ValueError("Daily model not loaded. Please train the model first.")
    
    if days_ahead < 1 or days_ahead > MAX_FORECAST_DAYS:
        raise ValueError(f"Days must be between 1 and {MAX_FORECAST_DAYS}")
    
    # Fetch historical data
    df = fetch_company_data(symbol)
    
    if df.empty:
        raise ValueError(f"No data available for {symbol}")
    
    predictions = []
    
    # Prepare initial features
    X = prepare_latest_features(df)
    
    base_date = df["Date"].iloc[-1]
    current_df = df.copy()
    
    for day in range(days_ahead):
        try:
            # Make prediction (returns array of [Open, High, Low, Close])
            pred = model.predict(X)[0]
            
            # Calculate next date (skip weekends for realistic trading)
            next_date = base_date + timedelta(days=day + 1)
            while next_date.weekday() >= 5:  # Skip Saturday (5) and Sunday (6)
                next_date += timedelta(days=1)
            
            # Store all OHLC values
            prediction = {
                "date": str(next_date.date()),
                "open": float(pred[0]),
                "high": float(pred[1]),
                "low": float(pred[2]),
                "close": float(pred[3])
            }
            predictions.append(prediction)
            
            # For recursive prediction: create new row with predicted values
            if day < days_ahead - 1:
                # Create new row for next iteration
                new_row = current_df.iloc[-1].copy()
                new_row["Open"] = pred[0]
                new_row["High"] = pred[1]
                new_row["Low"] = pred[2]
                new_row["Close"] = pred[3]
                
                # Append to dataframe
                current_df = pd.concat([current_df, pd.DataFrame([new_row])], ignore_index=True)
                
                # Recalculate indicators and lags
                current_df = add_indicators(current_df)
                current_df = create_lag_features(current_df)
                current_df.dropna(inplace=True)
                
                if not current_df.empty:
                    X = prepare_latest_features(current_df)
        
        except Exception as e:
            print(f"⚠️ Warning: Error in recursive prediction step {day+1}: {e}")
            break
    
    return predictions


# ----------------------------------
# NEXT DAY PREDICTION
# ----------------------------------

def predict_next_day(symbol):
    """Predict next day's stock prices"""
    predictions = predict_future(symbol, 1)
    if predictions:
        return predictions[0]
    return None


# ----------------------------------
# CALCULATE PRICE CHANGE
# ----------------------------------

def calculate_price_change(current_close, predicted_close):
    """Calculate price change percentage"""
    if current_close == 0:
        return 0
    change = ((predicted_close - current_close) / current_close) * 100
    return change


# ----------------------------------
# GET CURRENT_PRICE
# ----------------------------------

def get_current_price(symbol):
    """Get current/latest price for a symbol"""
    try:
        df = fetch_company_data(symbol, period="5d")
        if not df.empty:
            return float(df["Close"].iloc[-1])
        return None
    except:
        return None


# For testing
if __name__ == "__main__":
    print("=" * 50)
    print("Daily Prediction Service Test")
    print("=" * 50)
    
    if model is not None:
        try:
            # Test next day prediction
            result = predict_next_day("RELIANCE.NS")
            if result:
                print(f"\n✅ Next day prediction for RELIANCE.NS:")
                print(f"  Date: {result['date']}")
                print(f"  Open: ₹{result['open']:.2f}")
                print(f"  High: ₹{result['high']:.2f}")
                print(f"  Low: ₹{result['low']:.2f}")
                print(f"  Close: ₹{result['close']:.2f}")
            
            # Test multi-day prediction
            results = predict_future("TCS.NS", 5)
            print(f"\n✅ 5-day prediction for TCS.NS:")
            for r in results:
                print(f"  {r['date']}: Open ₹{r['open']:.2f} | Close ₹{r['close']:.2f}")
        
        except Exception as e:
            print(f"❌ Test failed: {e}")
    else:
        print("⚠️ Model not loaded. Please train the model first.")