# ===============================================
# Hourly Prediction Service (Fixed & Enhanced)
# ===============================================

import yfinance as yf
import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ----------------------------------
# LOAD MODEL
# ----------------------------------

MODEL_PATH = "ml_models/hourly_model.pkl"

try:
    model_data = joblib.load(MODEL_PATH)
    model = model_data["model"]
    feature_cols = model_data["features"]
    print("✅ Hourly model loaded successfully")
except Exception as e:
    print(f"⚠️ Warning: Hourly model not found: {e}")
    model = None
    feature_cols = []


# ----------------------------------
# ADD TECHNICAL INDICATORS
# ----------------------------------

def add_indicators(df):
    """Add technical indicators for hourly data"""
    
    # Simple Moving Averages
    df["SMA_5"] = df["Close"].rolling(window=5, min_periods=1).mean()
    df["SMA_10"] = df["Close"].rolling(window=10, min_periods=1).mean()
    
    # Exponential Moving Averages
    df["EMA_5"] = df["Close"].ewm(span=5, adjust=False).mean()
    df["EMA_10"] = df["Close"].ewm(span=10, adjust=False).mean()
    
    # Price Rate of Change
    df["ROC_5"] = df["Close"].pct_change(periods=5) * 100
    
    # Volume indicators
    df["Volume_SMA_5"] = df["Volume"].rolling(window=5, min_periods=1).mean()
    df["Volume_Ratio"] = df["Volume"] / df["Volume_SMA_5"]
    
    # Price range
    df["High_Low_Ratio"] = (df["High"] - df["Low"]) / df["Close"] * 100
    df["Close_Open_Ratio"] = (df["Close"] - df["Open"]) / df["Open"] * 100
    
    return df


# ----------------------------------
# CREATE LAG FEATURES
# ----------------------------------

def create_lag_features(df, lag_hours=12):
    """Create lag features for hourly prediction"""
    
    base_features = ["Open", "High", "Low", "Close", "Volume"]
    
    for lag in range(1, lag_hours + 1):
        for col in base_features:
            df[f"{col}_lag_{lag}"] = df[col].shift(lag)
    
    return df


# ----------------------------------
# FETCH HOURLY DATA
# ----------------------------------

def fetch_hourly_data(symbol, periods_back=60):
    """
    Fetch hourly stock data
    
    Args:
        symbol: Stock symbol (e.g., "RELIANCE.NS")
        periods_back: Number of days to fetch (default 60)
    
    Returns:
        DataFrame with hourly data
    """
    try:
        df = yf.download(symbol, period=f"{periods_back}d", interval="1h", progress=False)
        
        if df.empty:
            raise ValueError(f"No hourly data found for {symbol}")
        
        # Fix MultiIndex columns if present
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        
        df.reset_index(inplace=True)
        
        # Rename Datetime column if needed
        if "Datetime" not in df.columns and "Date" in df.columns:
            df.rename(columns={"Date": "Datetime"}, inplace=True)
        
        # Ensure Datetime is proper
        if "Datetime" in df.columns:
            df["Datetime"] = pd.to_datetime(df["Datetime"])
        
        print(f"✅ Fetched {len(df)} hourly records for {symbol}")
        return df
    
    except Exception as e:
        print(f"❌ Error fetching hourly data: {e}")
        raise


# ----------------------------------
# PREPARE FEATURES FOR PREDICTION
# ----------------------------------

def prepare_features(df, feature_cols):
    """Prepare feature vector for prediction"""
    
    # Add indicators
    df = add_indicators(df)
    
    # Add lag features
    df = create_lag_features(df)
    
    # Drop rows with NaN
    df = df.dropna().copy()
    
    if df.empty:
        raise ValueError("Not enough data for prediction after feature engineering")
    
    # Select only numeric columns
    df = df.select_dtypes(include=[np.number])
    
    # Ensure all required features exist
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0
    
    return df


# ----------------------------------
# RECURSIVE PREDICTION
# ----------------------------------

def predict_hourly(symbol, hours_ahead=6):
    """
    Predict stock prices for next N hours
    
    Args:
        symbol: Stock symbol (e.g., "RELIANCE.NS")
        hours_ahead: Number of hours to predict (default 6)
    
    Returns:
        dict with actual and predicted values
    """
    
    if model is None:
        raise ValueError("Hourly model not loaded. Please train the model first.")
    
    # Fetch historical data
    df = fetch_hourly_data(symbol)
    
    if df.empty:
        raise ValueError(f"No data found for {symbol}")
    
    # Get actual data for last 6-12 hours (for comparison)
    actual_data = df.tail(12)[["Datetime", "Open", "High", "Low", "Close"]].copy()
    
    # Prepare features
    df_features = prepare_features(df, feature_cols)
    
    if df_features.empty:
        raise ValueError("Failed to prepare features for prediction")
    
    # Get latest row for initial prediction
    latest = df_features.iloc[-1].copy()
    X = latest[feature_cols].values.reshape(1, -1)
    
    # Store predictions
    predictions = []
    current_df = df_features.copy()
    current_latest = latest.copy()
    
    last_time = actual_data["Datetime"].iloc[-1]
    
    for i in range(hours_ahead):
        try:
            # Make prediction
            pred = model.predict(X)[0]
            
            # Next timestamp
            next_time = last_time + timedelta(hours=i + 1)
            
            # Store prediction
            predictions.append({
                "time": next_time.strftime("%Y-%m-%d %H:%M:%S"),
                "hour": i + 1,
                "open": float(pred[0]),
                "high": float(pred[1]),
                "low": float(pred[2]),
                "close": float(pred[3])
            })
            
            # For recursive prediction: create new row with predicted values
            new_row = current_latest.copy()
            new_row["Open"] = pred[0]
            new_row["High"] = pred[1]
            new_row["Low"] = pred[2]
            new_row["Close"] = pred[3]
            
            # Append to dataframe
            current_df = pd.concat([current_df, pd.DataFrame([new_row])], ignore_index=True)
            
            # Recalculate features
            current_df = add_indicators(current_df)
            current_df = create_lag_features(current_df)
            current_df = current_df.dropna().copy()
            current_df = current_df.select_dtypes(include=[np.number])
            
            # Ensure features exist
            for col in feature_cols:
                if col not in current_df.columns:
                    current_df[col] = 0
            
            if not current_df.empty:
                current_latest = current_df.iloc[-1].copy()
                X = current_latest[feature_cols].values.reshape(1, -1)
        
        except Exception as e:
            print(f"⚠️ Warning: Error in recursive prediction step {i+1}: {e}")
            break
    
    # Format actual data for response
    actual = []
    for _, row in actual_data.iterrows():
        actual.append({
            "time": row["Datetime"].strftime("%Y-%m-%d %H:%M:%S"),
            "open": float(row["Open"]),
            "high": float(row["High"]),
            "low": float(row["Low"]),
            "close": float(row["Close"])
        })
    
    # Calculate accuracy metrics (actual vs predicted for existing hours)
    accuracy_metrics = calculate_accuracy_metrics(actual[-6:], predictions[:len(actual[-6:])])
    
    return {
        "symbol": symbol,
        "actual": actual[-12:],  # Last 12 hours of actual data
        "predictions": predictions,
        "accuracy": accuracy_metrics,
        "prediction_hours": hours_ahead
    }


# ----------------------------------
# CALCULATE ACCURACY METRICS
# ----------------------------------

def calculate_accuracy_metrics(actual_list, predicted_list):
    """
    Calculate accuracy metrics for model evaluation
    
    Args:
        actual_list: List of actual values
        predicted_list: List of predicted values
    
    Returns:
        dict with accuracy metrics
    """
    if len(actual_list) == 0 or len(predicted_list) == 0:
        return {"error": "Not enough data for accuracy calculation"}
    
    try:
        # Align lengths
        min_len = min(len(actual_list), len(predicted_list))
        if min_len == 0:
            return {"error": "No matching data points"}
        
        actual_close = [a["close"] for a in actual_list[-min_len:]]
        predicted_close = [p["close"] for p in predicted_list[:min_len]]
        
        # Calculate MAPE (Mean Absolute Percentage Error)
        mape = np.mean(np.abs((np.array(actual_close) - np.array(predicted_close)) / np.array(actual_close))) * 100
        
        # Calculate RMSE
        rmse = np.sqrt(np.mean((np.array(actual_close) - np.array(predicted_close)) ** 2))
        
        # Calculate accuracy percentage
        accuracy = max(0, 100 - mape)
        
        return {
            "mape": round(mape, 2),
            "rmse": round(rmse, 2),
            "accuracy": round(accuracy, 2),
            "data_points": min_len
        }
    
    except Exception as e:
        return {"error": str(e)}


# ----------------------------------
# GET MODEL_INFO
# ----------------------------------

def get_model_info():
    """Get information about the loaded model"""
    return {
        "model_loaded": model is not None,
        "feature_count": len(feature_cols) if feature_cols else 0,
        "features": feature_cols[:10] if feature_cols else []  # First 10 features
    }


# For testing
if __name__ == "__main__":
    print("=" * 50)
    print("Hourly Prediction Service Test")
    print("=" * 50)
    
    # Test model info
    info = get_model_info()
    print(f"\n📊 Model Info:")
    print(f"  Loaded: {info['model_loaded']}")
    print(f"  Features: {info['feature_count']}")
    
    # Test prediction
    if info['model_loaded']:
        try:
            result = predict_hourly("RELIANCE.NS", hours_ahead=6)
            print(f"\n✅ Prediction successful for {result['symbol']}")
            print(f"  Actual points: {len(result['actual'])}")
            print(f"  Predictions: {len(result['predictions'])}")
            if 'accuracy' in result and 'accuracy' in result['accuracy']:
                print(f"  Model Accuracy: {result['accuracy']['accuracy']}%")
        except Exception as e:
            print(f"❌ Prediction failed: {e}")