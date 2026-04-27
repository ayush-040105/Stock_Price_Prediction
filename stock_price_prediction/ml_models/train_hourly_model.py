# ===============================================
# Multi-Company Hourly Model Training
# CatBoost for intraday predictions
# ===============================================

import yfinance as yf
import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.multioutput import MultiOutputRegressor
import joblib
import warnings

warnings.filterwarnings("ignore")

MODEL_PATH = "ml_models/hourly_model.pkl"
LAG_HOURS = 12

COMPANIES = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS",
    "SBIN.NS", "ITC.NS", "LT.NS", "HINDUNILVR.NS", "BAJFINANCE.NS"
]


# ----------------------------------
# TECHNICAL INDICATORS
# ----------------------------------

def add_indicators(df):
    """Add technical indicators for hourly data"""
    
    df["SMA_5"] = df["Close"].rolling(window=5, min_periods=1).mean()
    df["SMA_10"] = df["Close"].rolling(window=10, min_periods=1).mean()
    df["EMA_5"] = df["Close"].ewm(span=5, adjust=False).mean()
    df["EMA_10"] = df["Close"].ewm(span=10, adjust=False).mean()
    df["ROC_5"] = df["Close"].pct_change(periods=5) * 100
    df["Volume_SMA_5"] = df["Volume"].rolling(window=5, min_periods=1).mean()
    df["Volume_Ratio"] = df["Volume"] / df["Volume_SMA_5"]
    df["High_Low_Ratio"] = (df["High"] - df["Low"]) / df["Close"] * 100
    df["Close_Open_Ratio"] = (df["Close"] - df["Open"]) / df["Open"] * 100
    
    return df


# ----------------------------------
# CREATE LAG FEATURES
# ----------------------------------

def create_lag_features(df, lag_hours=LAG_HOURS):
    """Create lag features for hourly prediction"""
    
    base_features = ["Open", "High", "Low", "Close", "Volume"]
    
    for lag in range(1, lag_hours + 1):
        for col in base_features:
            df[f"{col}_lag_{lag}"] = df[col].shift(lag)
    
    return df


# ----------------------------------
# FETCH DATA FOR ONE COMPANY
# ----------------------------------

def fetch_company_hourly(symbol):
    print(f"Fetching hourly data for {symbol}...")
    
    try:
        # Fetch 90 days of hourly data for training
        df = yf.download(symbol, period="90d", interval="1h", progress=False)
        
        if df.empty:
            print(f"No hourly data found for {symbol}")
            return None
        
        # Fix MultiIndex columns
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        
        df.reset_index(inplace=True)
        
        # Rename Date to Datetime if needed
        if "Datetime" not in df.columns and "Date" in df.columns:
            df.rename(columns={"Date": "Datetime"}, inplace=True)
        
        df["Company"] = symbol
        df = df[["Datetime", "Company", "Open", "High", "Low", "Close", "Volume"]]
        
        # Add indicators
        df = add_indicators(df)
        
        # Add lag features
        df = create_lag_features(df)
        
        # Drop NA values
        df.dropna(inplace=True)
        
        print(f"✅ Added {len(df)} hourly rows for {symbol}")
        return df
        
    except Exception as e:
        print(f"Error processing {symbol}: {str(e)}")
        return None


# ----------------------------------
# BUILD DATASET
# ----------------------------------

def build_dataset():
    all_data = []
    
    for company in COMPANIES:
        df = fetch_company_hourly(company)
        if df is not None and len(df) > 0:
            all_data.append(df)
    
    if not all_data:
        raise ValueError("No hourly data collected for any company")
    
    data = pd.concat(all_data, ignore_index=True)
    print(f"Total hourly dataset shape: {data.shape}")
    return data


# ----------------------------------
# TRAIN MODEL
# ----------------------------------

def train_model():
    print("=" * 60)
    print("Training Hourly Stock Prediction Model (CatBoost)")
    print("=" * 60)
    
    try:
        # Build dataset
        data = build_dataset()
        
        if data.empty:
            raise ValueError("No data available for training")
        
        # Keep only numeric columns
        data = data.select_dtypes(include=[np.number])
        
        # Define target columns
        target_cols = ["Open", "High", "Low", "Close"]
        
        # Ensure target columns exist
        target_cols = [col for col in target_cols if col in data.columns]
        
        if not target_cols:
            raise ValueError("Target columns not found in data")
        
        # Features are all columns except targets
        feature_cols = [col for col in data.columns if col not in target_cols]
        
        X = data[feature_cols]
        y = data[target_cols]
        
        print(f"\n📊 Training Data:")
        print(f"   Samples: {len(X)}")
        print(f"   Features: {X.shape[1]}")
        print(f"   Targets: {target_cols}")
        
        if len(X) == 0:
            raise ValueError("No valid training data")
        
        # Train Model
        print("\n🔄 Training CatBoost model for hourly predictions...")
        
        model = MultiOutputRegressor(
            CatBoostRegressor(
                iterations=200,
                depth=6,
                learning_rate=0.05,
                loss_function="RMSE",
                verbose=50,
                random_seed=42,
                allow_writing_files=False
            )
        )
        
        model.fit(X, y)
        
        # Save Model
        model_data = {
            "model": model,
            "features": feature_cols,
            "targets": target_cols
        }
        
        joblib.dump(model_data, MODEL_PATH)
        
        print(f"\n✅ Hourly model saved to: {MODEL_PATH}")
        print(f"   Trained on {len(X)} samples with {X.shape[1]} features")
        
        return True
        
    except Exception as e:
        print(f"❌ Error during training: {str(e)}")
        return False


# ----------------------------------
# MAIN
# ----------------------------------

if __name__ == "__main__":
    train_model()