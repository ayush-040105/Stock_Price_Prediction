# ===============================================
# Multi-Company Stock Prediction Model Training
# CatBoost + Indicators + Lag Features
# ===============================================

import yfinance as yf
import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.multioutput import MultiOutputRegressor
import joblib
import warnings
warnings.filterwarnings('ignore')

# ----------------------------------
# CONFIG
# ----------------------------------

COMPANIES = [
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "SBIN.NS",
    "ITC.NS",
    "LT.NS",
    "HINDUNILVR.NS",
    "BAJFINANCE.NS"
]

LAG_DAYS = 30
MODEL_PATH = "ml_models/catboost_model.pkl"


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
# PROCESS SINGLE COMPANY
# ----------------------------------

def process_company(symbol):
    print(f"Fetching {symbol}...")
    
    try:
        df = yf.download(symbol, period="3y", progress=False)
        
        if df.empty:
            print(f"No data found for {symbol}")
            return None
        
        # Flatten column names if multi-index
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        
        df.reset_index(inplace=True)
        df["Company"] = symbol
        
        # Select only needed columns
        df = df[["Date", "Company", "Open", "High", "Low", "Close", "Volume"]]
        
        # Add indicators
        df = add_indicators(df)
        
        # Add lag features
        df = create_lag_features(df)
        
        # Drop NA values
        df.dropna(inplace=True)
        
        print(f"✅ Added {len(df)} rows for {symbol}")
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
        df = process_company(company)
        if df is not None and len(df) > 0:
            all_data.append(df)
    
    if not all_data:
        raise ValueError("No data collected for any company")
    
    data = pd.concat(all_data, ignore_index=True)
    print(f"Total dataset shape: {data.shape}")
    return data


# ----------------------------------
# TRAIN MODEL
# ----------------------------------

def train_model():
    print("=" * 60)
    print("Training Daily Stock Prediction Model (CatBoost)")
    print("=" * 60)
    
    try:
        # Build dataset
        data = build_dataset()
        
        # Define target columns
        target_cols = ["Open", "High", "Low", "Close"]
        
        # Features - exclude non-feature columns
        exclude_cols = ["Date", "Company"] + target_cols
        feature_cols = [col for col in data.columns if col not in exclude_cols]
        
        X = data[feature_cols]
        y = data[target_cols]
        
        # Remove rows where target has NaN
        valid_mask = ~y.isna().any(axis=1)
        X = X[valid_mask]
        y = y[valid_mask]
        
        print(f"\n📊 Training Data:")
        print(f"   Samples: {len(X)}")
        print(f"   Features: {X.shape[1]}")
        print(f"   Targets: {target_cols}")
        
        if len(X) == 0:
            raise ValueError("No valid training data after removing NaN values")
        
        # Train Model
        print("\n🔄 Training CatBoost model...")
        
        base_model = CatBoostRegressor(
            iterations=300,
            depth=6,
            learning_rate=0.05,
            loss_function="RMSE",
            verbose=50,
            random_seed=42,
            allow_writing_files=False
        )
        
        model = MultiOutputRegressor(base_model)
        model.fit(X, y)
        
        # Save Model and metadata
        model_data = {
            'model': model,
            'features': feature_cols,
            'targets': target_cols
        }
        
        joblib.dump(model_data, MODEL_PATH)
        
        print(f"\n✅ Daily model saved to: {MODEL_PATH}")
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