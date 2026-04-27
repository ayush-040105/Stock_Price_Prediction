# ===============================================
# Sentiment Analysis Service (Fixed)
# Uses FinBERT for financial news sentiment
# ===============================================

import os
import requests
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from backend.services.prediction_service import predict_future, get_current_price
import warnings
warnings.filterwarnings('ignore')

# =====================================================
# CONFIG
# =====================================================

# Get API key from environment variable (for security)
NEWS_API_KEY = os.environ.get("NEWS_API_KEY", "c8684555fb964ae2b46096326df0cfc9")
# Note: In production, always use environment variables!
# Set: export NEWS_API_KEY="your_api_key"

MODEL_NAME = "ProsusAI/finbert"

# Load FinBERT model
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    labels = ["Negative", "Neutral", "Positive"]
    print("✅ FinBERT sentiment model loaded successfully")
except Exception as e:
    print(f"⚠️ Warning: FinBERT model not loaded: {e}")
    tokenizer = None
    model = None
    labels = ["Negative", "Neutral", "Positive"]


# =====================================================
# COMPANY NAME MAPPING
# =====================================================

COMPANY_NAME_MAP = {
    "RELIANCE.NS": "Reliance Industries",
    "TCS.NS": "Tata Consultancy Services",
    "INFY.NS": "Infosys",
    "HDFCBANK.NS": "HDFC Bank",
    "ICICIBANK.NS": "ICICI Bank",
    "SBIN.NS": "State Bank of India",
    "ITC.NS": "ITC Limited",
    "LT.NS": "Larsen & Toubro",
    "HINDUNILVR.NS": "Hindustan Unilever",
    "BAJFINANCE.NS": "Bajaj Finance"
}


# =====================================================
# FETCH NEWS FROM NEWSAPI
# =====================================================

def fetch_news(symbol, max_articles=10):
    """
    Fetch recent news articles for a company
    
    Args:
        symbol: Stock symbol
        max_articles: Maximum number of articles to fetch
    
    Returns:
        List of news article texts
    """
    try:
        # Get company name from mapping
        company_name = COMPANY_NAME_MAP.get(symbol.upper(), symbol.replace(".NS", ""))
        
        url = (
            f"https://newsapi.org/v2/everything?"
            f"q={company_name}&"
            f"language=en&"
            f"sortBy=publishedAt&"
            f"pageSize={max_articles}&"
            f"apiKey={NEWS_API_KEY}"
        )
        
        response = requests.get(url, timeout=10)
        
        if response.status_code != 200:
            print(f"News API error: {response.status_code}")
            return []
        
        data = response.json()
        articles = data.get("articles", [])
        
        news_list = []
        for article in articles:
            title = article.get("title", "")
            description = article.get("description", "")
            
            # Combine title and description
            combined_text = title
            if description:
                combined_text += " " + description
            
            if combined_text and len(combined_text) > 20:
                news_list.append(combined_text[:512])  # Truncate for model
        
        print(f"✅ Fetched {len(news_list)} news articles for {company_name}")
        return news_list
    
    except requests.exceptions.Timeout:
        print("News API timeout")
        return []
    except Exception as e:
        print(f"News Fetch Error: {e}")
        return []


# =====================================================
# FINBERT SENTIMENT PREDICTION
# =====================================================

def predict_sentiment(text):
    """
    Predict sentiment of a text using FinBERT
    
    Args:
        text: Text to analyze
    
    Returns:
        Tuple of (negative, neutral, positive) probabilities
    """
    if tokenizer is None or model is None:
        # Return neutral if model not available
        return [0.1, 0.8, 0.1]
    
    try:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        probs = torch.softmax(outputs.logits, dim=1)
        return probs.squeeze().tolist()
    
    except Exception as e:
        print(f"Sentiment prediction error: {e}")
        return [0.1, 0.8, 0.1]


# =====================================================
# CALCULATE SENTIMENT SCORE
# =====================================================

def calculate_sentiment_score(company_symbol):
    """
    Calculate overall sentiment score for a company
    
    Args:
        company_symbol: Stock symbol
    
    Returns:
        Sentiment score between -1 (very negative) and +1 (very positive)
    """
    news_list = fetch_news(company_symbol)
    
    if not news_list:
        print(f"No news found for {company_symbol}, returning neutral sentiment")
        return 0.0
    
    scores = []
    
    for news in news_list:
        try:
            neg, neu, pos = predict_sentiment(news)
            # Score: positive - negative (range: -1 to +1)
            score = pos - neg
            scores.append(score)
        except Exception as e:
            print(f"Error processing news: {e}")
            continue
    
    if not scores:
        return 0.0
    
    avg_score = sum(scores) / len(scores)
    # Round to 3 decimal places
    return round(avg_score, 3)


# =====================================================
# GET SENTIMENT_LABEL
# =====================================================

def get_sentiment_label(score):
    """Convert sentiment score to readable label"""
    if score >= 0.3:
        return "Bullish", "Positive sentiment detected from news"
    elif score <= -0.3:
        return "Bearish", "Negative sentiment detected from news"
    else:
        return "Neutral", "Mixed or neutral sentiment"


# =====================================================
# COMBINED PRICE + SENTIMENT ENGINE
# =====================================================

def combined_prediction(symbol, days_ahead=1):
    """
    Combine price prediction with sentiment analysis
    
    Args:
        symbol: Stock symbol
        days_ahead: Number of days to predict (1-14)
    
    Returns:
        Dictionary with combined prediction results
    """
    try:
        # Get price predictions
        price_predictions = predict_future(symbol, days_ahead)
        
        if not price_predictions:
            return {
                "error": f"Could not generate price predictions for {symbol}",
                "symbol": symbol
            }
        
        # Get last prediction (the one user requested)
        last_prediction = price_predictions[-1]
        
        # Get current price for comparison
        current_price = get_current_price(symbol)
        
        # Calculate price change
        price_change = last_prediction["close"] - last_prediction["open"]
        price_change_percent = (price_change / last_prediction["open"]) * 100 if last_prediction["open"] > 0 else 0
        
        # Get sentiment score
        sentiment_score_val = calculate_sentiment_score(symbol)
        sentiment_label, sentiment_reason = get_sentiment_label(sentiment_score_val)
        
        # Decision logic based on price trend + sentiment
        final_signal, signal_reason = get_trading_signal(
            price_change_percent, 
            sentiment_score_val
        )
        
        # Calculate volume estimate (based on historical average)
        estimated_volume = estimate_trading_volume(symbol)
        
        return {
            "symbol": symbol,
            "prediction_date": last_prediction["date"],
            "predicted_open": round(last_prediction["open"], 2),
            "predicted_high": round(last_prediction["high"], 2),
            "predicted_low": round(last_prediction["low"], 2),
            "predicted_close": round(last_prediction["close"], 2),
            "current_price": round(current_price, 2) if current_price else None,
            "price_change_percent": round(price_change_percent, 2),
            "sentiment_score": sentiment_score_val,
            "sentiment_label": sentiment_label,
            "sentiment_reason": sentiment_reason,
            "final_signal": final_signal,
            "signal_reason": signal_reason,
            "estimated_volume": estimated_volume,
            "days_ahead": days_ahead
        }
    
    except Exception as e:
        print(f"Combined prediction error: {e}")
        return {
            "error": str(e),
            "symbol": symbol
        }


# =====================================================
# TRADING SIGNAL LOGIC
# =====================================================

def get_trading_signal(price_change_percent, sentiment_score):
    """
    Generate trading signal based on price and sentiment
    
    Args:
        price_change_percent: Predicted price change percentage
        sentiment_score: Sentiment score (-1 to +1)
    
    Returns:
        Tuple of (signal, reason)
    """
    # Strong Buy conditions
    if price_change_percent > 2 and sentiment_score > 0.3:
        return "STRONG BUY", f"Strong upward price momentum (+{price_change_percent:.1f}%) with bullish sentiment"
    
    # Buy conditions
    if price_change_percent > 1 and sentiment_score > 0:
        return "BUY", f"Positive price movement (+{price_change_percent:.1f}%) with neutral/bullish sentiment"
    
    # Strong Sell conditions
    if price_change_percent < -2 and sentiment_score < -0.3:
        return "STRONG SELL", f"Strong downward price momentum ({price_change_percent:.1f}%) with bearish sentiment"
    
    # Sell conditions
    if price_change_percent < -1 and sentiment_score < 0:
        return "SELL", f"Negative price movement ({price_change_percent:.1f}%) with neutral/bearish sentiment"
    
    # Hold conditions
    if abs(price_change_percent) <= 1:
        return "HOLD", f"Minimal price movement expected ({price_change_percent:.1f}%)"
    
    # Weak signals
    if price_change_percent > 0 and sentiment_score < -0.2:
        return "WEAK BUY", f"Price rising but negative sentiment suggests caution"
    
    if price_change_percent < 0 and sentiment_score > 0.2:
        return "WEAK SELL", f"Price falling but positive sentiment suggests recovery possible"
    
    return "NEUTRAL", "Mixed signals, wait for clearer trend"


# =====================================================
# ESTIMATE TRADING VOLUME
# =====================================================

def estimate_trading_volume(symbol):
    """
    Estimate trading volume for prediction
    
    Args:
        symbol: Stock symbol
    
    Returns:
        Dictionary with volume estimates
    """
    try:
        import yfinance as yf
        
        df = yf.download(symbol, period="1mo", progress=False)
        
        if df.empty:
            return {
                "avg_volume": 0,
                "estimated_buy": 0,
                "estimated_sell": 0,
                "unit": "shares"
            }
        
        avg_volume = int(df["Volume"].mean())
        
        # Estimate buy/sell split (simplified)
        estimated_buy = int(avg_volume * 0.55)  # 55% buy
        estimated_sell = int(avg_volume * 0.45)  # 45% sell
        
        return {
            "avg_volume": avg_volume,
            "estimated_buy": estimated_buy,
            "estimated_sell": estimated_sell,
            "unit": "shares",
            "formatted": format_volume(avg_volume)
        }
    
    except Exception as e:
        print(f"Volume estimation error: {e}")
        return {
            "avg_volume": 0,
            "estimated_buy": 0,
            "estimated_sell": 0,
            "unit": "shares"
        }


def format_volume(volume):
    """Format volume for display"""
    if volume >= 10000000:
        return f"{volume/10000000:.2f}Cr"
    elif volume >= 100000:
        return f"{volume/100000:.2f}L"
    elif volume >= 1000:
        return f"{volume/1000:.2f}K"
    return str(volume)


# For testing
if __name__ == "__main__":
    print("=" * 50)
    print("Sentiment Service Test")
    print("=" * 50)
    
    # Test sentiment for a company
    test_symbol = "RELIANCE.NS"
    print(f"\n📊 Testing sentiment for {test_symbol}")
    
    result = combined_prediction(test_symbol, 1)
    
    if "error" not in result:
        print(f"\n✅ Prediction Result:")
        print(f"  Symbol: {result['symbol']}")
        print(f"  Date: {result['prediction_date']}")
        print(f"  Predicted Open: ₹{result['predicted_open']:.2f}")
        print(f"  Predicted Close: ₹{result['predicted_close']:.2f}")
        print(f"  Sentiment Score: {result['sentiment_score']}")
        print(f"  Sentiment: {result['sentiment_label']}")
        print(f"  Signal: {result['final_signal']}")
        print(f"  Reason: {result['signal_reason']}")
    else:
        print(f"❌ Error: {result['error']}")