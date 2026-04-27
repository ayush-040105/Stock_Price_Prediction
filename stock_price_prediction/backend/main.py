from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import os
from dotenv import load_dotenv

# Load environment variables from a .env file locally
load_dotenv()

# Import your routers
from backend.routes import prediction_routes, stock_routes, sentiment_routes, hourly_routes

app = FastAPI(title="Stock Prediction API")

# --- IMPORTANT: Configure CORS for your Vercel Frontend ---
# Get the URL of your frontend after you deploy it to Vercel.
# For now, we can allow all origins for testing, but you should restrict this later.
allowed_origins = [
    "http://localhost:3000", # For local React development
    "http://localhost:5500", # For local HTML file testing
    "https://your-vercel-frontend-url.vercel.app", // <-- REPLACE THIS WITH YOUR ACTUAL VERCEL URL
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Change "*" to allowed_origins list for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# --------------------------------------------------------

# Include your routers (Make sure these paths are correct)
app.include_router(prediction_routes.router, prefix="/api/predict")
app.include_router(stock_routes.router, prefix="/api/stocks")
app.include_router(sentiment_routes.router, prefix="/api/sentiment")
app.include_router(hourly_routes.router, prefix="/api/hourly")


@app.get("/")
def home():
    return {"message": "Stock Prediction API is running!"}

@app.get("/health")
def health_check():
    return {"status": "ok"}