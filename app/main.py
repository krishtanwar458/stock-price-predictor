from fastapi import FastAPI
from app.api.routes import router

app = FastAPI(
    title="Stock Price Predictor API",
    description="Backend for market data, indicators, forecasts, and AI explanations.",
    version="0.1.0",
)

app.include_router(router)

#http://127.0.0.1:8000/docs