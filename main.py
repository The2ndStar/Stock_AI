import os
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException
from google import genai
from dotenv import load_dotenv

# --- 1. THE BULLETPROOF LOAD ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
env_path = os.path.join(BASE_DIR, ".env")
load_dotenv(dotenv_path=env_path)

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    print(f"❌ ERROR: Could not find .env at: {env_path}")
    raise ValueError("GOOGLE_API_KEY is missing!")

# 2. Initialize the Client & App
client = genai.Client(api_key=api_key)
app = FastAPI(title="Neural Net-Worth: SIRI Trading Assistant API", version="1.0")

# --- 3. THE ROUTES (This is the missing part!) ---

@app.get("/")
def home():
    """Check if the server is alive."""
    return {"status": "Online", "message": "Lead Dev Hub is ready for SIRI analysis."}

@app.get("/predict/{ticker}")
def predict_stock(ticker: str):
    ticker = ticker.upper()
    data_path = os.path.join(BASE_DIR, "data", f"{ticker.lower()}_training_ready.csv")
    
    # 1. Check for Data
    if not os.path.exists(data_path):
        raise HTTPException(status_code=404, detail=f"Data for {ticker} not found. Run your pipeline!")

    # 2. Check for Models (The Brains)
    try:
        rf = joblib.load('models/rf_model.joblib')
        svm = joblib.load('models/svm_model.joblib')
        scaler = joblib.load('models/svm_scaler.joblib')
        xgb = joblib.load('models/xgb_model.joblib')
    except FileNotFoundError:
        return {"error": "Missing Brains!", "fix": "Collect .joblib files from friends and put them in /models"}

    # 3. Load Latest Data Row
    df = pd.read_csv(data_path, index_col=0)
    latest_row = df.drop(columns=['Target']).tail(1)

    # 4. Generate Ensemble Votes
    p_rf = rf.predict_proba(latest_row)[0][1]
    p_xgb = xgb.predict_proba(latest_row)[0][1]
    p_svm = svm.predict_proba(scaler.transform(latest_row))[0][1]
    
    avg_conf = (p_rf + p_xgb + p_svm) / 3
    signal = "BUY" if avg_conf > 0.55 else "SELL" if avg_conf < 0.45 else "HOLD"
    
    # 5. Ask Gemini to Explain (The Voice)
    prompt = f"Stock: {ticker}. Signal: {signal}. Confidence: {avg_conf:.1%}. Be a witty analyst."
    report = client.models.generate_content(model="gemini-2.0-flash", contents=prompt)

    return {
        "ticker": ticker,
        "signal": signal,
        "confidence": f"{avg_conf:.1%}",
        "gemini_report": report.text,
        "raw_probs": {"rf": p_rf, "svm": p_svm, "xgb": p_xgb}
    }