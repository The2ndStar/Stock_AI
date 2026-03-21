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
    raise ValueError(f"❌ GOOGLE_API_KEY missing in {env_path}")

# 2. Initialize the Client & App
client = genai.Client(api_key=api_key)
app = FastAPI(title="Neural Net-Worth: SIRI Trading Assistant API", version="1.0")

@app.get("/")
def home():
    return {"status": "Online", "message": "Lead Dev Hub is ready for analysis."}

@app.get("/predict/{ticker}")
def predict_stock(ticker: str):
    ticker = ticker.upper()
    try:
        # 1. Load the "Brains"
        # We use os.path.join to ensure paths work on any machine
        rf = joblib.load(os.path.join(BASE_DIR, 'models', 'rf_model.joblib'))
        xgb = joblib.load(os.path.join(BASE_DIR, 'models', 'xgb_model.joblib'))
        svm = joblib.load(os.path.join(BASE_DIR, 'models', 'svm_model.joblib'))
        scaler = joblib.load(os.path.join(BASE_DIR, 'models', 'svm_scaler.joblib'))

        # 2. Load the latest Data row
        data_path = os.path.join(BASE_DIR, 'data', f'{ticker.lower()}_training_ready.csv')
        df = pd.read_csv(data_path, index_col=0)
        latest_data = df.drop(columns=['Target']).tail(1)

        # 3. Get the Votes (Probabilities)
        p_rf = rf.predict_proba(latest_data)[0][1]
        p_xgb = xgb.predict_proba(latest_data)[0][1]
        p_svm = svm.predict_proba(scaler.transform(latest_data))[0][1]

        # 4. Final Ensemble Logic
        avg_conf = (p_rf + p_xgb + p_svm) / 3
        signal = "BUY" if avg_conf > 0.55 else "SELL" if avg_conf < 0.45 else "HOLD"

        # 5. Get Gemini's Analysis (With Quota Protection)
        try:
            prompt = f"Stock: {ticker}. Signal: {signal}. Confidence: {avg_conf:.1%}. Be a witty analyst."
            report = client.models.generate_content(model="gemini-2.0-flash", contents=prompt)
            gemini_text = report.text
        except Exception as quota_err:
            print(f"Gemini Quota/API Error: {quota_err}")
            gemini_text = "Analysis complete. (AI Analyst is currently unavailable due to high demand—check back in 1 minute!)"

        # 6. Return the Package for the Dashboard
        return {
            "status": "Success",
            "ticker": ticker,
            "signal": signal,
            "confidence": f"{avg_conf:.1%}",
            "gemini_report": gemini_text,
            "raw_probs": {"RF": float(p_rf), "SVM": float(p_svm), "XGB": float(p_xgb)}
        }

    except Exception as e:
        # This will tell us if a file is missing or columns don't match
        raise HTTPException(status_code=500, detail=str(e))