🤖 Neural Net-Worth: AI-Powered Trading Assistant

📌 Project Overview
This project is an end-to-end Machine Learning pipeline designed to predict price movements for SIRI (Sansiri PLC). 
It combines traditional quantitative finance (Technical Indicators) with modern AI (Ensemble Learning and LLMs) 
to provide actionable trading insights through a web-based dashboard.

Key Features:
- The Three Friends (Ensemble): A voting system using Random Forest, XGBoost, and SVM
  to reduce "noise" and increase prediction stability.
- AI Analyst: Integrated Gemini 2.0 Flash via API to provide witty, human-readable
  market commentary based on model outputs.
- Live Dashboard: A real-time Streamlit interface to visualize model probabilities,
  technical indicators, and final trade signals.
- Robust Backend: A high-performance FastAPI engine that handles model inference and
  data sanitization.

🏗️ System Architecture
1. Data Layer: Downloads raw Kaggle data, engineers features (RSI, MACD, ADX),
  and sanitizes "Infinite/NaN" values.
2. Inference Layer (FastAPI): Loads .joblib models and calculates the weighted ensemble signal.
3. Presentation Layer (Streamlit): Displays the "Council of 3" votes and the Gemini AI report.

🛠️ Tech Stack
Language: Python 3.11+
ML Libraries: Scikit-Learn, XGBoost, Pandas, Pandas-TA
APIs: FastAPI, Google GenAI (Gemini)
Frontend: Streamlit, Plotly
Environment: Virtual Environment (venv) with .env secret management

🚀 Installation & Setup
1. Clone & Environment
  git clone <your-repo-link>
  cd Stock_AI
  python -m venv env
  .\env\Scripts\activate
  pip install -r requirements.txt

2. API Configuration
   Create a .env file in the root directory:
      GOOGLE_API_KEY=your_gemini_api_key_here

3. Run the System
  You need two terminals running simultaneously:
    - Terminal A (Backend): uvicorn main:app --reload
    - Terminal B (Frontend): streamlit run dashboard.py
  
⚠️ Disclaimer

This project is for educational purposes only as part of a Robotics and AI curriculum. 
Trading stocks involves significant risk. Never trade money you cannot afford to lose.
