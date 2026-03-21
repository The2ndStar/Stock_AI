import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI 

load_dotenv()

def generate_trading_report(signal, confidence, ticker="SIRI"):
    system_prompt = f"""
    You are an expert Wall Street Trading Assistant. 
    The AI Ensemble just analyzed {ticker}.
    Signal: {signal}
    Confidence: {confidence * 100}%
    
    Task: Explain this to the user in a professional yet witty tone. 
    Mention that the 'Brains' (SVM, RF, and XGBoost) have reached a consensus.
    """
    
    llm = ChatOpenAI(model="gpt-4o")
    response = llm.invoke(system_prompt)
    return response.content