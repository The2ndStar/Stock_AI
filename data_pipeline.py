import pandas as pd
import pandas_ta as ta
import kagglehub
import os
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# STEP 1: Feature Engineering Function 
def prepare_for_training(df):
    # 1. Momentum Indicators 
    df['RSI'] = ta.rsi(df['Close'], length=14)

    # MACD Logic
    macd = ta.macd(df['Close'])
    df['MACD'] = macd['MACD_12_26_9']
    df['MACD_Sig'] = macd['MACDs_12_26_9']
    
    # Trend Strength (ADX) 
    adx = ta.adx(df['High'], df['Low'], df['Close'])
    df['ADX'] = adx['ADX_14']
    
    # Price Action (Normalized)
    df['EMA_50'] = ta.ema(df['Close'], length=50)
    # Adding a small constant (1e-9) prevents division by zero
    df['Dist_EMA'] = (df['Close'] - df['EMA_50']) / (df['EMA_50'] + 1e-9)
    
    # 2. THE TARGET
    future_max = df['Close'].shift(-5).rolling(window=5).max()
    df['Target'] = (future_max > df['Close'] * 1.02).astype(int)

    
    # 3. THE DATA SANITIZER (The Fix) 
    # Replace infinity with NaN so dropna can catch them
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    
    # Only keep the features the AI actually needs
    features = ['RSI', 'MACD', 'MACD_Sig', 'ADX', 'Dist_EMA', 'Target']
    
    # Final drop to remove the "warm-up" rows and any infinity issues
    df_final = df[features].dropna().copy()
    
    return df.dropna()

# STEP 2: Execution & Automation

# 1. Secure the Dataset
path = kagglehub.dataset_download("jacksoncrow/stock-market-dataset")
ticker_file = os.path.join(path, "stocks", "SIRI.csv")

# 2. Load and Clean
print(f"Loading SIRI data from {path}...")
df_raw = pd.read_csv(ticker_file)
df_raw['Date'] = pd.to_datetime(df_raw['Date'])
df_raw.set_index('Date', inplace=True)
df_raw.sort_index(inplace=True)

# 3. Engineer Features
print("Transforming raw price into AI-ready features...")
df_train = prepare_for_training(df_raw)

# 4. Save and Organize
if not os.path.exists('data'):
    os.makedirs('data')

df_train.to_csv('data/siri_training_ready.csv')
print("\nSuccess! File saved at: 'data/siri_training_ready.csv'")

# STEP 3: Visual Validation
print("Generating Correlation Heatmap...")
plt.figure(figsize=(8, 6))
sns.heatmap(df_train.corr(), annot=True, cmap='RdYlGn', center=0)
plt.title("Feature Correlation with Target")
plt.show()