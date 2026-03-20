import pandas as pd
import pandas_ta as ta
import kagglehub
import os
import seaborn as sns
import matplotlib.pyplot as plt

# --- STEP 1: Feature Engineering Function ---
def prepare_for_training(df):
    # Technical Indicators: Moving from raw price to 'relative' patterns
    df['RSI'] = ta.rsi(df['Close'], length=14)
    df['EMA_50'] = ta.ema(df['Close'], length=50)
    
    # Feature 1: Distance from the 50-day trend (Normalized)
    df['Dist_EMA'] = (df['Close'] - df['EMA_50']) / df['EMA_50']
    
    # Feature 2: Daily Volatility (Standard Deviation of returns)
    df['Volatility'] = df['Close'].pct_change().rolling(window=10).std()
    
    # The Target: 1 if tomorrow's price is higher than today's
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    
    # Keep only the engineered features for the friends to use
    cols_to_keep = ['RSI', 'Dist_EMA', 'Volatility', 'Target']
    return df[cols_to_keep].dropna()

# --- STEP 2: Execution & Automation ---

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
print("\n✅ Success! File saved at: 'data/siri_training_ready.csv'")

# --- STEP 3: Visual Validation (The Lead's Check) ---
print("Generating Correlation Heatmap...")
plt.figure(figsize=(8, 6))
sns.heatmap(df_train.corr(), annot=True, cmap='RdYlGn', center=0)
plt.title("Feature Correlation with Target")
plt.show()