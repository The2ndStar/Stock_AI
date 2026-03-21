import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

# 1. DYNAMIC PATHING 

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'siri_training_ready.csv')
MODEL_DIR = os.path.join(BASE_DIR, 'models')


# 2. LOAD DATA
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Cannot find data at {DATA_PATH}. Run your pipeline first!")

df = pd.read_csv(DATA_PATH, index_col=0)
X = df.drop(columns=['Target'])
y = df['Target']

# 3. TIME-SERIES SPLIT (Crucial for Stock Data)
split = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

# Now calculate the ratio
ratio = len(y_train[y_train==0]) / len(y_train[y_train==1])

# 4. TUNING 
param_grid = {
    'n_estimators': [100, 300, 500],
    'max_depth': [10, 20, None],
    'min_samples_leaf': [5, 10],
    'max_features': ['sqrt', 'log2'],     
    'class_weight': ['balanced', {0:1, 1:ratio*1.5}] 
}

print(f"Training Random Forest for {os.path.basename(DATA_PATH)}...")
rf = RandomForestClassifier(random_state=42)
grid_search = GridSearchCV(rf, param_grid, cv=3, verbose=1, n_jobs=-1)
grid_search.fit(X_train, y_train)

# 5. SAVE 
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)

save_path = os.path.join(MODEL_DIR, 'rf_model.joblib')
joblib.dump(grid_search.best_estimator_, save_path)
print(f"Model saved to: {save_path}")

# 6. EVALUATE
preds = grid_search.best_estimator_.predict(X_test)
print("\n--- Classification Report ---")
print(classification_report(y_test, preds))