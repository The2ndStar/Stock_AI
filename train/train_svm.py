import os
import pandas as pd
import joblib
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, accuracy_score

# --- 1. DYNAMIC PATHING ---
# Finds C:\Desktop\Stock_AI\ even when running from the train/ folder
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'siri_training_ready.csv')
MODEL_DIR = os.path.join(BASE_DIR, 'models')

# --- 2. LOAD DATA ---
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"❌ Data not found at {DATA_PATH}!")

df = pd.read_csv(DATA_PATH, index_col=0)
X = df.drop(columns=['Target'])
y = df['Target']

# --- 3. TIME-SERIES SPLIT ---
split = int(len(df) * 0.8)
X_train_raw, X_test_raw = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

# --- 4. SCALING ---
# We fit the scaler ONLY on training data to avoid "Data Leakage"
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test = scaler.transform(X_test_raw)

# --- 5. SVM TUNING ---
print(f"Tuning SVM for {os.path.basename(DATA_PATH)}...")
param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': ['scale', 'auto', 0.1],
    'kernel': ['rbf']
}

# probability=True allows the FastAPI bot to show % Confidence!
# class_weight='balanced' helps with the SIRI imbalanced data
svm = SVC(probability=True, random_state=42, class_weight='balanced')
grid_search = GridSearchCV(svm, param_grid, cv=3, n_jobs=-1, verbose=1)
grid_search.fit(X_train, y_train)

# --- 6. EVALUATE ---
best_svm = grid_search.best_estimator_
preds = best_svm.predict(X_test)

print("\n--- SVM Results ---")
print(f"Best Params: {grid_search.best_params_}")
print(classification_report(y_test, preds))

# --- 7. SAVE BOTH (Crucial for the API) ---
os.makedirs(MODEL_DIR, exist_ok=True)
joblib.dump(best_svm, os.path.join(MODEL_DIR, 'svm_model.joblib'))
joblib.dump(scaler, os.path.join(MODEL_DIR, 'svm_scaler.joblib')) 

print(f"✅ Success: SVM Model and Scaler saved in {MODEL_DIR}")