import pandas as pd
import xgboost as xgb
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# 1. Load Data
df = pd.read_csv('data/siri_training_ready.csv', index_col=0)
X = df.drop(columns=['Target'])
y = df['Target']

# 2. Chronological Split
split = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

# 3. Initialize XGBoost
# scale_pos_weight helps if there are more 'Down' days than 'Up' days
model = xgb.XGBClassifier(
    n_estimators=1000,
    learning_rate=0.01,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric='logloss',
    early_stopping_rounds=50 # Stop if the model starts overfitting
)

# 4. Fit with Validation to watch for Overfitting
print("Training XGBoost with Early Stopping...")
model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=False
)

# 5. Evaluate
preds = model.predict(X_test)
print("\n--- XGBoost Results ---")
print(f"Test Accuracy: {accuracy_score(y_test, preds):.2%}")
print(classification_report(y_test, preds))

# 6. Save for the FastAPI Ensemble
if not os.path.exists('models'):
    os.makedirs('models')
joblib.dump(model, 'models/xgb_model.joblib')
print("XGBoost model saved to models/xgb_model.joblib")