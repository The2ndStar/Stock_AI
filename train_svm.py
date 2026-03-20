import pandas as pd
import joblib
import os
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, accuracy_score

# 1. Load the Data
df = pd.read_csv('data/siri_training_ready.csv', index_col=0)
X = df.drop(columns=['Target'])
y = df['Target']

# 2. Time-Series Split (80% Train, 20% Test)
split = int(len(df) * 0.8)
X_train_raw, X_test_raw = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

# 3. CRITICAL: Scaling (Mean=0, Variance=1)
# We fit the scaler ONLY on training data to avoid "looking into the future"
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test = scaler.transform(X_test_raw)

# 4. Define SVM Search Grid
# C: High C = try to classify everything correctly (overfit risk)
# Gamma: High gamma = very complex boundary (overfit risk)
param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': ['scale', 'auto', 0.01, 0.1, 1],
    'kernel': ['rbf'] # RBF is the industry standard for non-linear stocks
}

# 5. Start Tuning
print("Searching for the best SVM settings...")
# probability=True is required for your FastAPI "Confidence Score" later!
svm = SVC(probability=True, random_state=42)
grid_search = GridSearchCV(svm, param_grid, cv=3, n_jobs=-1, verbose=2)
grid_search.fit(X_train, y_train)

# 6. Evaluate
best_svm = grid_search.best_estimator_
predictions = best_svm.predict(X_test)

print("\n--- SVM Training Results ---")
print(f"Best Parameters: {grid_search.best_params_}")
print(f"Test Accuracy: {accuracy_score(y_test, predictions):.2%}")
print("\nClassification Report:")
print(classification_report(y_test, predictions))

# 7. Save BOTH the Model and the Scaler
if not os.path.exists('models'):
    os.makedirs('models')

joblib.dump(best_svm, 'models/svm_model.joblib')
joblib.dump(scaler, 'models/svm_scaler.joblib') # You need this for the Bot!
print("Success: Model and Scaler saved.")