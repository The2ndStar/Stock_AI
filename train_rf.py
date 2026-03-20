import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, accuracy_score

# 1. Load Data
df = pd.read_csv('data/siri_training_ready.csv', index_col=0)
X = df.drop(columns=['Target'])
y = df['Target']

# 2. Time-Series Split
split = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

# 3. Tuning with 'balanced' weights to fix the 0% Recall issue
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [5, 10, None],
    'min_samples_leaf': [2, 5]
}

print("Searching...")
# Added class_weight='balanced'
rf = RandomForestClassifier(random_state=42, class_weight='balanced')
grid_search = GridSearchCV(rf, param_grid, cv=3, verbose=1)
grid_search.fit(X_train, y_train)

# 4. Save
if not os.path.exists('models'):
    os.makedirs('models')

joblib.dump(grid_search.best_estimator_, 'models/rf_model.joblib')
print("Saved! Check the report below.")

# 5. Evaluate
preds = grid_search.best_estimator_.predict(X_test)
print(classification_report(y_test, preds))