import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os

# Load data
data = pd.read_csv('../data/cleaned_data.csv')

# Features for regression: Continent_encoded, AttractionType_encoded, VisitMode_encoded, VisitYear, VisitMonth, UserAvgRating
features = ['Continent_encoded', 'AttractionType_encoded', 'VisitMode_encoded', 'VisitYear', 'VisitMonth', 'UserAvgRating']
X = data[features]
y = data['Rating']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Regression Model - MSE: {mse:.4f}, R2: {r2:.4f}")

# Save model
joblib.dump(model, '../app/regression_model.pkl')

print("Regression model saved.")