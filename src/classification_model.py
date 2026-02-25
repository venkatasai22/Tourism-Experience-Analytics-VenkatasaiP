import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# Load data
data = pd.read_csv('../data/cleaned_data.csv')

# Features: Continent_encoded, AttractionType_encoded, VisitYear, VisitMonth, Rating, UserAvgRating
features = ['Continent_encoded', 'AttractionType_encoded', 'VisitYear', 'VisitMonth', 'Rating', 'UserAvgRating']
X = data[features]
y = data['VisitMode_encoded']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
acc = accuracy_score(y_test, y_pred)
print(f"Classification Model - Accuracy: {acc:.4f}")
print(classification_report(y_test, y_pred))

# Save model
joblib.dump(model, '../app/classification_model.pkl')

# Also save label encoder for VisitMode
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
le.fit(data['VisitMode'])
joblib.dump(le, '../app/visit_mode_le.pkl')

print("Classification model saved.")