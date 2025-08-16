# retrain_model.py

import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv('Data/crop_recommendation.csv')  # Adjust path if needed

# Features and Labels
X = df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
y = df['label']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model training
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Save model to file
with open('models/RandomForest.pkl', 'wb') as f:
    pickle.dump(model, f)

print("✅ Model retrained and saved successfully!")
