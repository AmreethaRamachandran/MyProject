import pandas as pd
import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import pickle

# Sample crops
crops = ['rice', 'maize', 'chickpea', 'kidneybeans', 'pigeonpeas', 'mothbeans', 'mungbean', 'blackgram']

# Generate synthetic data
np.random.seed(42)
num_samples = 100

data = {
    'N': np.random.randint(0, 140, num_samples),
    'P': np.random.randint(5, 150, num_samples),
    'K': np.random.randint(5, 210, num_samples),
    'temperature': np.random.uniform(15, 40, num_samples),
    'humidity': np.random.uniform(10, 90, num_samples),
    'ph': np.random.uniform(4, 9, num_samples),
    'rainfall': np.random.uniform(20, 300, num_samples),
    'label': np.random.choice(crops, num_samples)
}

df = pd.DataFrame(data)

# Create directories if they don't exist
os.makedirs('Data', exist_ok=True)
os.makedirs('models', exist_ok=True)

# Save CSV
csv_path = 'Data/crop_recommendation.csv'
df.to_csv(csv_path, index=False)
print(f"✅ Synthetic dataset saved to {csv_path}")

# Train model
X = df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier()
model.fit(X_train, y_train)

# Save model
model_path = 'models/RandomForest.pkl'
with open(model_path, 'wb') as f:
    pickle.dump(model, f)

print(f"✅ Model trained and saved to {model_path}")
