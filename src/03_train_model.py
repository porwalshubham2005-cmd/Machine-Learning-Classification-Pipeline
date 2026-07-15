import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Project Path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load Processed Dataset
data_path = os.path.join(BASE_DIR, "data", "processed_data.csv")

df = pd.read_csv(data_path)

# Features & Target
X = df.drop("Survived", axis=1)
y = df["Survived"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Training Samples :", X_train.shape)
print("Testing Samples :", X_test.shape)

# Random Forest Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Save Model
model_path = os.path.join(BASE_DIR, "models", "trained_model.pkl")
joblib.dump(model, model_path)

print("\nModel Training Completed Successfully")
print("Model Saved :", model_path)