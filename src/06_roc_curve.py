import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, roc_auc_score

# Project Path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load Dataset
data_path = os.path.join(BASE_DIR, "data", "processed_data.csv")
df = pd.read_csv(data_path)

# Features & Target
X = df.drop("Survived", axis=1)
y = df["Survived"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Load Trained Model
model_path = os.path.join(BASE_DIR, "models", "trained_model.pkl")
model = joblib.load(model_path)

# Probability Prediction
y_prob = model.predict_proba(X_test)[:, 1]

# ROC Values
fpr, tpr, threshold = roc_curve(y_test, y_prob)

roc_score = roc_auc_score(y_test, y_prob)

print("ROC-AUC Score =", round(roc_score, 4))

# Plot
plt.figure(figsize=(8,6))
plt.plot(fpr, tpr, label=f"ROC Curve (AUC={roc_score:.3f})")
plt.plot([0,1],[0,1],'r--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid(True)
plt.show()