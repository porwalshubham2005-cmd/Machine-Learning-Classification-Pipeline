import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    RocCurveDisplay
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

data_path = os.path.join(BASE_DIR, "data", "processed_data.csv")

df = pd.read_csv(data_path)

X = df.drop("Survived", axis=1)
y = df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

model_path = os.path.join(BASE_DIR, "models", "trained_model.pkl")

model = joblib.load(model_path)

prediction = model.predict(X_test)

probability = model.predict_proba(X_test)[:,1]

print("Confusion Matrix\n")

print(confusion_matrix(y_test,prediction))

print("\nClassification Report\n")

print(classification_report(y_test,prediction))

roc = roc_auc_score(y_test, probability)

print("ROC-AUC Score :", roc)

RocCurveDisplay.from_estimator(model,X_test,y_test)

plt.title("ROC Curve")

plt.show()