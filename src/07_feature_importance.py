import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

data_path = os.path.join(BASE_DIR, "data", "processed_data.csv")

df = pd.read_csv(data_path)

X = df.drop("Survived", axis=1)

model_path = os.path.join(BASE_DIR, "models", "trained_model.pkl")

model = joblib.load(model_path)

importance = model.feature_importances_

feature_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

feature_df = feature_df.sort_values(
    by="Importance",
    ascending=False
)

print(feature_df)

plt.figure(figsize=(9,5))
plt.bar(feature_df["Feature"], feature_df["Importance"])
plt.xticks(rotation=45)
plt.xlabel("Features")
plt.ylabel("Importance")
plt.title("Random Forest Feature Importance")
plt.tight_layout()
plt.show()