import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

data_path = os.path.join(BASE_DIR,"data","processed_data.csv")

df = pd.read_csv(data_path)

X = df.drop("Survived",axis=1)

model = joblib.load(os.path.join(BASE_DIR,"models","trained_model.pkl"))

importance = model.feature_importances_

feature_importance = pd.DataFrame({

    "Feature":X.columns,

    "Importance":importance

})

feature_importance = feature_importance.sort_values(

    by="Importance",

    ascending=False

)

print(feature_importance)

plt.figure(figsize=(8,5))

plt.bar(feature_importance["Feature"],feature_importance["Importance"])

plt.xticks(rotation=45)

plt.title("Feature Importance")

plt.tight_layout()

plt.show()