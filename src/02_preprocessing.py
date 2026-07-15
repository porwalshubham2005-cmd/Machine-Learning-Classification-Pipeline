import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
import os

# Project Root Path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Dataset Path
data_path = os.path.join(BASE_DIR, "data", "Titanic-Dataset.csv")

# Load Dataset
df = pd.read_csv(data_path)

print("Original Shape :", df.shape)

# -----------------------------
# Missing Values
# -----------------------------

# Fill Age using Median
df["Age"] = df["Age"].fillna(df["Age"].median())

# Fill Embarked using Mode
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Drop Cabin
df.drop("Cabin", axis=1, inplace=True)

print("\nMissing Values After Cleaning")
print(df.isnull().sum())

# -----------------------------
# Encoding
# -----------------------------

encoder = LabelEncoder()

df["Sex"] = encoder.fit_transform(df["Sex"])

# One Hot Encoding
df = pd.get_dummies(df, columns=["Embarked"], drop_first=True)

# -----------------------------
# Drop Unnecessary Columns
# -----------------------------

df.drop(["PassengerId", "Name", "Ticket"], axis=1, inplace=True)

# -----------------------------
# Feature Scaling
# -----------------------------

scaler = StandardScaler()

df[["Age", "Fare"]] = scaler.fit_transform(df[["Age", "Fare"]])

print("\nProcessed Data")

print(df.head())

# Save Processed Dataset
processed_path = os.path.join(BASE_DIR, "data", "processed_data.csv")

df.to_csv(processed_path, index=False)

print("\nProcessed Dataset Saved Successfully")
print(processed_path)