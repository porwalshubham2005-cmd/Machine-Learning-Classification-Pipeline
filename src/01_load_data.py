import pandas as pd

df = pd.read_csv("data/Titanic-Dataset.csv")

print("First 5 Rows")
print(df.head())

print("\nShape")
print(df.shape)

print("\nInformation")
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())