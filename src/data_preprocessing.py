
import pandas as pd
from scipy.io import arff
from pathlib import Path

# Dataset path
DATA_PATH = Path("dataset/Training Dataset.arff")

# Load ARFF dataset
data, metadata = arff.loadarff(DATA_PATH)

# Convert into DataFrame
df = pd.DataFrame(data)

# Decode byte values if present
for column in df.select_dtypes(include=["object"]).columns:
    df[column] = df[column].apply(
        lambda x: x.decode("utf-8") if isinstance(x, bytes) else x
    )

print("Dataset loaded successfully!")

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum().sum())

print("\nTarget distribution:")
print(df.iloc[:, -1].value_counts())
