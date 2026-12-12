import pandas as pd
from pathlib import Path

# Project dataset path
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "data" /  "Resume.csv"

# Load dataset
df = pd.read_csv(DATA_PATH)

# Basic dataset information
print("DATASET LOADED SUCCESSFULLY")
print("-" * 40)

print("Shape:", df.shape)
print("\nColumns:", df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nResume Categories:")
print(df["Category"].value_counts())

print("\nSample Resume:")
print(df["Resume_str"].iloc[0][:500])
