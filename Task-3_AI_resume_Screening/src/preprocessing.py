
import pandas as pd
import re
import html
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "data" / "data" / "Resume.csv"
OUTPUT_PATH = BASE_DIR / "data" / "data" / "processed_resumes.csv"


# Text cleaning function
def clean_text(text):

    if pd.isna(text):
        return ""

    text = str(text)

    # Decode HTML entities
    text = html.unescape(text)

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Convert text to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Remove email addresses
    text = re.sub(r"\S+@\S+", " ", text)

    # Preserve technical characters such as +, # and .
    text = re.sub(r"[^a-zA-Z0-9+#.]"," ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# Load dataset
df = pd.read_csv(INPUT_PATH)

# Clean resume text
df["Cleaned_Resume"] = df["Resume_str"].apply(clean_text)

# Remove empty resumes
df = df[df["Cleaned_Resume"].str.strip() != ""]

# Save processed dataset
df.to_csv(OUTPUT_PATH, index=False)

# Results
print("TEXT PREPROCESSING COMPLETED")
print("-" * 40)

print("Dataset shape:", df.shape)
print("Empty resumes:", df["Cleaned_Resume"].eq("").sum())

print("\nOriginal Resume:")
print(df["Resume_str"].iloc[0][:300])

print("\nCleaned Resume:")
print(df["Cleaned_Resume"].iloc[0][:300])

print("\nProcessed dataset saved successfully!")
