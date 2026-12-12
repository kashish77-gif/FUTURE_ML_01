
import pandas as pd
import re
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "data" / "data" / "processed_resumes.csv"
OUTPUT_PATH = BASE_DIR / "data" / "data" / "extracted_skills.csv"


# Skill dictionary
SKILLS = [
    "python", "java", "c++", "c#", ".net", "javascript",
    "typescript", "sql", "mysql", "mongodb", "postgresql",
    "html", "css", "react", "angular", "node.js",
    "machine learning", "deep learning", "artificial intelligence",
    "natural language processing", "data science",
    "data analysis", "data visualization",
    "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch",
    "power bi", "tableau", "excel",
    "aws", "azure", "google cloud",
    "docker", "kubernetes", "git", "github",
    "flask", "django", "fastapi",
    "communication", "leadership", "teamwork",
    "project management", "problem solving",
    "time management", "marketing", "sales",
    "customer service", "management"
]


# Skill extraction function
def extract_skills(text):

    text = str(text).lower()
    found_skills = []

    for skill in SKILLS:
        pattern = r"(?<!\w)" + re.escape(skill) + r"(?!\w)"

        if re.search(pattern, text):
            found_skills.append(skill)

    return found_skills


# Load processed dataset
df = pd.read_csv(INPUT_PATH)

# Extract skills
df["Extracted_Skills"] = df["Cleaned_Resume"].apply(extract_skills)

# Count extracted skills
df["Skill_Count"] = df["Extracted_Skills"].apply(len)

# Save results
df.to_csv(OUTPUT_PATH, index=False)

# Display results
print("SKILL EXTRACTION COMPLETED")
print("-" * 40)

print("Total Resumes:", len(df))
print("Total Skills in Dictionary:", len(SKILLS))
print("Total Extracted Skill Mentions:",
      df["Skill_Count"].sum())

print("\nSample Extracted Skills:")

for i in range(5):
    print("\nResume:", i + 1)
    print("Category:", df.iloc[i]["Category"])
    print("Skills:", df.iloc[i]["Extracted_Skills"])

print("\nSaved successfully:", OUTPUT_PATH)
