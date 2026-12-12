
import pandas as pd
import ast
import re

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent.parent

RESUME_PATH = BASE_DIR / "data" / "data" / "extracted_skills.csv"
JD_PATH = BASE_DIR / "job_description.txt"
OUTPUT_PATH = BASE_DIR / "data" / "data" / "ranked_candidates.csv"


# Load resume dataset
df = pd.read_csv(RESUME_PATH)

# Load job description
with open(JD_PATH, "r", encoding="utf-8") as file:
    job_description = file.read().lower()


# Skill dictionary
SKILLS = [
    "python", "java", "c++", "c#", "sql", "mysql",
    "mongodb", "postgresql", "javascript", "html", "css",
    "react", "angular", "node.js", "machine learning",
    "deep learning", "artificial intelligence",
    "natural language processing", "data science",
    "data analysis", "data visualization", "pandas",
    "numpy", "scikit-learn", "tensorflow", "pytorch",
    "power bi", "tableau", "excel", "aws", "azure",
    "docker", "kubernetes", "git", "github", "flask",
    "django", "communication", "leadership", "teamwork",
    "project management", "problem solving", "statistics",
    "marketing", "sales", "customer service"
]


def extract_skills(text):
    found = []

    for skill in SKILLS:
        pattern = r"(?<!\w)" + re.escape(skill).replace(
            r"\ ", r"[\s-]+"
        ) + r"(?!\w)"

        if re.search(pattern, text):
            found.append(skill)

    return found


# Extract job skills
job_skills = extract_skills(job_description)

# Convert stored skill lists back into Python lists
df["Extracted_Skills"] = df["Extracted_Skills"].apply(
    lambda x: ast.literal_eval(x) if isinstance(x, str) else []
)


# TF-IDF Vectorization
documents = [job_description] + df["Cleaned_Resume"].fillna("").tolist()

vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
    max_features=10000
)

tfidf_matrix = vectorizer.fit_transform(documents)

# Calculate cosine similarity
similarity_scores = cosine_similarity(
    tfidf_matrix[0:1],
    tfidf_matrix[1:]
).flatten()

df["Similarity_Score"] = similarity_scores * 100


# Calculate skill matching
def calculate_skill_score(resume_skills):

    matched = [s for s in job_skills if s in resume_skills]
    missing = [s for s in job_skills if s not in resume_skills]

    if len(job_skills) == 0:
        score = 0
    else:
        score = (len(matched) / len(job_skills)) * 100

    return pd.Series([score, matched, missing])


df[["Skill_Score", "Matched_Skills", "Missing_Skills"]] = (
    df["Extracted_Skills"].apply(calculate_skill_score)
)


# Final weighted score
df["Final_Score"] = (
    0.60 * df["Skill_Score"] +
    0.40 * df["Similarity_Score"]
)

# Rank candidates
df = df.sort_values(
    by="Final_Score",
    ascending=False
).reset_index(drop=True)

df["Rank"] = range(1, len(df) + 1)

# Save ranked candidates
df.to_csv(OUTPUT_PATH, index=False)


# Display results
print("RESUME SCREENING COMPLETED")
print("-" * 45)

print("Total Candidates:", len(df))
print("Job Skills:", job_skills)

print("\nTOP 10 CANDIDATES")

for _, row in df.head(10).iterrows():

    print("\nRank:", row["Rank"])
    print("Category:", row["Category"])
    print("Final Score:", round(row["Final_Score"], 2), "%")
    print("Skill Score:", round(row["Skill_Score"], 2), "%")
    print("Similarity:", round(row["Similarity_Score"], 2), "%")
    print("Matched Skills:", row["Matched_Skills"])
    print("Missing Skills:", row["Missing_Skills"])

print("\nRanked candidates saved successfully!")
