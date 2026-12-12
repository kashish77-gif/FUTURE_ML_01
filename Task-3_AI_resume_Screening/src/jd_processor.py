
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

JD_PATH = BASE_DIR / "job_description.txt"


# Skill dictionary
SKILLS = [
    "python", "java", "c++", "c#", "sql", "mysql",
    "mongodb", "postgresql", "javascript", "html", "css",
    "react", "angular", "node.js",
    "machine learning", "deep learning",
    "artificial intelligence", "natural language processing",
    "data science", "data analysis", "data visualization",
    "pandas", "numpy", "scikit-learn",
    "tensorflow", "pytorch", "power bi", "tableau",
    "excel", "aws", "azure", "docker", "kubernetes",
    "git", "github", "flask", "django",
    "communication", "leadership", "teamwork",
    "project management", "problem solving",
    "time management", "statistics", "marketing",
    "sales", "customer service"
]


def extract_jd_skills(text):

    text = text.lower()
    found_skills = []

    for skill in SKILLS:
        pattern = r"(?<!\w)" + re.escape(skill) + r"(?!\w)"

        if re.search(pattern, text):
            found_skills.append(skill)

    return found_skills


# Read job description
with open(JD_PATH, "r", encoding="utf-8") as file:
    job_description = file.read()

# Extract skills
required_skills = extract_jd_skills(job_description)

# Display results
print("JOB DESCRIPTION PROCESSED")
print("-" * 40)

print("Job Title: Data Analyst")
print("Total Skills Found:", len(required_skills))

print("\nExtracted Job Skills:")

for skill in required_skills:
    print("-", skill)

print("\nJob Description Processing Completed!")
