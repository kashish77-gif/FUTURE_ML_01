# AI Resume Screening & Ranking System

An intelligent resume screening application that uses Natural Language Processing (NLP) and Machine Learning techniques to evaluate and rank candidates based on a given job description.

## 1. Project Overview

Recruiters often receive hundreds of resumes for a single job opening. Manually reviewing each resume is time-consuming and makes candidate comparison difficult.

To address this problem, I developed an AI Resume Screening & Ranking System that analyzes candidate profiles, extracts relevant skills, compares them with job requirements, and ranks candidates according to their suitability.

The application provides an interactive dashboard where users can enter a job description, analyze candidates, review matching scores, and download ranking reports.

## 2. Project Objectives

- Automate the initial resume screening process.
- Extract relevant skills from candidate profiles.
- Compare resumes against job descriptions.
- Calculate candidate matching scores.
- Identify matched and missing skills.
- Rank candidates based on their suitability.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data processing and manipulation |
| NLP | Resume text processing and skill extraction |
| Scikit-learn | TF-IDF vectorization and similarity calculation |
| Streamlit | Interactive web application |
| Git & GitHub | Version control and project hosting |

## 4. Project Workflow

1. **Data Loading:** Load and organize the resume dataset.
2. **Text Preprocessing:** Clean resume text and prepare it for analysis.
3. **Skill Extraction:** Identify relevant skills from candidate profiles.
4. **Job Description Processing:** Extract important skills from the job description.
5. **Text Similarity:** Apply TF-IDF vectorization and cosine similarity to compare candidate profiles with job requirements.
6. **Skill Matching:** Identify matching and missing skills.
7. **Candidate Ranking:** Calculate final scores and rank candidates.
8. **Result Visualization:** Display candidate rankings and analysis through Streamlit.

## 5. Candidate Scoring Method

The system calculates the final candidate score using two components:

- Skill Match Score: 60%
- Text Similarity Score: 40%

**Final Score Formula:**

`Final Score = (0.60 × Skill Score) + (0.40 × Similarity Score)`

Candidates are ranked in descending order based on their final scores.

## 6. Key Features

- Job description-based resume screening.
- Automatic skill matching.
- Candidate ranking and scoring.
- Matched and missing skill identification.
- Category-based candidate filtering.
- Interactive candidate analysis dashboard.
- Downloadable candidate ranking report in CSV format.

## 7. Project Structure

```text
Task-3_AI_Resume_Screening/
│
├── app.py
├── requirements.txt
├── README.md
├── job_description.txt
├── .gitignore
│
├── data/
│   └── data/
│       └── extracted_skills_public.csv
│
└── src/
    ├── data_loader.py
    ├── jd_processor.py
    ├── preprocessing.py
    ├── ranking.py
    └── skill_extractor.py
```

## 8. Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/kashish77-gif/FUTURE_ML_01.git
cd FUTURE_ML_01
```

### Step 2: Navigate to the Project

```bash
cd Task-3_AI_Resume_Screening
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 9. Dataset Information

The project uses a resume dataset for candidate analysis.

For the public GitHub version, a sanitized demonstration dataset is included. It contains generated candidate IDs and extracted skill information rather than original resume text or personal details.

The original resume files and private/raw datasets are excluded from the public repository.
