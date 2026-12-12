
import streamlit as st
import pandas as pd
import ast
import re

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="TalentIQ | Resume Screening",
    page_icon="T",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #f4f7fb;
}

[data-testid="stSidebar"] {
    background: #111c32;
}

[data-testid="stSidebar"] * {
    color: #e8eef9 !important;
}

.main .block-container {
    padding: 2rem 3rem;
    max-width: 1450px;
}

.hero {
    background: linear-gradient(120deg, #142746, #245b9c);
    padding: 30px;
    border-radius: 16px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 30px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #d5e5ff;
    font-size: 14px;
}

.section-title {
    color: #142746;
    font-size: 21px;
    font-weight: 700;
    margin-top: 20px;
}

.metric-card {
    background: white;
    border: 1px solid #e4eaf2;
    border-radius: 12px;
    padding: 18px;
    min-height: 105px;
}

.metric-label {
    color: #718096;
    font-size: 12px;
    font-weight: 600;
}

.metric-value {
    color: #142746;
    font-size: 27px;
    font-weight: 800;
    margin-top: 8px;
}

div.stButton > button {
    background: #2463a6;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 10px 22px;
    font-weight: 600;
}

div.stButton > button:hover {
    background: #174b85;
    color: white;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #e3e9f1;
    border-radius: 10px;
}

hr {
    border-color: #e4eaf2;
}
</style>
""", unsafe_allow_html=True)


# ---------------- PATHS ----------------

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR / "data" / "data" / "extracted_skills_public.csv"
)


# ---------------- SKILL DICTIONARY ----------------

SKILLS = [
    "python", "java", "c++", "c#", "sql", "mysql",
    "javascript", "html", "css", "react",
    "machine learning", "deep learning",
    "artificial intelligence", "data science",
    "data analysis", "data visualization",
    "pandas", "numpy", "scikit-learn",
    "tensorflow", "pytorch", "power bi",
    "tableau", "excel", "aws", "azure",
    "docker", "git", "github", "flask",
    "django", "communication", "leadership",
    "teamwork", "project management",
    "problem solving", "statistics",
    "marketing", "sales", "customer service"
]


# ---------------- HELPER FUNCTIONS ----------------

def extract_skills(text):
    found = []

    for skill in SKILLS:
        pattern = r"(?<!\w)" + re.escape(skill) + r"(?!\w)"

        if re.search(pattern, text.lower()):
            found.append(skill)

    return found


@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)

    data["Extracted_Skills"] = data["Extracted_Skills"].apply(
        lambda x: ast.literal_eval(x)
        if isinstance(x, str) else []
    )

    return data


def screen_candidates(data, job_description):

    job_skills = extract_skills(job_description)

    documents = (
        [job_description.lower()]
        + data["Cleaned_Resume"].fillna("").tolist()
    )

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=10000
    )

    matrix = vectorizer.fit_transform(documents)

    similarity = cosine_similarity(
        matrix[0:1],
        matrix[1:]
    ).flatten() * 100

    results = data.copy()

    results["Similarity_Score"] = similarity

    matched_list = []
    missing_list = []
    skill_scores = []

    for resume_skills in results["Extracted_Skills"]:

        matched = [
            skill for skill in job_skills
            if skill in resume_skills
        ]

        missing = [
            skill for skill in job_skills
            if skill not in resume_skills
        ]

        score = (
            len(matched) / len(job_skills) * 100
            if job_skills else 0
        )

        matched_list.append(matched)
        missing_list.append(missing)
        skill_scores.append(score)

    results["Matched_Skills"] = matched_list
    results["Missing_Skills"] = missing_list
    results["Skill_Score"] = skill_scores

    results["Final_Score"] = (
        0.60 * results["Skill_Score"]
        + 0.40 * results["Similarity_Score"]
    )

    results = results.sort_values(
        "Final_Score",
        ascending=False
    ).reset_index(drop=True)

    results["Rank"] = range(1, len(results) + 1)

    return results, job_skills


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("# TalentIQ")
    st.caption("INTELLIGENT RECRUITMENT PLATFORM")

    st.divider()

    st.markdown("### Dashboard")
    st.markdown("Resume Screening")
    st.markdown("Candidate Ranking")
    st.markdown("Skill Gap Analysis")

    st.divider()

    st.markdown("### Dataset Information")

    st.write("Dataset: Resume Dataset")
    st.write("Source: Kaggle")

    st.divider()

    st.caption("AI Resume Screening System")
    st.caption("Machine Learning Project | 2026")


# ---------------- LOAD DATA ----------------

try:
    df = load_data()
except Exception as error:
    st.error(f"Unable to load dataset: {error}")
    st.stop()


# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>AI Resume Screening</h1>
    <p>
        Intelligent candidate evaluation, resume matching
        and skill gap analysis.
    </p>
</div>
""", unsafe_allow_html=True)


# ---------------- JOB DESCRIPTION ----------------

st.markdown(
    '<div class="section-title">Job Requirements</div>',
    unsafe_allow_html=True
)

job_description = st.text_area(
    "Enter Job Description",
    height=160,
    placeholder="Paste the complete job description here..."
)

if st.button("Analyze & Rank Candidates", type="primary"):

    if not job_description.strip():
        st.warning("Please enter a job description.")

    else:
        with st.spinner("Analyzing candidate resumes..."):

            try:
                results, job_skills = screen_candidates(
                    df, job_description
                )

                st.session_state["results"] = results
                st.session_state["job_skills"] = job_skills

            except ValueError:
                st.error(
                    "Unable to process this job description. "
                    "Please enter more descriptive text."
                )


# ---------------- RESULTS DASHBOARD ----------------

if "results" in st.session_state:

    results = st.session_state["results"]
    job_skills = st.session_state["job_skills"]

    st.success("Candidate analysis completed successfully.")

    st.markdown(
        '<div class="section-title">Screening Overview</div>',
        unsafe_allow_html=True
    )

    # KPI cards

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        ("Total Candidates", f"{len(results):,}"),
        ("Required Skills", str(len(job_skills))),
        ("Average Match", f"{results['Final_Score'].mean():.1f}%"),
        ("Top Candidate", f"{results.iloc[0]['Final_Score']:.1f}%")
    ]

    for col, (label, value) in zip(
        [c1, c2, c3, c4], metrics
    ):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
            </div>
            """, unsafe_allow_html=True)

    # Ranking section

    st.markdown(
        '<div class="section-title">Candidate Leaderboard</div>',
        unsafe_allow_html=True
    )

    categories = ["All Categories"] + sorted(
        results["Category"].dropna().unique().tolist()
    )

    selected_category = st.selectbox(
        "Filter by Resume Category",
        categories
    )

    filtered = results.copy()

    if selected_category != "All Categories":
        filtered = filtered[
            filtered["Category"] == selected_category
        ]

    st.dataframe(
        filtered[
            [
                "Rank", "ID", "Category",
                "Final_Score", "Skill_Score",
                "Similarity_Score"
            ]
        ].rename(columns={
            "ID": "Candidate ID",
            "Category": "Job Category",
            "Final_Score": "Final Match %",
            "Skill_Score": "Skill Match %",
            "Similarity_Score": "Text Similarity %"
        }),
        use_container_width=True,
        hide_index=True,
        height=350
    )

    # Chart

    st.markdown(
        '<div class="section-title">Top 10 Candidates</div>',
        unsafe_allow_html=True
    )

    top10 = results.head(10).copy()

    top10["Candidate"] = top10["ID"].astype(str)

    chart_data = top10.set_index("Candidate")[
        ["Final_Score"]
    ]

    st.bar_chart(chart_data)

    # Candidate details

    st.markdown(
        '<div class="section-title">Candidate Analysis</div>',
        unsafe_allow_html=True
    )

    candidate_options = {
        f"Rank {row['Rank']} | ID {row['ID']}": row["Rank"]
        for _, row in results.iterrows()
    }

    selected = st.selectbox(
        "Choose a candidate",
        list(candidate_options.keys())
    )

    rank = candidate_options[selected]

    candidate = results[
        results["Rank"] == rank
    ].iloc[0]

    left, right = st.columns(2)

    with left:

        st.markdown("### Candidate Information")

        st.metric("Final Match Score", f"{candidate['Final_Score']:.2f}%")
        st.write("**Candidate ID:**", candidate["ID"])
        st.write("**Category:**", candidate["Category"])
        st.write("**Rank:**", candidate["Rank"])

    with right:

        st.markdown("### Matching Performance")

        st.metric("Skill Match", f"{candidate['Skill_Score']:.2f}%")
        st.metric("Text Similarity", f"{candidate['Similarity_Score']:.2f}%")

    st.divider()

    matched, missing = st.columns(2)

    with matched:
        st.markdown("### Matched Skills")

        for skill in candidate["Matched_Skills"]:
            st.markdown(f"- {skill}")

        if not candidate["Matched_Skills"]:
            st.write("No matching skills found.")

    with missing:
        st.markdown("### Missing Skills")

        for skill in candidate["Missing_Skills"]:
            st.markdown(f"- {skill}")

        if not candidate["Missing_Skills"]:
            st.write("No missing skills.")

    # Download report

    st.divider()

    csv = results.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Complete Screening Report",
        data=csv,
        file_name="TalentIQ_Candidate_Report.csv",
        mime="text/csv"
    )

st.caption(
    "TalentIQ | AI Resume Screening & Ranking System | "
    "Decision-support tool, not an automated hiring decision."
)

