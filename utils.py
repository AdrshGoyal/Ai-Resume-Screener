"""
utils.py — Resume Screener helper functions
NLP preprocessing, PDF extraction, embedding, ranking, skill extraction
"""

import re
import string
import pdfplumber
import PyPDF2
import numpy as np
import pandas as pd

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# One-time NLTK downloads (silently skipped if already present)
# ---------------------------------------------------------------------------
for pkg in ("punkt", "stopwords", "wordnet", "omw-1.4", "punkt_tab"):
    try:
        nltk.data.find(f"tokenizers/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

# ---------------------------------------------------------------------------
# Model (lazy-loaded once)
# ---------------------------------------------------------------------------
_model: SentenceTransformer | None = None

def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


# ---------------------------------------------------------------------------
# PDF text extraction
# ---------------------------------------------------------------------------
def extract_text_pdfplumber(path: str) -> str:
    """Primary extractor: pdfplumber (better for formatted PDFs)."""
    text = ""
    try:
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception:
        pass
    return text.strip()


def extract_text_pypdf2(path: str) -> str:
    """Fallback extractor: PyPDF2."""
    text = ""
    try:
        with open(path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                text += (page.extract_text() or "") + "\n"
    except Exception:
        pass
    return text.strip()


def extract_text(path: str) -> str:
    """Try pdfplumber first; fall back to PyPDF2."""
    text = extract_text_pdfplumber(path)
    if len(text) < 50:
        text = extract_text_pypdf2(path)
    return text


# ---------------------------------------------------------------------------
# NLP preprocessing
# ---------------------------------------------------------------------------
_lemmatizer = WordNetLemmatizer()
_stop_words = set(stopwords.words("english"))


def preprocess(text: str) -> str:
    """Lowercase → remove noise → tokenize → stopword removal → lemmatize."""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)           # URLs
    text = re.sub(r"\S+@\S+", " ", text)                   # emails
    text = re.sub(r"\d+", " ", text)                        # digits
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = word_tokenize(text)
    tokens = [_lemmatizer.lemmatize(t) for t in tokens if t not in _stop_words and len(t) > 2]
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# Skill extraction
# ---------------------------------------------------------------------------
SKILL_KEYWORDS = [
    # Programming languages
    "python", "java", "javascript", "typescript", "c++", "c#", "r", "scala", "go", "rust",
    # ML / DL
    "machine learning", "deep learning", "nlp", "natural language processing",
    "tensorflow", "pytorch", "keras", "scikit-learn", "xgboost", "lightgbm",
    "computer vision", "reinforcement learning", "generative ai", "llm",
    # Data
    "sql", "nosql", "mongodb", "postgresql", "mysql", "spark", "hadoop", "airflow",
    "pandas", "numpy", "matplotlib", "seaborn", "plotly",
    # Cloud / DevOps
    "aws", "gcp", "azure", "docker", "kubernetes", "terraform", "ci/cd", "git",
    # BI / Viz
    "power bi", "tableau", "looker", "excel",
    # APIs / Web
    "fastapi", "flask", "django", "restful", "graphql",
    # Other
    "mlops", "feature engineering", "data wrangling", "etl", "statistics",
    "a/b testing", "hypothesis testing", "regression", "classification", "clustering",
]


def extract_skills(text: str) -> list[str]:
    """Return skills found in text (case-insensitive)."""
    text_lower = text.lower()
    found = []
    for skill in SKILL_KEYWORDS:
        pattern = r"\b" + re.escape(skill) + r"\b"
        if re.search(pattern, text_lower):
            found.append(skill.title())
    return found


# ---------------------------------------------------------------------------
# Embedding & similarity
# ---------------------------------------------------------------------------
def get_embedding(text: str) -> np.ndarray:
    model = get_model()
    return model.encode([text])[0]


def cosine_sim(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    return float(cosine_similarity([vec_a], [vec_b])[0][0])


# ---------------------------------------------------------------------------
# Candidate name extraction (heuristic)
# ---------------------------------------------------------------------------
def extract_candidate_name(text: str) -> str:
    """Try to pull the candidate's name from the first few lines."""
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    for line in lines[:8]:
        # Skip lines that look like headings or contain common resume section words
        skip_words = {"resume", "curriculum", "vitae", "cv", "profile", "summary",
                      "objective", "contact", "email", "phone", "address", "linkedin"}
        if any(w in line.lower() for w in skip_words):
            continue
        # A name is typically 2-4 words, each capitalised, no digits
        words = line.split()
        if 2 <= len(words) <= 4 and all(w[0].isupper() for w in words if w) and not any(c.isdigit() for c in line):
            return line
    return "Unknown Candidate"


# ---------------------------------------------------------------------------
# TF-IDF baseline similarity (optional)
# ---------------------------------------------------------------------------
def tfidf_similarity(jd_text: str, resume_texts: list[str]) -> list[float]:
    corpus = [jd_text] + resume_texts
    vec = TfidfVectorizer()
    matrix = vec.fit_transform(corpus)
    scores = cosine_similarity(matrix[0:1], matrix[1:])[0]
    return scores.tolist()


# ---------------------------------------------------------------------------
# Core ranking pipeline
# ---------------------------------------------------------------------------
def rank_candidates(jd_text: str, resumes: list[dict]) -> pd.DataFrame:
    """
    resumes: list of {"name": str, "raw_text": str}
    Returns a DataFrame sorted by match score descending.
    """
    jd_clean = preprocess(jd_text)
    jd_emb = get_embedding(jd_clean)
    jd_skills = extract_skills(jd_text)

    rows = []
    for r in resumes:
        raw = r["raw_text"]
        clean = preprocess(raw)
        emb = get_embedding(clean)
        score = round(cosine_sim(jd_emb, emb) * 100, 2)

        candidate_skills = extract_skills(raw)
        matched = [s for s in candidate_skills if s in jd_skills]
        missing = [s for s in jd_skills if s not in candidate_skills]

        rows.append({
            "Candidate": r["name"],
            "Match Score (%)": score,
            "Matched Skills": matched,
            "Missing Skills": missing,
            "All Skills": candidate_skills,
            "Raw Text": raw,
        })

    df = pd.DataFrame(rows).sort_values("Match Score (%)", ascending=False).reset_index(drop=True)
    df.index += 1  # rank starts at 1
    return df, jd_skills


# ---------------------------------------------------------------------------
# AI candidate summary (rule-based, no external API needed)
# ---------------------------------------------------------------------------
def generate_summary(row: pd.Series, jd_skills: list[str]) -> dict:
    score = row["Match Score (%)"]
    matched = row["Matched Skills"]
    missing = row["Missing Skills"]
    all_skills = row["All Skills"]

    if score >= 50:
        verdict = "✅ Strong candidate — recommend for technical interview."
        color = "green"
    elif score >= 30:
        verdict = "🟡 Moderate fit — consider for initial screening."
        color = "orange"
    else:
        verdict = "🔴 Below threshold — skills gap is significant."
        color = "red"

    strengths = matched if matched else all_skills[:5]

    return {
        "verdict": verdict,
        "color": color,
        "strengths": strengths,
        "missing": missing,
        "extra_skills": [s for s in all_skills if s not in jd_skills],
    }
