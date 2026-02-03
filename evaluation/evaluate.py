import pandas as pd
import subprocess
from pathlib import Path

from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ============================================================
# Paths
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "generation" / "outputs.csv"
OUT = ROOT / "evaluation" / "scores_combined.csv"

ONET_PATH = ROOT / "data" / "onet" / "onet_occupation_skills.csv"
ESCO_PATH = ROOT / "data" / "esco" / "esco_occupation_skills.csv"

# ============================================================
# Load Data
# ============================================================

df = pd.read_csv(INPUT)

onet = pd.read_csv(ONET_PATH)
esco = pd.read_csv(ESCO_PATH)

# ============================================================
# Load SBERT model ONCE (important for speed & consistency)
# ============================================================

# NOTE:
# Minor "UNEXPECTED key" warnings during loading are expected
# when reusing checkpoints across tasks and do not affect results.
sbert_model = SentenceTransformer("all-MiniLM-L6-v2")

# ============================================================
# Multi-LLM Judges (LLM-as-a-Judge)
# ============================================================

JUDGE_MODELS = {
    "llama": "llama3.2:3b",
    "mistral": "mistral:7b",
}

def judge_llm(answer: str, model_name: str) -> str:
    """
    Uses an external LLM to evaluate the generated answer.
    Returns a structured textual score.
    """
    prompt = f"""
You are an evaluator of career guidance answers.

Score the answer from 1 (poor) to 5 (excellent) for:
- relevance
- completeness
- reasoning quality
- dataset alignment

Return ONLY in this format:
relevance=X, completeness=X, reasoning=X, alignment=X

Answer:
{answer}
"""

    result = subprocess.run(
        ["ollama", "run", model_name],
        input=prompt,
        text=True,
        capture_output=True
    )

    return result.stdout.strip()

# ============================================================
# Skill Coverage (Rule-Based Grounding Metric)
# ============================================================

def skill_coverage(answer: str, grounding: str) -> float:
    """
    Measures proportion of dataset skills explicitly mentioned
    in the generated answer.
    """
    answer = answer.lower()

    if grounding == "ONET":
        skills = onet["skill"].dropna().unique()
    elif grounding == "ESCO":
        skills = esco["skill"].dropna().unique()
    else:
        return 0.0

    hits = sum(1 for s in skills if s.lower() in answer)
    return hits / max(len(skills), 1)

# ============================================================
# TF-IDF Similarity (Lexical Grounding Metric)
# ============================================================

def tfidf_similarity(answer: str, grounding: str) -> float:
    """
    Computes lexical similarity between answer and
    dataset-derived reference text using TF-IDF.
    """
    if grounding == "ONET":
        ref = " ".join(onet["skill"].dropna().unique()[:50])
    elif grounding == "ESCO":
        ref = " ".join(esco["skill"].dropna().unique()[:50])
    else:
        return 0.0

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf = vectorizer.fit_transform([answer, ref])

    return cosine_similarity(tfidf[0], tfidf[1])[0][0]

# ============================================================
# SBERT Semantic Similarity (Deep Grounding Metric)
# ============================================================

def semantic_similarity(answer: str, grounding: str) -> float:
    """
    Computes semantic similarity between generated answer
    and dataset-derived reference text using SBERT embeddings.
    """
    if grounding == "ONET":
        skills = onet["skill"].dropna().unique()
    elif grounding == "ESCO":
        skills = esco["skill"].dropna().unique()
    else:
        return 0.0

    ref_text = " ".join(skills[:200])

    answer_vec = sbert_model.encode(answer, convert_to_numpy=True)
    ref_vec = sbert_model.encode(ref_text, convert_to_numpy=True)

    return cosine_similarity(
        answer_vec.reshape(1, -1),
        ref_vec.reshape(1, -1)
    )[0][0]

# ============================================================
# Run Evaluation
# ============================================================

rows = []

for _, row in df.iterrows():
    answer = row["response"]
    grounding = row["grounding"]

    # ----------------------------
    # LLM-as-a-Judge (Multi-Model)
    # ----------------------------
    judge_outputs = {}
    for judge_name, model in JUDGE_MODELS.items():
        judge_outputs[f"judge_raw_{judge_name}"] = judge_llm(answer, model)

    # ----------------------------
    # Automatic Metrics
    # ----------------------------
    length = len(answer.split())
    coverage = skill_coverage(answer, grounding)
    tfidf_sim = tfidf_similarity(answer, grounding)
    semantic_sim = semantic_similarity(answer, grounding)

    rows.append({
        **row.to_dict(),
        **judge_outputs,
        "length": length,
        "skill_coverage": coverage,
        "tfidf_similarity": tfidf_sim,
        "semantic_similarity": semantic_sim,
    })

# ============================================================
# Save Results
# ============================================================

out_df = pd.DataFrame(rows)
out_df.to_csv(OUT, index=False)

print("DONE ✔ Combined evaluation (Multi-LLM + Coverage + TF-IDF + SBERT)")
