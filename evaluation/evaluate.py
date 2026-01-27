import pandas as pd
import subprocess
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------------------------------
# Paths
# -------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "generation" / "outputs.csv"
OUT = ROOT / "evaluation" / "scoresNewMultiLLM.csv"

# -------------------------------------------------
# Load datasets
# -------------------------------------------------
onet = pd.read_csv(ROOT / "data" / "onet" / "onet_occupation_skills.csv")
esco = pd.read_csv(ROOT / "data" / "esco" / "esco_occupation_skills.csv")

df = pd.read_csv(INPUT)

# -------------------------------------------------
# Judge models (MULTI-LLM)
# -------------------------------------------------
JUDGE_MODELS = {
    "llama": "llama3.2:3b",
    "mistral": "mistral:7b"
}

# -------------------------------------------------
# LLM-as-a-Judge
# -------------------------------------------------
def judge_llm(answer, model_name):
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

# -------------------------------------------------
# Skill coverage (rule-based)
# -------------------------------------------------
def skill_coverage(answer, grounding):
    answer = answer.lower()

    if grounding == "ONET":
        skills = onet["skill"].dropna().unique()
    elif grounding == "ESCO":
        skills = esco["skill"].dropna().unique()
    else:
        return 0.0

    hits = sum(1 for s in skills if s.lower() in answer)
    return hits / max(len(skills), 1)

# -------------------------------------------------
# TF-IDF similarity (light semantic)
# -------------------------------------------------
def tfidf_similarity(answer, grounding):
    if grounding == "ONET":
        ref = " ".join(onet["skill"].dropna().unique()[:50])
    elif grounding == "ESCO":
        ref = " ".join(esco["skill"].dropna().unique()[:50])
    else:
        return 0.0

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf = vectorizer.fit_transform([answer, ref])
    return cosine_similarity(tfidf[0], tfidf[1])[0][0]

# -------------------------------------------------
# Run evaluation (MULTI-JUDGE)
# -------------------------------------------------
rows = []

for _, row in df.iterrows():
    judge_outputs = {}

    for judge_name, model in JUDGE_MODELS.items():
        judge_outputs[f"judge_raw_{judge_name}"] = judge_llm(
            row.response, model
        )

    length = len(row.response.split())
    coverage = skill_coverage(row.response, row.grounding)
    tfidf_sim = tfidf_similarity(row.response, row.grounding)

    rows.append({
        **row.to_dict(),
        **judge_outputs,
        "length": length,
        "skill_coverage": coverage,
        "tfidf_similarity": tfidf_sim
    })

# -------------------------------------------------
# Save results
# -------------------------------------------------
pd.DataFrame(rows).to_csv(OUT, index=False)
print("DONE ✔ Multi-LLM evaluation (LLaMA + Mistral) complete")
