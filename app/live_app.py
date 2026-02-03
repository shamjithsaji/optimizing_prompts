from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, Any, Tuple

import pandas as pd
import streamlit as st
import requests
import altair as alt

from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# Config / Paths
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PROMPT_COMPONENTS_DIR = ROOT / "prompts" / "components"
QUESTIONS_DEFAULT = ROOT / "data" / "questions" / "dev_questions.csv"

INTERACTIVE_OUT_DIR = ROOT / "data" / "interactive_outputs"
INTERACTIVE_OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_RESULTS = INTERACTIVE_OUT_DIR / "interactive_results.csv"
OUT_SCORES = INTERACTIVE_OUT_DIR / "interactive_scores.csv"

ONET_PATH = ROOT / "data" / "onet" / "onet_occupation_skills.csv"
ESCO_PATH = ROOT / "data" / "esco" / "esco_occupation_skills.csv"

# Fixed experimental configuration (locked for demo/reproducibility)
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
GEN_MODEL = os.environ.get("OLLAMA_MODEL", "llama3")
JUDGE_MODEL_A = os.environ.get("OLLAMA_JUDGE_MODEL", "llama3.2:3b")
JUDGE_MODEL_B = os.environ.get("OLLAMA_JUDGE_MODEL_2", "mistral:7b")

# ✅ Fixed temperature (do NOT expose as slider)
TEMP = float(os.environ.get("OLLAMA_TEMPERATURE", "0.2"))


# ============================================================
# Robust Ollama client (fixes /api/generate 404)
# ============================================================

def ollama_generate(
    base_url: str,
    model: str,
    prompt: str,
    temperature: float = 0.0,
    timeout: int = 300,
) -> str:
    """
    Robust Ollama client:
      1) Try /api/chat (recommended for chat models)
      2) Fallback to /api/generate
    """
    base_url = base_url.rstrip("/")

    # ---- Try /api/chat first ----
    chat_url = f"{base_url}/api/chat"
    try:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": temperature},
        }
        r = requests.post(chat_url, json=payload, timeout=timeout)
        if r.status_code == 200:
            data = r.json()
            msg = data.get("message", {})
            content = msg.get("content", "")
            if isinstance(content, str) and content.strip():
                return content.strip()
    except Exception:
        pass

    # ---- Fallback to /api/generate ----
    gen_url = f"{base_url}/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature},
    }
    r = requests.post(gen_url, json=payload, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    return str(data.get("response", "")).strip()


def check_ollama_health(base_url: str) -> Tuple[bool, str]:
    """Checks whether Ollama is reachable."""
    base_url = base_url.rstrip("/")
    try:
        r = requests.get(f"{base_url}/api/tags", timeout=10)
        if r.status_code == 200:
            return True, "OK (/api/tags reachable)"
        return False, f"Reached server but /api/tags returned {r.status_code}"
    except Exception as e:
        return False, f"Connection failed: {e}"


# ============================================================
# Judge parsing + quality
# ============================================================

def parse_judge_scores(text: str) -> Dict[str, int]:
    t = str(text).lower()
    pairs = re.findall(r"(relevance|completeness|reasoning|alignment)\s*[:=]\s*([0-9])", t)
    d = {k: int(v) for k, v in pairs}
    for k in ["relevance", "completeness", "reasoning", "alignment"]:
        d.setdefault(k, 0)
    return d


def quality_from_judge(raw_text: str) -> float:
    js = parse_judge_scores(raw_text)
    return (js["relevance"] + js["completeness"] + js["reasoning"] + js["alignment"]) / 4.0


def ensure_quality_columns(df: pd.DataFrame) -> pd.DataFrame:
    if "judge_raw_llama" in df.columns:
        df["quality_llama"] = df["judge_raw_llama"].apply(quality_from_judge)
    else:
        df["quality_llama"] = 0.0

    if "judge_raw_mistral" in df.columns:
        df["quality_mistral"] = df["judge_raw_mistral"].apply(quality_from_judge)
    else:
        df["quality_mistral"] = 0.0

    df["avg_quality"] = df[["quality_llama", "quality_mistral"]].mean(axis=1)
    return df


# ============================================================
# Metrics: coverage / tfidf / semantic
# ============================================================

@st.cache_resource
def load_sbert() -> SentenceTransformer:
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_data
def load_skills() -> Tuple[pd.DataFrame, pd.DataFrame]:
    onet = pd.read_csv(ONET_PATH) if ONET_PATH.exists() else pd.DataFrame(columns=["skill"])
    esco = pd.read_csv(ESCO_PATH) if ESCO_PATH.exists() else pd.DataFrame(columns=["skill"])
    return onet, esco


def skill_coverage(answer: str, grounding: str, onet: pd.DataFrame, esco: pd.DataFrame) -> float:
    answer_l = str(answer).lower()
    if grounding == "ONET" and "skill" in onet.columns:
        skills = onet["skill"].dropna().astype(str).unique()
    elif grounding == "ESCO" and "skill" in esco.columns:
        skills = esco["skill"].dropna().astype(str).unique()
    else:
        return 0.0
    hits = sum(1 for s in skills if s.lower() in answer_l)
    return hits / max(len(skills), 1)


def tfidf_similarity(answer: str, grounding: str, onet: pd.DataFrame, esco: pd.DataFrame) -> float:
    if grounding == "ONET" and "skill" in onet.columns:
        ref = " ".join(onet["skill"].dropna().astype(str).unique()[:50])
    elif grounding == "ESCO" and "skill" in esco.columns:
        ref = " ".join(esco["skill"].dropna().astype(str).unique()[:50])
    else:
        return 0.0

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf = vectorizer.fit_transform([str(answer), ref])
    return float(cosine_similarity(tfidf[0], tfidf[1])[0][0])


def semantic_similarity(
    answer: str,
    grounding: str,
    onet: pd.DataFrame,
    esco: pd.DataFrame,
    sbert: SentenceTransformer
) -> float:
    if grounding == "ONET" and "skill" in onet.columns:
        skills = onet["skill"].dropna().astype(str).unique()
    elif grounding == "ESCO" and "skill" in esco.columns:
        skills = esco["skill"].dropna().astype(str).unique()
    else:
        return 0.0

    ref_text = " ".join(skills[:200])
    a = sbert.encode(str(answer), convert_to_numpy=True).reshape(1, -1)
    r = sbert.encode(ref_text, convert_to_numpy=True).reshape(1, -1)
    return float(cosine_similarity(a, r)[0][0])


# ============================================================
# Prompt building
# ============================================================

def read_component(name: str) -> str:
    path = PROMPT_COMPONENTS_DIR / name
    return path.read_text() if path.exists() else ""


def build_prompt(grounding: str, reasoning: int, constraints: int, emotion: int, question: str) -> str:
    files = [
        "C1_role.txt",
        "C2_task.txt",
        "C3_grounding_on.txt" if grounding != "OFF" else "C3_grounding_off.txt",
        "C4_reasoning_on.txt" if reasoning else "C4_reasoning_off.txt",
        "C5_output.txt",
        "C6_constraints_on.txt" if constraints else "C6_constraints_off.txt",
        "C7_style.txt",
        "C8_emotion_on.txt" if emotion else "C8_emotion_off.txt",
    ]
    parts = []
    for f in files:
        txt = read_component(f)
        if txt.strip():
            parts.append(txt.strip())

    prompt = "\n\n".join(parts).strip()
    return f"{prompt}\n\nQUESTION:\n{question}".strip()


# ============================================================
# Main Streamlit app
# ============================================================

def run_live_app():
    st.set_page_config(layout="wide")
    st.title("Live Prompt Optimization (Interactive)")

    # Sidebar locked configuration (no user edits)
    st.sidebar.markdown("## Fixed Configuration")
    ok, msg = check_ollama_health(OLLAMA_BASE_URL)
    if ok:
        st.sidebar.success(msg)
    else:
        st.sidebar.error(msg)

    st.sidebar.write(f"**Ollama URL:** {OLLAMA_BASE_URL}")
    st.sidebar.write(f"**Generation Model:** {GEN_MODEL}")
    st.sidebar.write(f"**Judge A:** {JUDGE_MODEL_A}")
    st.sidebar.write(f"**Judge B:** {JUDGE_MODEL_B}")
    st.sidebar.write(f"**Temperature:** {TEMP}")
    st.sidebar.info("Configuration is locked to preserve reproducibility.")

    # Load questions
    st.subheader("Select a question")
    if QUESTIONS_DEFAULT.exists():
        questions_df = pd.read_csv(QUESTIONS_DEFAULT)
    else:
        questions_df = pd.DataFrame(
            [{"question_id": "DEV1", "question_text": "How can a QA engineer transition into DevOps?"}]
        )

    if "question_text" not in questions_df.columns:
        st.error("Questions CSV must have a 'question_text' column.")
        st.stop()
    if "question_id" not in questions_df.columns:
        questions_df["question_id"] = [f"Q{i+1}" for i in range(len(questions_df))]

    q_map = dict(zip(questions_df["question_id"], questions_df["question_text"]))
    qid = st.selectbox(
        "Question",
        questions_df["question_id"].tolist(),
        format_func=lambda x: f"{x}: {q_map.get(x, '')}",
    )
    question_text = q_map.get(qid, "")

    # Config selectors (prompt components only)
    st.markdown("### Prompt A")
    colA1, colA2, colA3, colA4 = st.columns(4)
    with colA1:
        gA = st.selectbox("Config A: Grounding", ["OFF", "ONET", "ESCO"], index=0, key="gA")
    with colA2:
        rA = st.selectbox("Config A: Reasoning", [0, 1], index=0, key="rA")
    with colA3:
        cA = st.selectbox("Config A: Constraints", [0, 1], index=0, key="cA")
    with colA4:
        eA = st.selectbox("Config A: Emotion", [0, 1], index=0, key="eA")

    st.markdown("### Prompt B")
    colB1, colB2, colB3, colB4 = st.columns(4)
    with colB1:
        gB = st.selectbox("Config B: Grounding", ["OFF", "ONET", "ESCO"], index=0, key="gB")
    with colB2:
        rB = st.selectbox("Config B: Reasoning", [0, 1], index=0, key="rB")
    with colB3:
        cB = st.selectbox("Config B: Constraints", [0, 1], index=0, key="cB")
    with colB4:
        eB = st.selectbox("Config B: Emotion", [0, 1], index=0, key="eB")

    # Build prompts
    promptA = build_prompt(gA, int(rA), int(cA), int(eA), question_text)
    promptB = build_prompt(gB, int(rB), int(cB), int(eB), question_text)

    st.markdown("## What Goes Into the LLM")
    colP1, colP2 = st.columns(2)
    with colP1:
        st.markdown("**Prompt A**")
        st.code(promptA)
    with colP2:
        st.markdown("**Prompt B**")
        st.code(promptB)

    st.markdown("## LLM Output")
    run = st.button("Run LLM (Compare A vs B)", type="primary")

    if run:
        with st.spinner("Generating response A..."):
            outA = ollama_generate(OLLAMA_BASE_URL, GEN_MODEL, promptA, temperature=TEMP)
        with st.spinner("Generating response B..."):
            outB = ollama_generate(OLLAMA_BASE_URL, GEN_MODEL, promptB, temperature=TEMP)

        colR1, colR2 = st.columns(2)
        with colR1:
            st.markdown("### Response A")
            st.markdown(outA)
        with colR2:
            st.markdown("### Response B")
            st.markdown(outB)

        # Save raw generations
        recs = [
            {
                "question_id": qid,
                "question_text": question_text,
                "variant": "A",
                "grounding": gA,
                "reasoning_flag": int(rA),
                "constraints_flag": int(cA),
                "emotion_flag": int(eA),
                "response": outA,
                "gen_model": GEN_MODEL,
            },
            {
                "question_id": qid,
                "question_text": question_text,
                "variant": "B",
                "grounding": gB,
                "reasoning_flag": int(rB),
                "constraints_flag": int(cB),
                "emotion_flag": int(eB),
                "response": outB,
                "gen_model": GEN_MODEL,
            },
        ]
        pd.DataFrame(recs).to_csv(OUT_RESULTS, mode="a", header=not OUT_RESULTS.exists(), index=False)

        # Evaluate
        st.markdown("## Automated Evaluation (Judge + Metrics)")

        onet, esco = load_skills()
        sbert = load_sbert()

        def judge_one(resp: str, jm: str) -> str:
            judge_prompt = f"""
You are an evaluator of career guidance answers.

Score the answer from 1 (poor) to 5 (excellent) for:
- relevance
- completeness
- reasoning
- dataset alignment

Return ONLY in this format:
relevance=X, completeness=X, reasoning=X, alignment=X

QUESTION:
{question_text}

ANSWER:
{resp}
"""
            return ollama_generate(OLLAMA_BASE_URL, jm, judge_prompt.strip(), temperature=0.0, timeout=300)

        try:
            with st.spinner(f"Judging A with {JUDGE_MODEL_A}..."):
                jA_1_raw = judge_one(outA, JUDGE_MODEL_A)
            with st.spinner(f"Judging A with {JUDGE_MODEL_B}..."):
                jA_2_raw = judge_one(outA, JUDGE_MODEL_B)
            with st.spinner(f"Judging B with {JUDGE_MODEL_A}..."):
                jB_1_raw = judge_one(outB, JUDGE_MODEL_A)
            with st.spinner(f"Judging B with {JUDGE_MODEL_B}..."):
                jB_2_raw = judge_one(outB, JUDGE_MODEL_B)
        except Exception as e:
            st.error(f"Judge call failed. Check Ollama URL/model. Error:\n\n{e}")
            st.stop()

        def metrics(resp: str, grounding: str) -> Dict[str, Any]:
            return {
                "length": len(str(resp).split()),
                "skill_coverage": skill_coverage(resp, grounding, onet, esco),
                "tfidf_similarity": tfidf_similarity(resp, grounding, onet, esco),
                "semantic_similarity": semantic_similarity(resp, grounding, onet, esco, sbert),
            }

        mA = metrics(outA, gA)
        mB = metrics(outB, gB)

        eval_rows = [
            {"Variant": "A", "Grounding": gA, "Reasoning": int(rA), "Constraints": int(cA), "Emotion": int(eA),
             "JudgeA_raw": jA_1_raw, "JudgeB_raw": jA_2_raw, **mA},
            {"Variant": "B", "Grounding": gB, "Reasoning": int(rB), "Constraints": int(cB), "Emotion": int(eB),
             "JudgeA_raw": jB_1_raw, "JudgeB_raw": jB_2_raw, **mB},
        ]
        st.dataframe(pd.DataFrame(eval_rows), use_container_width=True)

        scored_recs = [
            {"question_id": qid, "question_text": question_text, "variant": "A", "grounding": gA,
             "reasoning_flag": int(rA), "constraints_flag": int(cA), "emotion_flag": int(eA), "response": outA,
             "judge_raw_llama": jA_1_raw, "judge_raw_mistral": jA_2_raw, **mA},
            {"question_id": qid, "question_text": question_text, "variant": "B", "grounding": gB,
             "reasoning_flag": int(rB), "constraints_flag": int(cB), "emotion_flag": int(eB), "response": outB,
             "judge_raw_llama": jB_1_raw, "judge_raw_mistral": jB_2_raw, **mB},
        ]
        pd.DataFrame(scored_recs).to_csv(OUT_SCORES, mode="a", header=not OUT_SCORES.exists(), index=False)

        st.success(f"Saved: {OUT_RESULTS.name} and {OUT_SCORES.name}")

        # =========================================================
        # FINDINGS & COMPARISON (LIKE STATIC)
        # =========================================================

        live_df = pd.read_csv(OUT_SCORES)
        live_df = ensure_quality_columns(live_df)

        # ✅ make sure emotion exists
        if "emotion_flag" not in live_df.columns:
            live_df["emotion_flag"] = 0

        st.markdown("## Findings & Comparison")

        st.subheader(" Current Prompt A vs Prompt B ")
        q_df = live_df[live_df["question_id"] == qid].copy()
        last_A = q_df[q_df["variant"] == "A"].tail(1)
        last_B = q_df[q_df["variant"] == "B"].tail(1)

        if not last_A.empty and not last_B.empty:
            a = last_A.iloc[0]
            b = last_B.iloc[0]

            emoA = "ON" if int(a.get("emotion_flag", 0)) == 1 else "OFF"
            emoB = "ON" if int(b.get("emotion_flag", 0)) == 1 else "OFF"

            compare_df = pd.DataFrame([
                {"Variant": "A",
                 "Config": f"G={a['grounding']} | R={a['reasoning_flag']} | C={a['constraints_flag']} | Emotion={emoA}",
                 "Avg Judge Quality": round(a["avg_quality"], 3),
                 "Skill Coverage": round(a.get("skill_coverage", 0.0), 4),
                 "TF-IDF": round(a.get("tfidf_similarity", 0.0), 4),
                 "Semantic (SBERT)": round(a.get("semantic_similarity", 0.0), 4),
                 "Length": int(a.get("length", 0))},
                {"Variant": "B",
                 "Config": f"G={b['grounding']} | R={b['reasoning_flag']} | C={b['constraints_flag']} | Emotion={emoB}",
                 "Avg Judge Quality": round(b["avg_quality"], 3),
                 "Skill Coverage": round(b.get("skill_coverage", 0.0), 4),
                 "TF-IDF": round(b.get("tfidf_similarity", 0.0), 4),
                 "Semantic (SBERT)": round(b.get("semantic_similarity", 0.0), 4),
                 "Length": int(b.get("length", 0))},
            ])
            st.dataframe(compare_df, use_container_width=True)

            if a["avg_quality"] > b["avg_quality"]:
                st.success(f"🏆 Winner: Prompt A (avg_quality={a['avg_quality']:.3f})")
            elif b["avg_quality"] > a["avg_quality"]:
                st.success(f"🏆 Winner: Prompt B (avg_quality={b['avg_quality']:.3f})")
            else:
                st.info("🤝 Tie on avg judge quality.")
        else:
            st.info("No complete A & B rows found for this question yet.")

        # ---------------------------------------------------------
        # Aggregate findings like static (NOW includes Emotion)
        # ---------------------------------------------------------

        st.subheader("📊 Aggregate Findings Across All Live Runs")
        corr_live = live_df["quality_llama"].corr(live_df["quality_mistral"])
        st.metric("Live Judge Agreement (Pearson r)", f"{corr_live:.3f}")

        st.markdown("### Best Configurations")
        best_overall = (
            live_df.groupby(["grounding", "reasoning_flag", "constraints_flag", "emotion_flag"], as_index=False)["avg_quality"]
            .mean()
            .sort_values("avg_quality", ascending=False)
        )
        best_overall["Emotion"] = best_overall["emotion_flag"].map({0: "OFF", 1: "ON"})
        st.dataframe(best_overall.head(10).reset_index(drop=True), use_container_width=True)

        st.markdown("### 🧩 Component Effects (Avg Quality)")
        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.markdown("**Grounding**")
            st.dataframe(live_df.groupby("grounding", as_index=False)["avg_quality"].mean(), use_container_width=True)

        with c2:
            st.markdown("**Reasoning**")
            st.dataframe(live_df.groupby("reasoning_flag", as_index=False)["avg_quality"].mean(), use_container_width=True)

        with c3:
            st.markdown("**Constraints**")
            st.dataframe(live_df.groupby("constraints_flag", as_index=False)["avg_quality"].mean(), use_container_width=True)

        with c4:
            st.markdown("**Emotion**")
            emo_tbl = live_df.groupby("emotion_flag", as_index=False)["avg_quality"].mean()
            emo_tbl["Emotion"] = emo_tbl["emotion_flag"].map({0: "OFF", 1: "ON"})
            st.dataframe(emo_tbl[["Emotion", "avg_quality"]].rename(columns={"avg_quality": "avg_quality"}), use_container_width=True)

       
        # Emotion chart (explicit)
        emo_effect = live_df.groupby("emotion_flag", as_index=False)["avg_quality"].mean()
        emo_effect["Emotion"] = emo_effect["emotion_flag"].map({0: "OFF", 1: "ON"})
        st.altair_chart(
            alt.Chart(emo_effect).mark_bar().encode(
                x="Emotion:N",
                y="avg_quality:Q",
                tooltip=["Emotion", "avg_quality"]
            ).properties(title="Effect of Emotion (Live Runs)"),
            use_container_width=True
        )

        # Interaction: Emotion × Grounding (master-level)
        st.markdown("### Interaction: Emotion × Grounding")
        interaction = live_df.groupby(["grounding", "emotion_flag"], as_index=False)["avg_quality"].mean()
        interaction["Emotion"] = interaction["emotion_flag"].map({0: "OFF", 1: "ON"})
        interaction_chart = alt.Chart(interaction).mark_bar().encode(
            x="grounding:N",
            y="avg_quality:Q",
            column="Emotion:N",
            tooltip=["grounding", "Emotion", "avg_quality"]
        ).properties(title="Emotion × Grounding Interaction (Live Runs)")
        st.altair_chart(interaction_chart, use_container_width=True)

        st.markdown("### Judge Agreement Scatter Plot")
        scatter = (
            alt.Chart(live_df).mark_circle(size=60).encode(
                x="quality_llama:Q",
                y="quality_mistral:Q",
                tooltip=[
                    "question_id", "variant", "grounding",
                    "reasoning_flag", "constraints_flag", "emotion_flag", "avg_quality"
                ]
            ).properties(title="LLaMA Judge vs Mistral Judge (Live Runs)")
        )
        st.altair_chart(scatter, use_container_width=True)

        with st.expander("Show raw live results (interactive_scores.csv)"):
            st.dataframe(live_df.tail(200), use_container_width=True)


if __name__ == "__main__":
    run_live_app()