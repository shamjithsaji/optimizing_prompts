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

# Fixed temperature (do NOT expose as slider)
TEMP = float(os.environ.get("OLLAMA_TEMPERATURE", "0.2"))


# ============================================================
# Robust Ollama client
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
# Judge parsing + quality (judge score 1–5 averaged)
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
    # back-compat: your saved csv columns are judge_raw_llama / judge_raw_mistral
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
# Dynamic comparison helpers
#   ✅ IMPORTANT: uses your current column names:
#       grounding, reasoning, constraints, emotion
# ============================================================

def config_label(row: pd.Series) -> str:
    parts = []
    parts.append(f"G={row.get('grounding', 'OFF')}")
    parts.append(f"R={int(row.get('reasoning', 0))}")
    parts.append(f"C={int(row.get('constraints', 0))}")
    parts.append(f"E={int(row.get('emotion', 0))}")
    return " | ".join(parts)


def varied_components(a: pd.Series, b: pd.Series) -> list[str]:
    check = [
        ("Grounding", "grounding"),
        ("Reasoning", "reasoning"),
        ("Constraints", "constraints"),
        ("Emotion", "emotion"),
    ]
    diffs: list[str] = []
    for label, col in check:
        if col in a.index and col in b.index:
            if str(a.get(col)) != str(b.get(col)):
                diffs.append(label)
    return diffs


# ============================================================
# Main Streamlit app
# ============================================================

def run_live_app():
    st.set_page_config(layout="wide")
    st.title("Live Prompt Optimization (Interactive)")

    # Sidebar locked configuration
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

    # Config selectors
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
        # ✅ run_id ensures A and B belong to same click/run
        run_id = pd.Timestamp.utcnow().strftime("%Y%m%d-%H%M%S-%f")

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

        # Save raw generations (include run_id)
        recs = [
            {
                "run_id": run_id,
                "question_id": qid,
                "question_text": question_text,
                "variant": "A",
                "grounding": gA,
                "reasoning": int(rA),
                "constraints": int(cA),
                "emotion": int(eA),
                "response": outA,
                "gen_model": GEN_MODEL,
            },
            {
                "run_id": run_id,
                "question_id": qid,
                "question_text": question_text,
                "variant": "B",
                "grounding": gB,
                "reasoning": int(rB),
                "constraints": int(cB),
                "emotion": int(eB),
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
            # judge temperature should be 0 for stability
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

        # Save scored generations (include run_id)
        scored_recs = [
            {"run_id": run_id, "question_id": qid, "question_text": question_text, "variant": "A", "grounding": gA,
             "reasoning": int(rA), "constraints": int(cA), "emotion": int(eA), "response": outA,
             "judge_raw_llama": jA_1_raw, "judge_raw_mistral": jA_2_raw, **mA},
            {"run_id": run_id, "question_id": qid, "question_text": question_text, "variant": "B", "grounding": gB,
             "reasoning": int(rB), "constraints": int(cB), "emotion": int(eB), "response": outB,
             "judge_raw_llama": jB_1_raw, "judge_raw_mistral": jB_2_raw, **mB},
        ]
        pd.DataFrame(scored_recs).to_csv(OUT_SCORES, mode="a", header=not OUT_SCORES.exists(), index=False)

        st.success(f"Saved: {OUT_RESULTS.name} and {OUT_SCORES.name}")

        # =========================================================
        # FINDINGS & COMPARISON
        #   ✅ only selected question (qid)
        #   ✅ compare A vs B from SAME run_id
        #   ✅ show graphs only for affected components
        #   ✅ green=best, red=worst
        # =========================================================

        live_df = pd.read_csv(OUT_SCORES)
        live_df = ensure_quality_columns(live_df)

        for col in ["emotion", "reasoning", "constraints"]:
            if col not in live_df.columns:
                live_df[col] = 0

        # Only this question
        live_df = live_df[live_df["question_id"] == qid].copy()

        # Only last N rows for this question (optional)
        N = 50
        if len(live_df) > N:
            live_df = live_df.tail(N).copy()

        st.markdown("## Findings & Comparison")

        # Compare within latest run_id (most recent click/run)
        if "run_id" in live_df.columns and not live_df.empty:
            last_run_id = live_df["run_id"].iloc[-1]
            run_df = live_df[live_df["run_id"] == last_run_id].copy()
        else:
            run_df = live_df.copy()

        st.subheader("Current Prompt A vs Prompt B")

        last_A = run_df[run_df["variant"] == "A"].tail(1)
        last_B = run_df[run_df["variant"] == "B"].tail(1)

        diffs: list[str] = []

        if not last_A.empty and not last_B.empty:
            a = last_A.iloc[0]
            b = last_B.iloc[0]

            diffs = varied_components(a, b)
            if diffs:
                st.caption("Compared components: " + ", ".join(diffs))
            else:
                st.caption("Compared components: (none detected — A and B config look identical)")

            compare_df = pd.DataFrame([
                {"Variant": "A",
                 "Config": config_label(a),
                 "Avg Judge Quality": round(float(a.get("avg_quality", 0.0)), 3),
                 "Skill Coverage": round(float(a.get("skill_coverage", 0.0)), 4),
                 "TF-IDF": round(float(a.get("tfidf_similarity", 0.0)), 4),
                 "Semantic (SBERT)": round(float(a.get("semantic_similarity", 0.0)), 4),
                 "Length": int(a.get("length", 0))},
                {"Variant": "B",
                 "Config": config_label(b),
                 "Avg Judge Quality": round(float(b.get("avg_quality", 0.0)), 3),
                 "Skill Coverage": round(float(b.get("skill_coverage", 0.0)), 4),
                 "TF-IDF": round(float(b.get("tfidf_similarity", 0.0)), 4),
                 "Semantic (SBERT)": round(float(b.get("semantic_similarity", 0.0)), 4),
                 "Length": int(b.get("length", 0))},
            ])
            st.dataframe(compare_df, use_container_width=True)

            if float(a.get("avg_quality", 0.0)) > float(b.get("avg_quality", 0.0)):
                st.success(f"🏆 Winner: Prompt A (avg_quality={float(a.get('avg_quality', 0.0)):.3f})")
            elif float(b.get("avg_quality", 0.0)) > float(a.get("avg_quality", 0.0)):
                st.success(f"🏆 Winner: Prompt B (avg_quality={float(b.get('avg_quality', 0.0)):.3f})")
            else:
                st.info("🤝 Tie on avg judge quality.")
        else:
            st.info("No complete A & B rows found for the latest run.")

        # Aggregate stats (this question only)
        st.subheader("Aggregate Findings (Only This Question)")
        if len(live_df) >= 2:
            corr_live = live_df["quality_llama"].corr(live_df["quality_mistral"])
            if pd.isna(corr_live):
                corr_live = 0.0
            st.metric("Judge Agreement (Pearson r)", f"{corr_live:.3f}")
        else:
            st.metric("Judge Agreement (Pearson r)", "n/a")

        # Component Effects (only affected)
        st.markdown("### Component Effects (Only Affected Components)")

        effect_map = {
            "Grounding": "grounding",
            "Reasoning": "reasoning",
            "Constraints": "constraints",
            "Emotion": "emotion",
        }

        if not diffs:
            st.info("No component differs between A and B, so there are no component effects to plot.")
        else:
            cols = st.columns(len(diffs))
            for i, comp in enumerate(diffs):
                col_name = effect_map.get(comp)
                if not col_name or col_name not in live_df.columns:
                    continue

                with cols[i]:
                    st.markdown(f"**{comp}**")

                    tbl = (
                        live_df.groupby(col_name, as_index=False)["avg_quality"]
                        .mean()
                        .sort_values(col_name)
                    )

                    if col_name == "emotion":
                        tbl["Emotion"] = tbl["emotion"].map({0: "OFF", 1: "ON"})
                        st.dataframe(tbl[["Emotion", "avg_quality"]], use_container_width=True)
                        chart_x = alt.X("Emotion:N", title=comp)
                        chart_data = tbl[["Emotion", "avg_quality"]].copy()
                        x_field = "Emotion"
                    else:
                        st.dataframe(tbl, use_container_width=True)
                        chart_x = alt.X(f"{col_name}:N", title=comp)
                        chart_data = tbl[[col_name, "avg_quality"]].copy()
                        x_field = col_name

                    # ✅ green best, red worst
                    max_val = chart_data["avg_quality"].max()
                    chart_data["color"] = chart_data["avg_quality"].apply(
                        lambda x: "green" if x == max_val else "red"
                    )

                    chart = (
                        alt.Chart(chart_data)
                        .mark_bar()
                        .encode(
                            x=chart_x,
                            y=alt.Y("avg_quality:Q", title="Avg Judge Quality"),
                            color=alt.Color(
                                "color:N",
                                scale=alt.Scale(domain=["green", "red"], range=["#0C760C", "#8D0F01"]),
                                legend=None,
                            ),
                            tooltip=[alt.Tooltip(f"{x_field}:N", title=comp),
                                     alt.Tooltip("avg_quality:Q", format=".3f")],
                        )
                    )
                    st.altair_chart(chart, use_container_width=True)


if __name__ == "__main__":
    run_live_app()