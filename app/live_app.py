# live_app.py
from __future__ import annotations

def run_live_app():
    import streamlit as st
    import pandas as pd
    import re
    import json
    import time
    from pathlib import Path
    import altair as alt
    import requests

    ROOT = Path(__file__).resolve().parents[1]
    COMPONENTS_DIR = ROOT / "prompts/components"
    QUESTIONS_PATH = ROOT / "data/questions/dev_questions.csv"

    st.header("Live Prompt Optimization (Interactive)")

    # ----------------------------
    # Prompt condition space
    # ----------------------------
    # Your original 12 configs
    base_conditions = [
        ("P1",  "OFF",  0, 0),
        ("P2",  "OFF",  0, 1),
        ("P3",  "OFF",  1, 0),
        ("P4",  "OFF",  1, 1),
        ("P5",  "ONET", 0, 0),
        ("P6",  "ONET", 0, 1),
        ("P7",  "ONET", 1, 0),
        ("P8",  "ONET", 1, 1),
        ("P9",  "ESCO", 0, 0),
        ("P10", "ESCO", 0, 1),
        ("P11", "ESCO", 1, 0),
        ("P12", "ESCO", 1, 1),
    ]

    # Add Emotion flag (C8) as a live toggle PER prompt config (A and B).
    # We'll store as emotion ∈ {0,1} for each selected prompt.

    # ----------------------------
    # Utilities
    # ----------------------------
    def read_component(filename: str) -> str:
        path = COMPONENTS_DIR / filename
        return path.read_text(encoding="utf-8") if path.exists() else ""

    def parse_judge_scores(judge_text: str) -> dict:
        text = str(judge_text)
        kv = dict(re.findall(r"(relevance|completeness|reasoning|alignment)\s*=\s*([0-9])", text))

        def to_int(v): return int(v) if str(v).isdigit() else 0

        return {
            "relevance": to_int(kv.get("relevance", "0")),
            "completeness": to_int(kv.get("completeness", "0")),
            "judge_reasoning": to_int(kv.get("reasoning", "0")),
            "alignment": to_int(kv.get("alignment", "0")),
        }

    def quality_from_scores(d: dict) -> float:
        return (d["relevance"] + d["completeness"] + d["judge_reasoning"] + d["alignment"]) / 4.0

    def build_prompt(
        question_text: str,
        grounding: str,
        reasoning: int,
        constraints: int,
        emotion: int,
    ) -> str:
        """
        Compose your prompt from components.

        Update filenames to match YOUR actual component files.
        """
        # REQUIRED base components
        c1 = read_component("C1_role.txt")
        c2 = read_component("C2_task.txt")

        # Grounding variations (you already use OFF/ONET/ESCO in conditions)
        if grounding == "ONET":
            c3 = read_component("C3_grounding_on.txt")  # or a dedicated ONET file
        elif grounding == "ESCO":
            c3 = read_component("C3_grounding_on.txt")  # if you have separate file, switch it here
        else:
            c3 = ""  # OFF

        # Reasoning
        c4 = read_component("C4_reasoning_on.txt") if int(reasoning) == 1 else ""

        # Constraints
        c6 = read_component("C6_constraints_on.txt") if int(constraints) == 1 else ""

        # Emotion (NEW C8)
        c8 = read_component("C8_emotion_on.txt") if int(emotion) == 1 else ""

        # Compose
        parts = [
            c1.strip(),
            c2.strip(),
            c3.strip(),
            c4.strip(),
            c6.strip(),
            c8.strip(),
            "",
            f"QUESTION:\n{question_text}".strip(),
        ]
        # Keep only non-empty blocks separated by blank lines
        return "\n\n".join([p for p in parts if p])

    def ollama_generate(model: str, prompt: str, temperature: float = 0.2) -> str:
        """
        Uses Ollama HTTP API.
        Requires: Ollama running locally (default http://localhost:11434).
        """
        url = "http://localhost:11434/api/generate"
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature},
        }
        r = requests.post(url, json=payload, timeout=300)
        r.raise_for_status()
        data = r.json()
        return data.get("response", "").strip()

    def simple_metrics(response: str, question_text: str) -> dict:
        """
        Lightweight, local metrics (fast). Replace with your real ones if needed.
        """
        resp = response or ""
        length = len(resp.split())
        # toy similarity proxy: shared word fraction
        q_words = set(re.findall(r"\w+", question_text.lower()))
        r_words = set(re.findall(r"\w+", resp.lower()))
        overlap = len(q_words & r_words)
        denom = max(1, len(q_words))
        overlap_ratio = overlap / denom
        return {
            "length": length,
            "overlap_ratio": round(overlap_ratio, 3),
        }

    # ----------------------------
    # Sidebar controls
    # ----------------------------
    with st.sidebar:
        st.subheader("Live Controls")

        # Models
        gen_model = st.selectbox("Generation model (Ollama)", ["llama3", "mistral", "llama3.1", "qwen2.5"], index=0)
        judge_model = st.selectbox("Judge model (Ollama)", ["llama3", "mistral"], index=1)

        temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)

        st.divider()
        st.caption("Pick prompt configs for A and B")

    # ----------------------------
    # Load questions
    # ----------------------------
    if not QUESTIONS_PATH.exists():
        st.error(f"Questions file not found: {QUESTIONS_PATH}")
        return

    questions = pd.read_csv(QUESTIONS_PATH)
    if "question_id" not in questions.columns or "question_text" not in questions.columns:
        st.error("dev_questions.csv must contain columns: question_id, question_text")
        return

    q_map = dict(zip(questions.question_id, questions.question_text))
    qid = st.selectbox(
        "Select a question",
        questions.question_id,
        format_func=lambda q: f"{q}: {q_map[q]}",
    )
    question_text = q_map[qid]

    # ----------------------------
    # Prompt A/B selectors
    # ----------------------------
    colA, colB = st.columns(2)

    def condition_label(row):
        pid, g, r, c = row
        return f"{pid}  |  G={g}, R={r}, C={c}"

    with colA:
        st.markdown("### Prompt A")
        a_base = st.selectbox("Config A", base_conditions, format_func=condition_label, key="a_cfg")
        a_emotion = st.toggle("C8 Emotion ON (A)", value=False, key="a_emotion")

    with colB:
        st.markdown("### Prompt B")
        b_base = st.selectbox("Config B", base_conditions, format_func=condition_label, key="b_cfg")
        b_emotion = st.toggle("C8 Emotion ON (B)", value=True, key="b_emotion")

    # ----------------------------
    # Run button
    # ----------------------------
    run = st.button("Run Live Comparison", type="primary")

    if run:
        pidA, gA, rA, cA = a_base
        pidB, gB, rB, cB = b_base

        # Build prompts
        promptA = build_prompt(question_text, gA, rA, cA, int(a_emotion))
        promptB = build_prompt(question_text, gB, rB, cB, int(b_emotion))

        # Display prompts
        st.subheader("What Goes Into the LLM")
        pcol1, pcol2 = st.columns(2)
        with pcol1:
            st.markdown(f"**Prompt A ({pidA})**")
            st.code(promptA)
        with pcol2:
            st.markdown(f"**Prompt B ({pidB})**")
            st.code(promptB)

        # Generate
        st.subheader("LLM Output")
        with st.spinner("Generating responses..."):
            t0 = time.time()
            outA = ollama_generate(gen_model, promptA, temperature=temperature)
            outB = ollama_generate(gen_model, promptB, temperature=temperature)
            gen_s = round(time.time() - t0, 2)

        ocol1, ocol2 = st.columns(2)
        with ocol1:
            st.markdown("**Response A**")
            st.write(outA)
        with ocol2:
            st.markdown("**Response B**")
            st.write(outB)

        st.caption(f"Generation time: {gen_s}s")

        # Judge prompts (simple rubric)
        judge_prompt_tpl = """You are an evaluator. Score the response to the question.
Return ONLY scores in the exact format:
relevance = X
completeness = X
reasoning = X
alignment = X
Where X is an integer 0-5.

Question:
{question}

Response:
{response}
"""

        st.subheader("Automated Evaluation (Judge)")
        with st.spinner("Judging A and B..."):
            jA_raw = ollama_generate(judge_model, judge_prompt_tpl.format(question=question_text, response=outA), temperature=0.0)
            jB_raw = ollama_generate(judge_model, judge_prompt_tpl.format(question=question_text, response=outB), temperature=0.0)

        sA = parse_judge_scores(jA_raw)
        sB = parse_judge_scores(jB_raw)
        qA = quality_from_scores(sA)
        qB = quality_from_scores(sB)

        mA = simple_metrics(outA, question_text)
        mB = simple_metrics(outB, question_text)

        eval_rows = [
            {
                "Prompt": f"A ({pidA})",
                "Grounding": gA,
                "Reasoning": rA,
                "Constraints": cA,
                "Emotion": int(a_emotion),
                "Quality": round(qA, 2),
                **{f"judge_{k}": v for k, v in sA.items()},
                **mA,
            },
            {
                "Prompt": f"B ({pidB})",
                "Grounding": gB,
                "Reasoning": rB,
                "Constraints": cB,
                "Emotion": int(b_emotion),
                "Quality": round(qB, 2),
                **{f"judge_{k}": v for k, v in sB.items()},
                **mB,
            },
        ]
        eval_df = pd.DataFrame(eval_rows)

        st.dataframe(eval_df, width="stretch")

        # Show raw judge text (optional)
        with st.expander("Show raw judge outputs"):
            st.markdown("**Judge A**")
            st.code(jA_raw)
            st.markdown("**Judge B**")
            st.code(jB_raw)

        # ----------------------------
        # Analysis & charts
        # ----------------------------
        st.subheader("Analysis & Findings (A vs B)")

        # Winner
        winner = "A" if qA > qB else ("B" if qB > qA else "Tie")
        st.metric("Winner (by Quality)", winner, delta=f"{round(qA - qB, 2)} (A-B)")

        # Component delta summary
        comp_delta = pd.DataFrame([
            {"component": "grounding", "A": gA, "B": gB},
            {"component": "reasoning", "A": rA, "B": rB},
            {"component": "constraints", "A": cA, "B": cB},
            {"component": "emotion (C8)", "A": int(a_emotion), "B": int(b_emotion)},
        ])
        st.table(comp_delta)

        # Bar chart: judge sub-scores A vs B
        score_long = []
        for label, scores in [("A", sA), ("B", sB)]:
            for k, v in scores.items():
                score_long.append({"Prompt": label, "Metric": k, "Score": v})
        score_long = pd.DataFrame(score_long)

        chart = alt.Chart(score_long).mark_bar().encode(
            x="Metric:N",
            y="Score:Q",
            xOffset="Prompt:N",
            tooltip=["Prompt", "Metric", "Score"],
        ).properties(title="Judge Sub-scores: A vs B")

        st.altair_chart(chart, use_container_width=True)

        # Quality comparison chart
        q_df = pd.DataFrame([
            {"Prompt": "A", "Quality": qA},
            {"Prompt": "B", "Quality": qB},
        ])
        q_chart = alt.Chart(q_df).mark_bar().encode(
            x="Prompt:N",
            y="Quality:Q",
            tooltip=["Prompt", "Quality"]
        ).properties(title="Average Quality (Judge)")

        st.altair_chart(q_chart, use_container_width=True)