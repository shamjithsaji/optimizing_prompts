def run_static_app():
    import streamlit as st
    import pandas as pd
    import re
    from pathlib import Path

    ROOT = Path(__file__).resolve().parents[1]

    # -------------------------------------------------
    # Prompt conditions
    # -------------------------------------------------
    conditions = [
        ("P1", "OFF", 0, 0),
        ("P2", "OFF", 0, 1),
        ("P3", "OFF", 1, 0),
        ("P4", "OFF", 1, 1),
        ("P5", "ONET", 0, 0),
        ("P6", "ONET", 0, 1),
        ("P7", "ONET", 1, 0),
        ("P8", "ONET", 1, 1),
        ("P9", "ESCO", 0, 0),
        ("P10", "ESCO", 0, 1),
        ("P11", "ESCO", 1, 0),
        ("P12", "ESCO", 1, 1),
    ]

    # -------------------------------------------------
    # Judge score parser
    # -------------------------------------------------
    def parse_judge_scores(judge_text):
        text = str(judge_text)
        kv = dict(
            re.findall(
                r"(relevance|completeness|reasoning|alignment)\s*=\s*([0-9])",
                text
            )
        )

        def to_int(v):
            return int(v) if v.isdigit() else 0

        return {
            "relevance": to_int(kv.get("relevance", "0")),
            "completeness": to_int(kv.get("completeness", "0")),
            "judge_reasoning": to_int(kv.get("reasoning", "0")),
            "alignment": to_int(kv.get("alignment", "0")),
        }

    # -------------------------------------------------
    # Page content (NO set_page_config here)
    # -------------------------------------------------
    st.header("Static Research Pipeline")

    st.markdown("""
    This interface demonstrates how **modular prompt formats**
    influence the quality of LLM-generated career guidance.
    """)

    # -------------------------------------------------
    # Sidebar controls (STATIC ONLY)
    # -------------------------------------------------
    with st.sidebar:
        step = st.radio(
            "Project Flow",
            [
                "1. Career Questions",
                "2. Prompt Components",
                "4. What Goes Into the LLM",
                "5. LLM Output",
                "6. Automated Evaluation",
                "7. Analysis & Findings",
            ]
        )

        judge = st.radio(
            "Evaluation Judge",
            ["LLaMA", "Mistral"]
        )

        st.caption(
            "Each judge evaluates responses independently. "
            "Differences reflect model-specific preferences."
        )

    judge_col = "judge_raw_llama" if judge == "LLaMA" else "judge_raw_mistral"

    # -------------------------------------------------
    # Section 1: Career Questions
    # -------------------------------------------------
    if step == "1. Career Questions":
        st.subheader("Career Questions")
        questions = pd.read_csv(ROOT / "data/questions/dev_questions.csv")
        st.dataframe(questions, width="stretch")

    # -------------------------------------------------
    # Section 2: Prompt Components
    # -------------------------------------------------
    elif step == "2. Prompt Components":
        st.subheader("Prompt Components")
        COMPONENTS_DIR = ROOT / "prompts/components"

        def show_component(title, filename, desc):
            st.markdown(f"### {title}")
            st.write(desc)
            path = COMPONENTS_DIR / filename
            st.code(path.read_text() if path.exists() else "File not found")

        st.markdown("#### Fixed Components")
        show_component("C1 — Role", "C1_role.txt", "Defines assistant persona.")
        show_component("C2 — Task", "C2_task.txt", "Defines task objective.")
        show_component("C5 — Output Format", "C5_output.txt", "Enforces structure.")
        show_component("C7 — Style", "C7_style.txt", "Controls verbosity.")

        st.markdown("#### Variable Components")
        show_component("C3 — Grounding OFF", "C3_grounding_off.txt", "No dataset.")
        show_component("C3 — Grounding ON", "C3_grounding_on.txt", "Injects dataset.")
        show_component("C4 — Reasoning OFF", "C4_reasoning_off.txt", "No reasoning.")
        show_component("C4 — Reasoning ON", "C4_reasoning_on.txt", "Structured reasoning.")
        show_component("C6 — Constraints OFF", "C6_constraints_off.txt", "No constraints.")
        show_component("C6 — Constraints ON", "C6_constraints_on.txt", "Limits hallucination.")

    # -------------------------------------------------
    # Section 4: What Goes Into the LLM
    # -------------------------------------------------
    elif step == "4. What Goes Into the LLM":
        st.subheader("Prompt Conditions")
        st.table(pd.DataFrame(
            conditions,
            columns=["Prompt ID", "Grounding", "Reasoning", "Constraints"]
        ))

    # -------------------------------------------------
    # Section 5: LLM Output
    # -------------------------------------------------
    elif step == "5. LLM Output":
        scores = pd.read_csv(ROOT / "evaluation/scoresNewMultiLLM.csv")
        questions = pd.read_csv(ROOT / "data/questions/dev_questions.csv")

        q_map = dict(zip(questions.question_id, questions.question_text))
        qid = st.selectbox(
            "Select question",
            questions.question_id,
            format_func=lambda q: f"{q}: {q_map[q]}"
        )

        for pid, g, r, c in conditions:
            match = scores[
                (scores.question_id == qid) &
                (scores.grounding == g) &
                (scores.reasoning == r) &
                (scores.constraints == c)
            ]
            if not match.empty:
                st.subheader(pid)
                st.markdown(match.iloc[0]["response"])

    # -------------------------------------------------
    # Section 6: Automated Evaluation
    # -------------------------------------------------
    elif step == "6. Automated Evaluation":
        scores = pd.read_csv(ROOT / "evaluation/scoresNewMultiLLM.csv")
        questions = pd.read_csv(ROOT / "data/questions/dev_questions.csv")

        q_map = dict(zip(questions.question_id, questions.question_text))
        qid = st.selectbox(
            "Select question",
            questions.question_id,
            format_func=lambda q: f"{q}: {q_map[q]}"
        )

        rows = []
        q_data = scores[scores.question_id == qid]

        for pid, g, r, c in conditions:
            m = q_data[
                (q_data.grounding == g) &
                (q_data.reasoning == r) &
                (q_data.constraints == c)
            ]
            if not m.empty:
                r0 = m.iloc[0]
                js = parse_judge_scores(r0[judge_col])
                quality = sum(js.values()) / 4

                rows.append({
                    "Prompt": pid,
                    "Grounding": g,
                    "Reasoning": r,
                    "Constraints": c,
                    "Quality": round(quality, 2),
                    "Length": r0["length"],
                    "Skill Coverage": r0["skill_coverage"],
                    "TF-IDF": r0["tfidf_similarity"],
                })

        st.dataframe(pd.DataFrame(rows), width="stretch")

    # -------------------------------------------------
    # Section 7: Analysis & Findings
    # -------------------------------------------------
    elif step == "7. Analysis & Findings":
        scores = pd.read_csv(ROOT / "evaluation/scoresNewMultiLLM.csv")
        parsed = scores[judge_col].apply(parse_judge_scores)
        scores = pd.concat([scores, parsed.apply(pd.Series)], axis=1)

        scores["quality"] = scores[
            ["relevance", "completeness", "judge_reasoning", "alignment"]
        ].mean(axis=1)

        summary = (
            scores.groupby(["grounding", "reasoning", "constraints"])
            .quality.mean()
            .reset_index()
            .sort_values("quality", ascending=False)
        )

        st.dataframe(summary.head(5), width="stretch")
