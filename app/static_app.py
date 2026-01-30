def run_static_app():
    import streamlit as st
    import pandas as pd
    import re
    from pathlib import Path
    import altair as alt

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
        kv = dict(re.findall(r"(relevance|completeness|reasoning|alignment)\s*=\s*([0-9])", text))

        def to_int(v): return int(v) if v.isdigit() else 0

        return {
            "relevance": to_int(kv.get("relevance", "0")),
            "completeness": to_int(kv.get("completeness", "0")),
            "judge_reasoning": to_int(kv.get("reasoning", "0")),
            "alignment": to_int(kv.get("alignment", "0")),
        }

    st.header("Static Research Pipeline")

    # -------------------------------------------------
    # Sidebar
    # -------------------------------------------------
    with st.sidebar:
        step = st.radio("Project Flow", [
            "1. Career Questions",
            "2. Prompt Components",
            "4. What Goes Into the LLM",
            "5. LLM Output",
            "6. Automated Evaluation",
            "7. Analysis & Findings",
        ])
        judge = st.radio("Evaluation Judge", ["LLaMA", "Mistral"])

    judge_col = "judge_raw_llama" if judge == "LLaMA" else "judge_raw_mistral"

    # -------------------------------------------------
    # 1. Questions
    # -------------------------------------------------
    if step == "1. Career Questions":
        questions = pd.read_csv(ROOT / "data/questions/dev_questions.csv")
        st.dataframe(questions.reset_index(drop=True), width="stretch")

    # -------------------------------------------------
    # 2. Prompt Components
    # -------------------------------------------------
    elif step == "2. Prompt Components":
        st.subheader("Prompt Components")
        COMPONENTS_DIR = ROOT / "prompts/components"

        def show_component(title, filename):
            path = COMPONENTS_DIR / filename
            st.markdown(f"### {title}")
            st.code(path.read_text() if path.exists() else "File not found")

        show_component("C1 Role", "C1_role.txt")
        show_component("C2 Task", "C2_task.txt")
        show_component("C3 Grounding", "C3_grounding_on.txt")
        show_component("C4 Reasoning", "C4_reasoning_on.txt")
        show_component("C6 Constraints", "C6_constraints_on.txt")

    # -------------------------------------------------
    # 4. Prompt Conditions
    # -------------------------------------------------
    elif step == "4. What Goes Into the LLM":
        st.table(pd.DataFrame(
            conditions,
            columns=["Prompt ID", "Grounding", "Reasoning", "Constraints"]
        ))

    # -------------------------------------------------
    # 5. LLM Output
    # -------------------------------------------------
    elif step == "5. LLM Output":
        scores = pd.read_csv(ROOT / "evaluation/scoresNewMultiLLM.csv")
        questions = pd.read_csv(ROOT / "data/questions/dev_questions.csv")

        q_map = dict(zip(questions.question_id, questions.question_text))
        qid = st.selectbox("Select question", questions.question_id,
                           format_func=lambda q: f"{q}: {q_map[q]}")

        for pid, g, r, c in conditions:
            match = scores[(scores.question_id == qid) &
                           (scores.grounding == g) &
                           (scores.reasoning == r) &
                           (scores.constraints == c)]
            if not match.empty:
                st.subheader(pid)
                st.markdown(match.iloc[0]["response"])

    # -------------------------------------------------
    # 6. Automated Evaluation
    # -------------------------------------------------
    elif step == "6. Automated Evaluation":
        scores = pd.read_csv(ROOT / "evaluation/scoresNewMultiLLM.csv")
        questions = pd.read_csv(ROOT / "data/questions/dev_questions.csv")

        q_map = dict(zip(questions.question_id, questions.question_text))
        qid = st.selectbox("Select question", questions.question_id,
                           format_func=lambda q: f"{q}: {q_map[q]}")

        rows = []
        q_data = scores[scores.question_id == qid]

        for pid, g, r, c in conditions:
            m = q_data[(q_data.grounding == g) &
                       (q_data.reasoning == r) &
                       (q_data.constraints == c)]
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

        st.dataframe(pd.DataFrame(rows).reset_index(drop=True), width="stretch")

    # -------------------------------------------------
    # 7. FULL ANALYSIS
    # -------------------------------------------------
    elif step == "7. Analysis & Findings":
        scores = pd.read_csv(ROOT / "evaluation/scoresNewMultiLLM.csv")

        parsed_llama = scores["judge_raw_llama"].apply(parse_judge_scores).apply(pd.Series).add_prefix("llama_")
        parsed_mistral = scores["judge_raw_mistral"].apply(parse_judge_scores).apply(pd.Series).add_prefix("mistral_")
        scores = pd.concat([scores, parsed_llama, parsed_mistral], axis=1)

        scores["quality_llama"] = scores[["llama_relevance","llama_completeness","llama_judge_reasoning","llama_alignment"]].mean(axis=1)
        scores["quality_mistral"] = scores[["mistral_relevance","mistral_completeness","mistral_judge_reasoning","mistral_alignment"]].mean(axis=1)

        corr = scores["quality_llama"].corr(scores["quality_mistral"])
        st.metric("Judge Agreement (Pearson r)", f"{corr:.3f}")

        st.subheader("🏆 Best Prompt per Job Category")
        best_job = scores.groupby(["job_category","grounding","reasoning","constraints"])[["quality_llama","quality_mistral"]].mean().reset_index()
        best_job["avg_quality"] = best_job[["quality_llama","quality_mistral"]].mean(axis=1)
        st.dataframe(best_job.sort_values("avg_quality", ascending=False).groupby("job_category").head(1).reset_index(drop=True), width="stretch")

        st.subheader("🥇 Best Prompt Overall")
        best_overall = scores.groupby(["grounding","reasoning","constraints"])[["quality_llama","quality_mistral"]].mean().reset_index()
        best_overall["avg_quality"] = best_overall[["quality_llama","quality_mistral"]].mean(axis=1)
        st.dataframe(best_overall.sort_values("avg_quality", ascending=False).head(5).reset_index(drop=True), width="stretch")

        st.subheader("🧩 Component Effects")
        col1, col2, col3 = st.columns(3)
        col1.dataframe(scores.groupby("grounding")[["quality_llama","quality_mistral"]].mean().reset_index(), width="stretch")
        col2.dataframe(scores.groupby("reasoning")[["quality_llama","quality_mistral"]].mean().reset_index(), width="stretch")
        col3.dataframe(scores.groupby("constraints")[["quality_llama","quality_mistral"]].mean().reset_index(), width="stretch")

        st.subheader("📊 Component Impact on Quality")

        comp_df = scores.copy()
        comp_df["avg_quality"] = comp_df[["quality_llama", "quality_mistral"]].mean(axis=1)

        grounding_chart = alt.Chart(
            comp_df.groupby("grounding")["avg_quality"].mean().reset_index()
        ).mark_bar().encode(
            x="grounding",
            y="avg_quality",
            tooltip=["grounding", "avg_quality"]
        ).properties(title="Effect of Grounding")

        reasoning_chart = alt.Chart(
            comp_df.groupby("reasoning")["avg_quality"].mean().reset_index()
        ).mark_bar().encode(
            x="reasoning:N",
            y="avg_quality",
            tooltip=["reasoning", "avg_quality"]
        ).properties(title="Effect of Reasoning")

        constraints_chart = alt.Chart(
            comp_df.groupby("constraints")["avg_quality"].mean().reset_index()
        ).mark_bar().encode(
            x="constraints:N",
            y="avg_quality",
            tooltip=["constraints", "avg_quality"]
        ).properties(title="Effect of Constraints")

        st.altair_chart(grounding_chart, use_container_width=True)
        st.altair_chart(reasoning_chart, use_container_width=True)
        st.altair_chart(constraints_chart, use_container_width=True)

        st.subheader("⚖️ Largest Judge Disagreements")
        scores["judge_gap"] = scores["quality_llama"] - scores["quality_mistral"]
        scores["abs_gap"] = scores["judge_gap"].abs()
        st.dataframe(scores.sort_values("abs_gap", ascending=False)[[
            "job_category","grounding","reasoning","constraints",
            "quality_llama","quality_mistral","judge_gap"
        ]].head(10).reset_index(drop=True), width="stretch")

        st.subheader("📈 Judge Agreement Scatter")

        scatter = alt.Chart(scores).mark_circle(size=60).encode(
            x="quality_llama",
            y="quality_mistral",
            tooltip=["job_category", "grounding", "reasoning", "constraints"]
        ).properties(
            title="Agreement Between LLaMA and Mistral Judges"
        )

        st.altair_chart(scatter, use_container_width=True)

        st.subheader("🏅 Global Prompt Ranking")

        ranking = best_overall.sort_values("avg_quality", ascending=False).copy()
        ranking["config"] = (
            "G=" + ranking["grounding"] +
            " | R=" + ranking["reasoning"].astype(str) +
            " | C=" + ranking["constraints"].astype(str)
        )

        rank_chart = alt.Chart(ranking.head(10)).mark_bar().encode(
            x="avg_quality",
            y=alt.Y("config", sort="-x"),
            tooltip=["avg_quality", "config"]
        ).properties(title="Top Prompt Configurations Overall")

        st.altair_chart(rank_chart, use_container_width=True)
