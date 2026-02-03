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
    # Judge score parser (static pages: expects '=')
    # -------------------------------------------------
    def parse_judge_scores(judge_text):
        text = str(judge_text).lower()
        kv = dict(re.findall(r"(relevance|completeness|reasoning|alignment)\s*=\s*([0-9])", text))

        def to_int(v):
            return int(v) if str(v).isdigit() else 0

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
        st.dataframe(questions.reset_index(drop=True), use_container_width=True)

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
        show_component("C7 Style", "C7_style.txt")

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
        scores = pd.read_csv(ROOT / "evaluation/scores_combined.csv")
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
    # 6. Automated Evaluation (NOW shows Semantic)
    # -------------------------------------------------
    elif step == "6. Automated Evaluation":
        # NOTE: if you want Step 6 to use the NEW file, change this to scores_combined.csv
        scores = pd.read_csv(ROOT / "evaluation/scores_combined.csv")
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
                js = parse_judge_scores(r0.get(judge_col, ""))
                quality = sum(js.values()) / 4

                rows.append({
                    "Prompt": pid,
                    "Grounding": g,
                    "Reasoning": r,
                    "Constraints": c,
                    "Quality": round(quality, 2),
                    "Length": r0.get("length", None),
                    "Skill Coverage": r0.get("skill_coverage", None),
                    "TF-IDF": r0.get("tfidf_similarity", None),
                    "Semantic (SBERT)": r0.get("semantic_similarity", None),
                })

        st.dataframe(pd.DataFrame(rows).reset_index(drop=True), use_container_width=True)


    # -------------------------------------------------
    # 7. FULL ANALYSIS (NEW: scores_combined.csv) + Semantic Visible
    # -------------------------------------------------
    elif step == "7. Analysis & Findings":
        scores = pd.read_csv(ROOT / "evaluation" / "scores_combined.csv")

        # Normalize naming
        if "reasoning_flag" not in scores.columns and "reasoning" in scores.columns:
            scores = scores.rename(columns={"reasoning": "reasoning_flag"})
        if "constraints_flag" not in scores.columns and "constraints" in scores.columns:
            scores = scores.rename(columns={"constraints": "constraints_flag"})

        if "reasoning_flag" not in scores.columns:
            scores["reasoning_flag"] = 0
        if "constraints_flag" not in scores.columns:
            scores["constraints_flag"] = 0
        if "grounding" not in scores.columns:
            scores["grounding"] = "OFF"
        if "job_category" not in scores.columns:
            scores["job_category"] = "unknown"

        # Robust judge parser (accepts ":" or "=")
        def parse_scores(text):
            t = str(text).lower()
            pairs = re.findall(
                r"(relevance|completeness|reasoning|alignment)\s*[:=]\s*([0-9])",
                t
            )
            d = {k: int(v) for k, v in pairs}
            for k in ["relevance", "completeness", "reasoning", "alignment"]:
                d.setdefault(k, 0)
            return d

        # Parse judge outputs -> numeric cols
        if "judge_raw_llama" in scores.columns:
            parsed_llama = scores["judge_raw_llama"].apply(parse_scores).apply(pd.Series).add_prefix("llama_")
        else:
            parsed_llama = pd.DataFrame(
                {"llama_relevance": 0, "llama_completeness": 0, "llama_reasoning": 0, "llama_alignment": 0},
                index=scores.index
            )

        if "judge_raw_mistral" in scores.columns:
            parsed_mistral = scores["judge_raw_mistral"].apply(parse_scores).apply(pd.Series).add_prefix("mistral_")
        else:
            parsed_mistral = pd.DataFrame(
                {"mistral_relevance": 0, "mistral_completeness": 0, "mistral_reasoning": 0, "mistral_alignment": 0},
                index=scores.index
            )

        scores = pd.concat([scores, parsed_llama, parsed_mistral], axis=1)

        # Quality scores
        scores["quality_llama"] = scores[["llama_relevance", "llama_completeness", "llama_reasoning", "llama_alignment"]].mean(axis=1)
        scores["quality_mistral"] = scores[["mistral_relevance", "mistral_completeness", "mistral_reasoning", "mistral_alignment"]].mean(axis=1)
        scores["avg_quality"] = scores[["quality_llama", "quality_mistral"]].mean(axis=1)

        # Judge agreement
        corr = scores["quality_llama"].corr(scores["quality_mistral"])
        st.metric("Judge Agreement (Pearson r)", f"{corr:.3f}")

        # =========================================================
        # Grounding Metrics Overview (Semantic is visible here)
        # =========================================================
        st.subheader("📌 Grounding Metrics Overview (Mean by Grounding)")

        metric_cols = ["skill_coverage", "tfidf_similarity", "semantic_similarity", "length"]
        existing_metrics = [c for c in metric_cols if c in scores.columns]

        if existing_metrics:
            st.dataframe(
                scores.groupby("grounding", as_index=False)[existing_metrics].mean(),
                use_container_width=True
            )
        else:
            st.info("No grounding metric columns found in scores_combined.csv")

        # Semantic chart (if available)
        if "semantic_similarity" in scores.columns:
            st.subheader("🧠 Semantic Similarity (SBERT) by Grounding")
            sem_chart = alt.Chart(
                scores.groupby("grounding", as_index=False)["semantic_similarity"].mean()
            ).mark_bar().encode(
                x="grounding:N",
                y="semantic_similarity:Q",
                tooltip=["grounding", "semantic_similarity"]
            ).properties(title="Average SBERT Semantic Similarity")
            st.altair_chart(sem_chart, use_container_width=True)

        # =========================================================
        # Best prompt per job category
        # =========================================================
        st.subheader("🏆 Best Prompt per Job Category (Combined Judges)")

        best_job = (
            scores.groupby(["job_category", "grounding", "reasoning_flag", "constraints_flag"], as_index=False)[
                ["quality_llama", "quality_mistral", "avg_quality"]
            ]
            .mean()
            .sort_values("avg_quality", ascending=False)
        )

        st.dataframe(
            best_job.groupby("job_category", as_index=False).head(1).reset_index(drop=True),
            use_container_width=True
        )

        # =========================================================
        # Best prompt overall
        # =========================================================
        st.subheader("🥇 Best Prompt Overall (Combined Judges)")

        best_overall = (
            scores.groupby(["grounding", "reasoning_flag", "constraints_flag"], as_index=False)[
                ["quality_llama", "quality_mistral", "avg_quality"]
            ]
            .mean()
            .sort_values("avg_quality", ascending=False)
        )

        st.dataframe(best_overall.head(10).reset_index(drop=True), use_container_width=True)

        # =========================================================
        # Component effects tables
        # =========================================================
        st.subheader("🧩 Component Effects (Mean Quality)")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Grounding**")
            st.dataframe(
                scores.groupby("grounding", as_index=False)[["quality_llama", "quality_mistral", "avg_quality"]].mean(),
                use_container_width=True
            )

        with col2:
            st.markdown("**Reasoning**")
            st.dataframe(
                scores.groupby("reasoning_flag", as_index=False)[["quality_llama", "quality_mistral", "avg_quality"]].mean(),
                use_container_width=True
            )

        with col3:
            st.markdown("**Constraints**")
            st.dataframe(
                scores.groupby("constraints_flag", as_index=False)[["quality_llama", "quality_mistral", "avg_quality"]].mean(),
                use_container_width=True
            )

        # =========================================================
        # Component impact charts (Altair)
        # =========================================================
        st.subheader("📊 Component Impact on Combined Quality")

        grounding_chart = alt.Chart(
            scores.groupby("grounding", as_index=False)["avg_quality"].mean()
        ).mark_bar().encode(
            x="grounding:N",
            y="avg_quality:Q",
            tooltip=["grounding", "avg_quality"]
        ).properties(title="Effect of Grounding")

        reasoning_chart = alt.Chart(
            scores.groupby("reasoning_flag", as_index=False)["avg_quality"].mean()
        ).mark_bar().encode(
            x="reasoning_flag:N",
            y="avg_quality:Q",
            tooltip=["reasoning_flag", "avg_quality"]
        ).properties(title="Effect of Reasoning")

        constraints_chart = alt.Chart(
            scores.groupby("constraints_flag", as_index=False)["avg_quality"].mean()
        ).mark_bar().encode(
            x="constraints_flag:N",
            y="avg_quality:Q",
            tooltip=["constraints_flag", "avg_quality"]
        ).properties(title="Effect of Constraints")

        st.altair_chart(grounding_chart, use_container_width=True)
        st.altair_chart(reasoning_chart, use_container_width=True)
        st.altair_chart(constraints_chart, use_container_width=True)

        # =========================================================
        # Largest judge disagreements
        # =========================================================
        st.subheader("⚖️ Largest Judge Disagreements")

        scores["judge_gap"] = scores["quality_llama"] - scores["quality_mistral"]
        scores["abs_gap"] = scores["judge_gap"].abs()

        disagree_df = (
            scores.sort_values("abs_gap", ascending=False)[[
                "job_category", "grounding", "reasoning_flag", "constraints_flag",
                "quality_llama", "quality_mistral", "judge_gap",
                "tfidf_similarity" if "tfidf_similarity" in scores.columns else "avg_quality"
            ]]
            .head(10)
            .reset_index(drop=True)
        )

        st.dataframe(disagree_df, use_container_width=True)

        # =========================================================
        # Judge agreement scatter
        # =========================================================
        st.subheader("📈 Judge Agreement Scatter")

        scatter = alt.Chart(scores).mark_circle(size=60).encode(
            x="quality_llama:Q",
            y="quality_mistral:Q",
            tooltip=["job_category", "grounding", "reasoning_flag", "constraints_flag", "avg_quality"]
        ).properties(title="Agreement Between LLaMA and Mistral Judges")

        st.altair_chart(scatter, use_container_width=True)

        # =========================================================
        # Global prompt ranking chart
        # =========================================================
        st.subheader("🏅 Global Prompt Ranking (Top Configurations)")

        ranking = best_overall.copy()
        ranking["config"] = (
            "G=" + ranking["grounding"].astype(str) +
            " | R=" + ranking["reasoning_flag"].astype(str) +
            " | C=" + ranking["constraints_flag"].astype(str)
        )

        rank_chart = alt.Chart(ranking.head(10)).mark_bar().encode(
            x="avg_quality:Q",
            y=alt.Y("config:N", sort="-x"),
            tooltip=["avg_quality", "quality_llama", "quality_mistral", "config"]
        ).properties(title="Top Prompt Configurations Overall (Combined Judges)")

        st.altair_chart(rank_chart, use_container_width=True)

        # Debug view
        with st.expander("Show raw scores_combined.csv (debug)"):
            st.dataframe(scores.head(200), use_container_width=True)