def run_static_app():
    import streamlit as st
    import pandas as pd
    import re
    from pathlib import Path
    import altair as alt
    from typing import Dict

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

    # =========================================================
    # Unified score settings (ALL components computed on 1–5 internally)
    # UI will NOT show "1–5" in labels (professional).
    # =========================================================
    # Judge Average = mean of (LLaMA judge score, Mistral judge score) when both exist.
    # Each judge score = mean of 4 rubric dimensions: relevance/completeness/reasoning/alignment.
    WEIGHTS: Dict[str, float] = {
        "Judge Average": 0.45,
        "Semantic Similarity": 0.20,
        "TF-IDF Similarity": 0.15,
        "Skill Coverage": 0.15,
        "Length Score": 0.05,
    }

    # -------------------------------------------------
    # Helpers
    # -------------------------------------------------
    def clamp(x: float, lo: float, hi: float) -> float:
        try:
            v = float(x)
        except Exception:
            return lo
        return max(lo, min(hi, v))

    def metric_0to1_to_score(x) -> float:
        """
        For metrics that are naturally 0–1 (skill_coverage / tfidf / semantic):
          score = 1 + 4*x   -> maps 0->1 and 1->5
        """
        try:
            v = float(x)
        except Exception:
            v = 0.0
        v = clamp(v, 0.0, 1.0)
        return 1.0 + 4.0 * v

    def robust_length_to_score(length_series: pd.Series, low_q: float = 0.05, high_q: float = 0.95) -> pd.Series:
        """
        Robustly scale length to [1,5] using 5th/95th percentiles.
        This avoids extreme outliers dominating.
        """
        s = pd.to_numeric(length_series, errors="coerce")
        lo = s.quantile(low_q)
        hi = s.quantile(high_q)

        # degenerate fallback
        if pd.isna(lo) or pd.isna(hi) or hi <= lo:
            out = s.copy()
            out[:] = 3.0
            out[s.isna()] = 1.0
            return out

        norm01 = (s - lo) / (hi - lo)
        norm01 = norm01.clip(0, 1).fillna(0.0)
        return 1.0 + 4.0 * norm01

    # -------------------------------------------------
    # Judge parsing (accept ":" or "="; outputs score on 1–5 internally)
    # -------------------------------------------------
    SCORE_KEYS = ("relevance", "completeness", "reasoning", "alignment")

    def parse_judge_scores_any(judge_text: str):
        text = str(judge_text).lower()
        pairs = re.findall(r"(relevance|completeness|reasoning|alignment)\s*[:=]\s*([0-9])", text)
        d = {k: int(v) for k, v in pairs}
        for k in SCORE_KEYS:
            d.setdefault(k, 0)
        return d

    def judge_score(raw_text: str) -> float:
        """
        Returns ONE judge score by averaging the 4 rubric dimensions.
        If parsing fails, returns 1.0.
        """
        d = parse_judge_scores_any(raw_text)
        vals = []
        for k in SCORE_KEYS:
            v = d.get(k, 0)
            try:
                v = int(v)
            except Exception:
                v = 0
            if 1 <= v <= 5:
                vals.append(v)
        if not vals:
            return 1.0
        return float(sum(vals) / len(vals))

    def attach_unified_score(scores: pd.DataFrame) -> pd.DataFrame:
        """
        Adds:
          - Judge LLaMA
          - Judge Mistral
          - Judge Average
          - Semantic Similarity
          - TF-IDF Similarity
          - Skill Coverage
          - Length Score
          - Overall Score (weighted average on same internal 1–5 scale)
        """
        # ---- Judges ----
        if "judge_raw_llama" in scores.columns:
            scores["Judge LLaMA"] = scores["judge_raw_llama"].apply(judge_score)
        else:
            scores["Judge LLaMA"] = 1.0

        if "judge_raw_mistral" in scores.columns:
            scores["Judge Mistral"] = scores["judge_raw_mistral"].apply(judge_score)
        else:
            scores["Judge Mistral"] = 1.0

        # Judge Average (don’t punish if one missing)
        has_llama = scores["Judge LLaMA"].notna()
        has_mistral = scores["Judge Mistral"].notna()
        both = has_llama & has_mistral

        scores["Judge Average"] = scores[["Judge LLaMA", "Judge Mistral"]].mean(axis=1)
        scores.loc[~both, "Judge Average"] = scores.loc[~both, ["Judge LLaMA", "Judge Mistral"]].max(axis=1)

        # ---- Metrics: 0–1 -> Score ----
        if "semantic_similarity" in scores.columns:
            scores["Semantic Similarity"] = scores["semantic_similarity"].apply(metric_0to1_to_score)
        else:
            scores["Semantic Similarity"] = 1.0

        if "tfidf_similarity" in scores.columns:
            scores["TF-IDF Similarity"] = scores["tfidf_similarity"].apply(metric_0to1_to_score)
        else:
            scores["TF-IDF Similarity"] = 1.0

        if "skill_coverage" in scores.columns:
            scores["Skill Coverage"] = scores["skill_coverage"].apply(metric_0to1_to_score)
        else:
            scores["Skill Coverage"] = 1.0

        # ---- Length: robust score ----
        if "length" in scores.columns:
            scores["Length Score"] = robust_length_to_score(scores["length"])
        else:
            scores["Length Score"] = 3.0

        # ---- Overall Score: weighted average ----
        components = list(WEIGHTS.keys())
        total_w = float(sum(WEIGHTS.values())) if WEIGHTS else 0.0
        if total_w <= 0:
            scores["Overall Score"] = 1.0
            return scores

        # Ensure numeric + clamp components to 1–5
        for c in components:
            scores[c] = pd.to_numeric(scores[c], errors="coerce").fillna(1.0).clip(1.0, 5.0)

        overall = 0.0
        for c, w in WEIGHTS.items():
            overall += (w / total_w) * scores[c]

        scores["Overall Score"] = overall.clip(1.0, 5.0)
        return scores

    # -------------------------------------------------
    # Header + Sidebar
    # -------------------------------------------------
    st.header("Static Research Pipeline")

    with st.sidebar:
        step = st.radio("Project Flow", [
            "1. Career Questions",
            "2. Prompt Components",
            "4. What Goes Into the LLM",
            "5. LLM Output",
            "6. Automated Evaluation",
            "7. Analysis & Findings",
        ])
        # ✅ REMOVED: judge_view filter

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
        show_component("C5 Output", "C5_output.txt")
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
    # 6. Automated Evaluation (show ALL evaluation scores first, then overall)
    # -------------------------------------------------
    elif step == "6. Automated Evaluation":
        scores = pd.read_csv(ROOT / "evaluation/scores_combined.csv")
        scores = attach_unified_score(scores)

        questions = pd.read_csv(ROOT / "data/questions/dev_questions.csv")
        q_map = dict(zip(questions.question_id, questions.question_text))
        qid = st.selectbox(
            "Select question",
            questions.question_id,
            format_func=lambda q: f"{q}: {q_map[q]}"
        )

        q_data = scores[scores.question_id == qid].copy()

        # ✅ 1) Show ALL evaluation scores (breakdown) first
        st.subheader("All Evaluation Metric Scores ")
        breakdown_rows = []
        for pid, g, r, c in conditions:
            m = q_data[
                (q_data.grounding == g) &
                (q_data.reasoning == r) &
                (q_data.constraints == c)
            ]
            if not m.empty:
                r0 = m.iloc[0]
                breakdown_rows.append({
                    "Prompt": pid,
                    "Grounding": g,
                    "Reasoning": r,
                    "Constraints": c,
                    "Judge Average": round(float(r0.get("Judge Average", 1.0)), 3),
                    "Semantic Similarity": round(float(r0.get("Semantic Similarity", 1.0)), 3),
                    "TF-IDF Similarity": round(float(r0.get("TF-IDF Similarity", 1.0)), 3),
                    "Skill Coverage": round(float(r0.get("Skill Coverage", 1.0)), 3),
                    "Length Score": round(float(r0.get("Length Score", 3.0)), 3),
                })

        st.dataframe(pd.DataFrame(breakdown_rows).reset_index(drop=True), use_container_width=True)

        # ✅ 2) Then show Overall Score
        st.subheader("Overall Score of evaluation")
        overall_rows = []
        for pid, g, r, c in conditions:
            m = q_data[
                (q_data.grounding == g) &
                (q_data.reasoning == r) &
                (q_data.constraints == c)
            ]
            if not m.empty:
                r0 = m.iloc[0]
                overall_rows.append({
                    "Prompt": pid,
                    "Grounding": g,
                    "Reasoning": r,
                    "Constraints": c,
                    "Overall Score": round(float(r0.get("Overall Score", 1.0)), 3),
                })

        overall_df = pd.DataFrame(overall_rows).sort_values("Overall Score", ascending=False).reset_index(drop=True)
        st.dataframe(overall_df, use_container_width=True)


    # -------------------------------------------------
    # 7. Analysis & Findings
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

        scores = attach_unified_score(scores)

    
        # Best prompt per job category
        st.subheader("Best Prompt per Job Category")
        best_job = (
            scores.groupby(["job_category", "grounding", "reasoning_flag", "constraints_flag"], as_index=False)[
                ["Overall Score"]
            ]
            .mean()
            .sort_values("Overall Score", ascending=False)
        )
        st.dataframe(
            best_job.groupby("job_category", as_index=False).head(1).reset_index(drop=True),
            use_container_width=True
        )

        # Best prompt overall (✅ show ALL, not top-10)
        st.subheader("Best Prompt Overall Per Components")
        best_overall = (
            scores.groupby(["grounding", "reasoning_flag", "constraints_flag"], as_index=False)[
                ["Overall Score"]
            ]
            .mean()
            .sort_values("Overall Score", ascending=False)
        )
        st.dataframe(best_overall.reset_index(drop=True), use_container_width=True)

        # Component impact charts (Overall Score)
        st.subheader("Component Impact")

        grounding_chart = alt.Chart(
            scores.groupby("grounding", as_index=False)["Overall Score"].mean()
        ).mark_bar().encode(
            x="grounding:N",
            y="Overall Score:Q",
            tooltip=["grounding", "Overall Score"]
        ).properties(title="Effect of Grounding")

        reasoning_chart = alt.Chart(
            scores.groupby("reasoning_flag", as_index=False)["Overall Score"].mean()
        ).mark_bar().encode(
            x="reasoning_flag:N",
            y="Overall Score:Q",
            tooltip=["reasoning_flag", "Overall Score"]
        ).properties(title="Effect of Reasoning")

        constraints_chart = alt.Chart(
            scores.groupby("constraints_flag", as_index=False)["Overall Score"].mean()
        ).mark_bar().encode(
            x="constraints_flag:N",
            y="Overall Score:Q",
            tooltip=["constraints_flag", "Overall Score"]
        ).properties(title="Effect of Constraints")

        st.altair_chart(grounding_chart, use_container_width=True)
        st.altair_chart(reasoning_chart, use_container_width=True)
        st.altair_chart(constraints_chart, use_container_width=True)
        st.subheader("Judge Agreement Overview")
        st.caption("How similarly the two judges scored each response. Large gaps indicate disagreement.")

        # Create a per-row gap (absolute difference)
        scores["Judge Gap"] = (scores["Judge LLaMA"] - scores["Judge Mistral"]).abs()

        # A quick summary metric (still useful)
        corr = scores["Judge LLaMA"].corr(scores["Judge Mistral"])
        if pd.isna(corr):
            corr = 0.0
        st.metric("Judge Agreement (Pearson r)", f"{corr:.3f}")

        # ---- 1) Most disagreement table (easy to read) ----
        st.markdown("### Biggest Disagreements")
        disagree_tbl = (
            scores[[
                "question_id",
                "job_category",
                "grounding",
                "reasoning_flag",
                "constraints_flag",
                "Judge LLaMA",
                "Judge Mistral",
                "Judge Gap",
                "Overall Score",
            ]]
            .sort_values("Judge Gap", ascending=False)
            .reset_index(drop=True)
        )
        st.dataframe(disagree_tbl, use_container_width=True)

        st.subheader("Judge Agreement Scatter")

        # Create agreement score (smaller gap = better agreement)
        scores["Judge Gap"] = (scores["Judge LLaMA"] - scores["Judge Mistral"]).abs()

        scatter = alt.Chart(scores).mark_circle(size=90).encode(
            x=alt.X("Judge LLaMA:Q", scale=alt.Scale(domain=[1,5])),
            y=alt.Y("Judge Mistral:Q", scale=alt.Scale(domain=[1,5])),

            # COLOR BY AGREEMENT
            color=alt.Color(
                "Judge Gap:Q",
                scale=alt.Scale(
                    domain=[0, 2],   # 0 = perfect agreement
                    range=["#015301", "#ffcc00", "#ac1100"]  # green → yellow → red
                ),
                title="Judge Disagreement"
            ),

            tooltip=[
                "job_category",
                "grounding",
                "reasoning_flag",
                "constraints_flag",
                "Judge LLaMA",
                "Judge Mistral",
                "Judge Gap",
                "Overall Score"
            ]
        ).properties(
            title="Agreement Between LLaMA and Mistral Judges"
        )

        st.altair_chart(scatter, use_container_width=True)

        # Global ranking (✅ show ALL, not top-10)
        st.subheader("Global Prompt Ranking")
        ranking = best_overall.copy()
        ranking["config"] = (
            "G=" + ranking["grounding"].astype(str) +
            " | R=" + ranking["reasoning_flag"].astype(str) +
            " | C=" + ranking["constraints_flag"].astype(str)
        )

        rank_chart = alt.Chart(ranking).mark_bar().encode(
            x="Overall Score:Q",
            y=alt.Y("config:N", sort="-x"),
            tooltip=["Overall Score", "config"]
        ).properties(title="Prompt Configurations Overall")

        st.altair_chart(rank_chart, use_container_width=True)

        with st.expander("Show raw scores_combined.csv (debug)"):
            st.dataframe(scores.head(200), use_container_width=True)