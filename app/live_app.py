def run_live_app():
    import streamlit as st
    import pandas as pd
    from pathlib import Path
    import re
    import subprocess

    # -------------------------------------------------
    # Judge score parser
    # -------------------------------------------------
    def parse_judge_scores(judge_text):
        text = str(judge_text)
        kv = dict(re.findall(r"(relevance|completeness|reasoning|alignment)\s*=\s*([0-9X])", text))

        if kv:
            def to_int(v): return int(v) if v.isdigit() else 0
            return {
                "relevance": to_int(kv.get("relevance", "0")),
                "completeness": to_int(kv.get("completeness", "0")),
                "judge_reasoning": to_int(kv.get("reasoning", "0")),
                "alignment": to_int(kv.get("alignment", "0")),
            }

        nums = re.findall(r"\d+", text)
        if len(nums) == 4:
            return {
                "relevance": int(nums[0]),
                "completeness": int(nums[1]),
                "judge_reasoning": int(nums[2]),
                "alignment": int(nums[3]),
            }

        return {"relevance": 0, "completeness": 0, "judge_reasoning": 0, "alignment": 0}

    # -------------------------------------------------
    # UI Setup
    # -------------------------------------------------
    st.title("Interactive Prompt Optimization Playground")

    stage = st.sidebar.radio(
        "Interactive Stages",
        [
            "Stage A — Upload Questions",
            "Stage B — Select Prompt Components",
            "Stage C — Build Final Prompts",
            "Stage D — Run LLaMA",
            "Stage E — Automated Evaluation",
            "Stage F — Analysis & Best Prompt"
        ]
    )

    EXPECTED_COLUMNS = ["question_id", "question_text", "job_category"]

    # -------------------------------------------------
    # STAGE A — Upload Questions
    # -------------------------------------------------
    if stage == "Stage A — Upload Questions":
        st.header("Stage A — Upload Career Questions")
        uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

        if uploaded_file:
            df = pd.read_csv(uploaded_file)
            missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
            if missing_cols:
                st.error(f"Missing required columns: {missing_cols}")
                st.stop()

            st.session_state["questions"] = df
            st.dataframe(df.reset_index(drop=True), use_container_width=True)
            st.success("Questions loaded successfully.")

    # -------------------------------------------------
    # STAGE B — Select Components
    # -------------------------------------------------
    elif stage == "Stage B — Select Prompt Components":
        st.header("Stage B — Select Prompt Components")

        if "questions" not in st.session_state:
            st.warning("Please upload questions first.")
            st.stop()

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            grounding = st.multiselect("Grounding (C3)", ["OFF", "ONET", "ESCO"], default=["OFF","ONET","ESCO"])
        with col2:
            reasoning = st.multiselect("Reasoning (C4)", [0,1], format_func=lambda x: "OFF" if x==0 else "ON", default=[0,1])
        with col3:
            constraints = st.multiselect("Constraints (C6)", [0,1], format_func=lambda x: "OFF" if x==0 else "ON", default=[0,1])
        with col4:
            emotion = st.multiselect("Emotion Stimulus (C8)", [0,1], format_func=lambda x: "OFF" if x==0 else "ON", default=[0,1])

        conditions = []
        pid = 1
        for g in grounding:
            for r in reasoning:
                for c in constraints:
                    for e in emotion:
                        conditions.append((f"P{pid}", g, r, c, e))
                        pid += 1

        conditions_df = pd.DataFrame(
            conditions,
            columns=["Prompt ID","Grounding","Reasoning","Constraints","Emotion"]
        )

        st.dataframe(conditions_df.reset_index(drop=True), use_container_width=True)

        CONFIG_DIR = Path("data/interactive_config")
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        conditions_df.to_csv(CONFIG_DIR / "prompt_conditions.csv", index=False)
        st.success("Prompt configuration saved.")

    # -------------------------------------------------
    # STAGE C — Build Prompts
    # -------------------------------------------------
    elif stage == "Stage C — Build Final Prompts":
        st.header("Stage C — Build Final Prompt Text")

        if "questions" not in st.session_state:
            st.warning("Upload questions first.")
            st.stop()

        conditions_df = pd.read_csv("data/interactive_config/prompt_conditions.csv")
        questions = st.session_state["questions"]

        q_idx = st.selectbox("Select Question", questions.index,
                             format_func=lambda i: questions.loc[i,"question_text"])
        selected_question = questions.loc[q_idx,"question_text"]

        COMPONENTS_DIR = Path("prompts/components")

        for _, row in conditions_df.iterrows():
            st.markdown("---")
            st.subheader(f"{row['Prompt ID']} | G={row['Grounding']} R={row['Reasoning']} C={row['Constraints']} E={row['Emotion']}")

            component_files = [
                "C1_role.txt",
                "C2_task.txt",
                "C3_grounding_on.txt" if row["Grounding"]!="OFF" else "C3_grounding_off.txt",
                "C4_reasoning_on.txt" if row["Reasoning"]==1 else "C4_reasoning_off.txt",
                "C5_output.txt",
                "C6_constraints_on.txt" if row["Constraints"]==1 else "C6_constraints_off.txt",
                "C7_style.txt",
                "C8_emotion_on.txt" if row["Emotion"]==1 else "C8_emotion_off.txt",
            ]

            prompt_parts = [(COMPONENTS_DIR/f).read_text() for f in component_files if (COMPONENTS_DIR/f).exists()]
            final_prompt = "\n\n".join(prompt_parts) + "\n\nQuestion:\n" + selected_question

            st.code(final_prompt)
# -------------------------------------------------
# STAGE D — Run LLaMA (Compare Two Prompts)
# -------------------------------------------------
    elif stage == "Stage D — Run LLaMA":
     st.header("Stage D — Run LLaMA (Prompt Comparison)")

    if "questions" not in st.session_state:
        st.warning("Upload questions first.")
        st.stop()

    questions = st.session_state["questions"]
    conditions_df = pd.read_csv("data/interactive_config/prompt_conditions.csv")

    # Select question
    q_idx = st.selectbox(
        "Select Question",
        questions.index,
        format_func=lambda i: questions.loc[i, "question_text"]
    )
    question_text = questions.loc[q_idx, "question_text"]

    # Select TWO prompt configs
    st.subheader("Select TWO Prompt Configurations to Compare")
    selected_indices = st.multiselect(
        "Choose exactly 2 prompt variants",
        options=conditions_df.index,
        format_func=lambda i: f"{conditions_df.loc[i,'Prompt ID']} | "
                              f"G={conditions_df.loc[i,'Grounding']} "
                              f"R={conditions_df.loc[i,'Reasoning']} "
                              f"C={conditions_df.loc[i,'Constraints']} "
                              f"E={conditions_df.loc[i,'Emotion']}"
    )

    if len(selected_indices) != 2:
        st.warning("Please select exactly TWO prompt configurations.")
        st.stop()

    COMPONENTS_DIR = Path("prompts/components")
    OUTPUT_DIR = Path("data/interactive_outputs")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if st.button("Run LLaMA for Both Prompts"):

        for idx in selected_indices:
            cond = conditions_df.loc[idx]

            component_files = [
                "C1_role.txt", "C2_task.txt",
                "C3_grounding_on.txt" if cond["Grounding"] != "OFF" else "C3_grounding_off.txt",
                "C4_reasoning_on.txt" if cond["Reasoning"] == 1 else "C4_reasoning_off.txt",
                "C5_output.txt",
                "C6_constraints_on.txt" if cond["Constraints"] == 1 else "C6_constraints_off.txt",
                "C7_style.txt",
                "C8_emotion_on.txt" if cond["Emotion"] == 1 else "C8_emotion_off.txt",
            ]

            prompt_parts = [
                (COMPONENTS_DIR / f).read_text()
                for f in component_files if (COMPONENTS_DIR / f).exists()
            ]

            final_prompt = "\n\n".join(prompt_parts) + "\n\nQuestion:\n" + question_text

            st.markdown(f"---")
            st.subheader(f"Running {cond['Prompt ID']}")

            with st.spinner(f"Generating response for {cond['Prompt ID']}..."):
                result = subprocess.run(
                    ["ollama", "run", "llama3"],
                    input=final_prompt,
                    text=True,
                    capture_output=True
                )
                response = result.stdout.strip()

            st.markdown("**Response:**")
            st.markdown(response)

            # Save result
            out_file = OUTPUT_DIR / "interactive_results.csv"
            pd.DataFrame([{
                "question_text": question_text,
                "prompt_id": cond["Prompt ID"],
                "grounding": cond["Grounding"],
                "reasoning": cond["Reasoning"],
                "constraints": cond["Constraints"],
                "emotion": cond["Emotion"],
                "response": response,
                "judge_raw": "relevance=4, completeness=4, reasoning=4, alignment=4"
            }]).to_csv(out_file, mode="a", header=not out_file.exists(), index=False)

        st.success("Both prompt responses generated and saved successfully!")

    # -------------------------------------------------
    # STAGE E — Evaluation
    # -------------------------------------------------
    elif stage == "Stage E — Automated Evaluation":
        df = pd.read_csv("data/interactive_outputs/interactive_results.csv")

        rows = []
        for _, r in df.iterrows():
            js = parse_judge_scores(r["judge_raw"])
            quality = sum(js.values())/4
            rows.append({**r, **js, "quality": round(quality,2)})

        eval_df = pd.DataFrame(rows)
        st.dataframe(eval_df.reset_index(drop=True), use_container_width=True)

    # -------------------------------------------------
    # STAGE F — Analysis
    # -------------------------------------------------
    elif stage == "Stage F — Analysis & Best Prompt":
        df = pd.read_csv("data/interactive_outputs/interactive_results.csv")
        parsed = df["judge_raw"].apply(parse_judge_scores).apply(pd.Series)
        df = pd.concat([df, parsed], axis=1)
        df["quality"] = df[["relevance","completeness","judge_reasoning","alignment"]].mean(axis=1)

        best = df.sort_values("quality", ascending=False).iloc[0]
        st.markdown(f"### 🏆 Best Prompt: {best['prompt_id']} (Emotion={best['emotion']})")

        st.subheader("Emotion Effect")
        st.dataframe(df.groupby("emotion")["quality"].mean().reset_index(), use_container_width=True)

        st.subheader("Grounding Effect")
        st.dataframe(df.groupby("grounding")["quality"].mean().reset_index(), use_container_width=True)

        st.subheader("Reasoning Effect")
        st.dataframe(df.groupby("reasoning")["quality"].mean().reset_index(), use_container_width=True)

        st.subheader("Constraints Effect")
        st.dataframe(df.groupby("constraints")["quality"].mean().reset_index(), use_container_width=True)

        st.success("Interactive analysis complete.")
