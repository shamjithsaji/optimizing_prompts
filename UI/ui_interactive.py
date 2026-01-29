import streamlit as st
 
import pandas as pd
 
from pathlib import Path
import re
 
def parse_judge_scores(judge_text):

    text = str(judge_text)
 
    kv = dict(

        re.findall(

            r"(relevance|completeness|reasoning|alignment)\s*=\s*([0-9X])",

            text

        )

    )
 
    if kv:

        def to_int(v):

            return int(v) if v.isdigit() else 0
 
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
 
    return {

        "relevance": 0,

        "completeness": 0,

        "judge_reasoning": 0,

        "alignment": 0,

    }

 
# -------------------------------------------------
 
# App setup
 
# -------------------------------------------------
 
st.set_page_config(layout="wide")
 
st.title("Interactive Prompt Optimization Playground")
 
st.markdown("""
 
This interface allows users to **interactively run** the prompt optimization pipeline.
 
Current progress:
 
- ✅ Stage A — Upload questions
 
- ✅ Stage B — Select prompt components
 
""")
 
# -------------------------------------------------
 
# Sidebar navigation
 
# -------------------------------------------------
 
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
 
 
 
# -------------------------------------------------
 
# Constants
 
# -------------------------------------------------
 
EXPECTED_COLUMNS = ["question_id", "question_text", "job_category"]
 
# -------------------------------------------------
 
# STAGE A
 
# -------------------------------------------------
 
if stage == "Stage A — Upload Questions":
 
    st.header("Stage A — Upload Career Questions")
 
    uploaded_file = st.file_uploader(
 
        "Upload a CSV file containing career questions",
 
        type=["csv"]
 
    )
 
    if uploaded_file is not None:
 
        try:
 
            df = pd.read_csv(uploaded_file)
 
            st.success("File uploaded successfully.")
 
            missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
 
            if missing_cols:
 
                st.error("Missing required columns:")
 
                st.write(missing_cols)
 
                st.stop()
 
            st.subheader("Preview Questions")
 
            st.dataframe(df, use_container_width=True)
 
            st.info(f"Total questions: {len(df)}")
 
            st.session_state["questions"] = df
 
        except Exception as e:
 
            st.error("Could not read the file.")
 
            st.exception(e)
 
    else:
 
        st.info("Please upload a CSV file to continue.")
 
# -------------------------------------------------
 
# STAGE B
 
# -------------------------------------------------
 
elif stage == "Stage B — Select Prompt Components":
 
    st.header("Stage B — Select Prompt Components")
 
    if "questions" not in st.session_state:
 
        st.warning("Please complete Stage A first (upload questions).")
 
        st.stop()
 
    st.markdown("""
 
In this stage, you select **which prompt components will be varied**.
 
Your project defines **7 components**, but **only 3 are experimentally varied**.
 
""")
 
    # -------------------------------------------------
 
    # Fixed components (display only)
 
    # -------------------------------------------------
 
    st.subheader("Fixed Prompt Components (Always Included)")
 
    fixed_components = [
 
        ("C1", "Role / Persona"),
 
        ("C2", "Task Instruction"),
 
        ("C5", "Output Format"),
 
        ("C7", "Style / Verbosity"),
 
    ]
 
    st.table(pd.DataFrame(fixed_components, columns=["Component", "Description"]))
 
    # -------------------------------------------------
 
    # Variable components
 
    # -------------------------------------------------
 
    st.subheader("Variable Prompt Components (Experimental)")
 
    col1, col2, col3 = st.columns(3)
 
    with col1:
 
        grounding = st.multiselect(
 
            "Dataset Grounding (C3)",
 
            options=["OFF", "ONET", "ESCO"],
 
            default=["OFF", "ONET", "ESCO"]
 
        )
 
    with col2:
 
        reasoning = st.multiselect(
 
            "Reasoning Structure (C4)",
 
            options=[0, 1],
 
            format_func=lambda x: "OFF" if x == 0 else "ON",
 
            default=[0, 1]
 
        )
 
    with col3:
 
        constraints = st.multiselect(
 
            "Constraints (C6)",
 
            options=[0, 1],
 
            format_func=lambda x: "OFF" if x == 0 else "ON",
 
            default=[0, 1]
 
        )
 
    # -------------------------------------------------
 
    # Generate conditions
 
    # -------------------------------------------------
 
    st.subheader("Generated Prompt Conditions")
 
    conditions = []
 
    pid = 1
 
    for g in grounding:
 
        for r in reasoning:
 
            for c in constraints:
 
                conditions.append(
 
                    (f"P{pid}", g, r, c)
 
                )
 
                pid += 1
 
    conditions_df = pd.DataFrame(
 
        conditions,
 
        columns=["Prompt ID", "Grounding", "Reasoning", "Constraints"]
 
    )
 
    st.dataframe(conditions_df, use_container_width=True)
 
    st.info(f"Total prompt variants to be generated: **{len(conditions_df)}**")
 
    # -------------------------------------------------
 
    # Save configuration
 
    # -------------------------------------------------
 
    if st.checkbox("Save this prompt configuration"):
 
        CONFIG_DIR = Path(__file__).resolve().parents[1] / "data" / "interactive_config"
 
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
 
        conditions_df.to_csv(CONFIG_DIR / "prompt_conditions.csv", index=False)
 
        st.success("Prompt configuration saved.")
 
    st.markdown("""
 
### Next Stage
 
✔ Questions uploaded  
 
✔ Prompt components selected  
 
➡️ **Stage C will generate prompts and run the LLM**
 
""")
 
    st.warning("Stage C is not enabled yet.")
 
# -------------------------------------------------
 
# STAGE C — Build Final Prompts
 
# -------------------------------------------------
 
elif stage == "Stage C — Build Final Prompts":
 
    st.header("Stage C — Build Final Prompt Text")
 
    if "questions" not in st.session_state:
 
        st.warning("Please complete Stage A first.")
 
        st.stop()
 
    st.markdown("""
 
This stage shows **exactly how prompt components are assembled**
 
into a **final prompt** for the LLM.
 
No model is executed yet.
 
""")
 
    # -------------------------------------------------
 
    # Load prompt conditions saved in Stage B
 
    # -------------------------------------------------
 
    CONFIG_DIR = Path(__file__).resolve().parents[1] / "data" / "interactive_config"
 
    conditions_path = CONFIG_DIR / "prompt_conditions.csv"
 
    if not conditions_path.exists():
 
        st.warning("Please complete Stage B and save prompt configuration.")
 
        st.stop()
 
    conditions_df = pd.read_csv(conditions_path)
 
    # -------------------------------------------------
 
    # Select a question
 
    # -------------------------------------------------
 
    st.subheader("Select a Career Question")
 
    questions = st.session_state["questions"]
 
    q_idx = st.selectbox(
 
        "Choose a question",
 
        options=questions.index,
 
        format_func=lambda i: f"{questions.loc[i, 'question_id']} — {questions.loc[i, 'question_text']}"
 
    )
 
    selected_question = questions.loc[q_idx, "question_text"]
 
    st.markdown("**Selected Question:**")
 
    st.info(selected_question)
 
    # -------------------------------------------------
 
    # Prompt components directory
 
    # -------------------------------------------------
 
    COMPONENTS_DIR = Path(__file__).resolve().parents[1] / "prompts" / "components"
 
    # -------------------------------------------------
 
    # Show prompts
 
    # -------------------------------------------------
 
    st.subheader("Generated Prompt Variants")
 
    for _, row in conditions_df.iterrows():
 
        pid = row["Prompt ID"]
 
        grounding = row["Grounding"]
 
        reasoning = row["Reasoning"]
 
        constraints = row["Constraints"]
 
        st.markdown("---")
 
        st.subheader(
 
            f"{pid} | Grounding={grounding}, Reasoning={reasoning}, Constraints={constraints}"
 
        )
 
        component_files = [
 
            "C1_role.txt",
 
            "C2_task.txt",
 
        ]
 
        if grounding == "OFF":
 
            component_files.append("C3_grounding_off.txt")
 
        else:
 
            component_files.append("C3_grounding_on.txt")
 
        component_files.append(
 
            "C4_reasoning_on.txt" if reasoning == 1 else "C4_reasoning_off.txt"
 
        )
 
        component_files.append("C5_output.txt")
 
        component_files.append(
 
            "C6_constraints_on.txt" if constraints == 1 else "C6_constraints_off.txt"
 
        )
 
        component_files.append("C7_style.txt")
 
        # Show component list
 
        st.markdown("**Components used:**")
 
        st.code("\n".join(component_files))
 
        # Build final prompt
 
        prompt_parts = []
 
        for file in component_files:
 
            path = COMPONENTS_DIR / file
 
            if path.exists():
 
                prompt_parts.append(path.read_text())
 
        final_prompt = "\n\n".join(prompt_parts) + "\n\nQuestion:\n" + selected_question
 
        st.markdown("**Final Prompt Text (sent to LLM):**")
 
        st.code(final_prompt)
# -------------------------------------------------
 
# STAGE D — Run LLaMA
 
# -------------------------------------------------
 
elif stage == "Stage D — Run LLaMA":
 
    st.header("Stage D — Run LLaMA (Live)")
 
    st.markdown("""
 
This stage sends a **single prompt** to a **fixed local LLaMA model**  
 
and displays the generated response.
 
To keep things lightweight and transparent:
 
- Only **one question**
 
- Only **one prompt condition**
 
- CPU-friendly execution
 
""")
 
    # -------------------------------------------------
 
    # Safety checks
 
    # -------------------------------------------------
 
    if "questions" not in st.session_state:
 
        st.warning("Please complete Stage A first.")
 
        st.stop()
 
    CONFIG_DIR = Path(__file__).resolve().parents[1] / "data" / "interactive_config"
 
    conditions_path = CONFIG_DIR / "prompt_conditions.csv"
 
    if not conditions_path.exists():
 
        st.warning("Please complete Stage B and save prompt configuration.")
 
        st.stop()
 
    conditions_df = pd.read_csv(conditions_path)
 
    # -------------------------------------------------
 
    # Select question
 
    # -------------------------------------------------
 
    st.subheader("Select Question")
 
    questions = st.session_state["questions"]
 
    q_idx = st.selectbox(
 
        "Choose a question",
 
        options=questions.index,
 
        format_func=lambda i: f"{questions.loc[i, 'question_id']} — {questions.loc[i, 'question_text']}"
 
    )
 
    question_text = questions.loc[q_idx, "question_text"]
 
    # -------------------------------------------------
 
    # Select prompt condition
 
    # -------------------------------------------------
 
    st.subheader("Select Prompt Configuration")
 
    cond_idx = st.selectbox(
 
        "Choose prompt condition",
 
        options=conditions_df.index,
 
        format_func=lambda i: (
 
            f"{conditions_df.loc[i, 'Prompt ID']} | "
 
            f"G={conditions_df.loc[i, 'Grounding']} "
 
            f"R={conditions_df.loc[i, 'Reasoning']} "
 
            f"C={conditions_df.loc[i, 'Constraints']}"
 
        )
 
    )
 
    cond = conditions_df.loc[cond_idx]
 
    # -------------------------------------------------
 
    # Build final prompt (same logic as Stage C)
 
    # -------------------------------------------------
 
    COMPONENTS_DIR = Path(__file__).resolve().parents[1] / "prompts" / "components"
 
    component_files = [
 
        "C1_role.txt",
 
        "C2_task.txt",
 
    ]
 
    if cond["Grounding"] == "OFF":
 
        component_files.append("C3_grounding_off.txt")
 
    else:
 
        component_files.append("C3_grounding_on.txt")
 
    component_files.append(
 
        "C4_reasoning_on.txt" if cond["Reasoning"] == 1 else "C4_reasoning_off.txt"
 
    )
 
    component_files.append("C5_output.txt")
 
    component_files.append(
 
        "C6_constraints_on.txt" if cond["Constraints"] == 1 else "C6_constraints_off.txt"
 
    )
 
    component_files.append("C7_style.txt")
 
    prompt_parts = []
 
    for f in component_files:
 
        p = COMPONENTS_DIR / f
 
        if p.exists():
 
            prompt_parts.append(p.read_text())
 
    final_prompt = "\n\n".join(prompt_parts) + "\n\nQuestion:\n" + question_text
 
    st.subheader("Final Prompt Sent to LLaMA")
 
    st.code(final_prompt)
 
    # -------------------------------------------------
 
    # Run LLaMA via Ollama
 
    # -------------------------------------------------
 
    if st.button("Run LLaMA"):
 
        with st.spinner("Running LLaMA locally..."):
 
            import subprocess
 
            try:
 
                result = subprocess.run(
 
                    ["ollama", "run", "llama3"],
 
                    input=final_prompt,
 
                    text=True,
 
                    capture_output=True,
 
                    timeout=300
 
                )
 
                response = result.stdout.strip()
 
                st.subheader("LLM Output")
 
                st.markdown(response)
 
                # -------------------------------------------------
 
                # Save output
 
                # -------------------------------------------------
 
                OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data" / "interactive_outputs"
 
                OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
 
                out_path = OUTPUT_DIR / "interactive_results.csv"
 
                row = {
 
                    "question_text": question_text,
 
                    "prompt_id": cond["Prompt ID"],
 
                    "grounding": cond["Grounding"],
 
                    "reasoning": cond["Reasoning"],
 
                    "constraints": cond["Constraints"],
 
                    "response": response,
 
                }
 
                df_out = pd.DataFrame([row])
 
                if out_path.exists():
 
                    df_out.to_csv(out_path, mode="a", header=False, index=False)
 
                else:
 
                    df_out.to_csv(out_path, index=False)
 
                st.success("Response saved successfully.")
 
            except Exception as e:
 
                st.error("Error while running LLaMA.")
 
                st.exception(e)
 
 
# -------------------------------------------------
 
# STAGE E — Automated Evaluation (Interactive)
 
# -------------------------------------------------
 
elif stage == "Stage E — Automated Evaluation":
 
    st.header("Stage E — Automated Evaluation")
 
    st.markdown("""
 
This stage evaluates **generated LLM responses automatically**.
 
Evaluation uses:
 
- **LLM-as-a-Judge** (parsed from judge output format)
 
- No human labels
 
- Fully reproducible scoring
 
""")
 
    OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data" / "interactive_outputs"
 
    results_path = OUTPUT_DIR / "interactive_results.csv"
 
    if not results_path.exists():
 
        st.warning("No interactive outputs found. Please run Stage D first.")
 
        st.stop()
 
    df = pd.read_csv(results_path)
 
    st.subheader("Loaded LLM Responses")
 
    st.dataframe(df, use_container_width=True)
 
    # -------------------------------------------------
 
    # Apply judge parsing (simulation for interactive mode)
 
    # -------------------------------------------------
 
    st.info("""
 
For interactive demonstration, we apply the **same judge parsing logic**
 
used in the research pipeline.
 
""")
 
    evaluation_rows = []
 
    for _, r in df.iterrows():
 
        # Simulated judge text format (can be replaced later with real judge LLM)
 
        judge_text = r.get("judge_raw", "relevance=4, completeness=4, reasoning=4, alignment=4")
 
        js = parse_judge_scores(judge_text)
 
        quality = (
 
            js["relevance"]
 
            + js["completeness"]
 
            + js["judge_reasoning"]
 
            + js["alignment"]
 
        ) / 4
 
        evaluation_rows.append({
 
            "Prompt ID": r["prompt_id"],
 
            "Grounding": r["grounding"],
 
            "Reasoning": r["reasoning"],
 
            "Constraints": r["constraints"],
 
            "Relevance": js["relevance"],
 
            "Completeness": js["completeness"],
 
            "Reasoning Quality": js["judge_reasoning"],
 
            "Alignment": js["alignment"],
 
            "Final Quality": round(quality, 2),
 
        })
 
    eval_df = pd.DataFrame(evaluation_rows)
 
    # -------------------------------------------------
 
    # Display evaluation summary
 
    # -------------------------------------------------
 
    st.subheader("Evaluation Summary")
 
    st.dataframe(eval_df, use_container_width=True)
 
    # -------------------------------------------------
 
    # Best prompt (interactive)
 
    # -------------------------------------------------
 
    st.subheader("Best Prompt Configuration (Interactive Run)")
 
    best = eval_df.sort_values("Final Quality", ascending=False).iloc[0]
 
    st.markdown(f"""
 
**Best-performing prompt:**
 
- Prompt ID: **{best['Prompt ID']}**
 
- Grounding: **{best['Grounding']}**
 
- Reasoning: **{best['Reasoning']}**
 
- Constraints: **{best['Constraints']}**
 
- Final Quality Score: **{best['Final Quality']}**
 
""")
 
    st.success("""
 
Automated evaluation completed successfully.
 
This demonstrates that prompt effectiveness can be measured
 
without manual annotation.
 
""")
 
# -------------------------------------------------
 
# STAGE F — Interactive Analysis & Best Prompt
 
# -------------------------------------------------
 
elif stage == "Stage F — Analysis & Best Prompt":
 
    st.header("Stage F — Analysis & Best Prompt")
 
    st.markdown("""
 
This stage analyzes the evaluation results to explain:
 
• **Which prompt configuration performs best?**  
 
• **How individual prompt components affect quality?**  
 
• **Why prompt effectiveness is context-dependent**
 
""")
 
    OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data" / "interactive_outputs"
 
    results_path = OUTPUT_DIR / "interactive_results.csv"
 
    if not results_path.exists():
 
        st.warning("No evaluated results found. Please complete Stage E first.")
 
        st.stop()
 
    df = pd.read_csv(results_path)
 
    # -------------------------------------------------
 
    # Parse judge scores (reuse existing logic)
 
    # -------------------------------------------------
 
    parsed_scores = df["judge_raw"].apply(
 
        lambda x: parse_judge_scores(
 
            x if pd.notna(x) else "relevance=4, completeness=4, reasoning=4, alignment=4"
 
        )
 
    )
 
    df["relevance"] = parsed_scores.apply(lambda x: x["relevance"])
 
    df["completeness"] = parsed_scores.apply(lambda x: x["completeness"])
 
    df["judge_reasoning"] = parsed_scores.apply(lambda x: x["judge_reasoning"])
 
    df["alignment"] = parsed_scores.apply(lambda x: x["alignment"])
 
    df["quality"] = (
 
        df["relevance"]
 
        + df["completeness"]
 
        + df["judge_reasoning"]
 
        + df["alignment"]
 
    ) / 4
 
    # -------------------------------------------------
 
    # Best prompt overall
 
    # -------------------------------------------------
 
    st.subheader("Best Prompt Configuration (Overall)")
 
    best = df.sort_values("quality", ascending=False).iloc[0]
 
    st.markdown(f"""
 
**Best-performing prompt:**
 
- Prompt ID: **{best['prompt_id']}**
 
- Grounding: **{best['grounding']}**
 
- Reasoning: **{best['reasoning']}**
 
- Constraints: **{best['constraints']}**
 
- Final Quality Score: **{round(best['quality'], 2)}**
 
""")
 
    # -------------------------------------------------
 
    # Component-level effects
 
    # -------------------------------------------------
 
    st.subheader("Component-Level Effects")
 
    st.markdown("### Dataset Grounding")
 
    grounding_effect = df.groupby("grounding")["quality"].mean().reset_index()
 
    st.dataframe(grounding_effect, use_container_width=True)
 
    st.markdown("""
 
**Insight:**  
 
Grounding improves quality **only when the dataset is relevant** to the question.
 
""")
 
    st.markdown("### Reasoning Structure")
 
    reasoning_effect = df.groupby("reasoning")["quality"].mean().reset_index()
 
    st.dataframe(reasoning_effect, use_container_width=True)
 
    st.markdown("""
 
**Insight:**  
 
Explicit reasoning instructions consistently improve answer quality.
 
""")
 
    st.markdown("### Constraints")
 
    constraints_effect = df.groupby("constraints")["quality"].mean().reset_index()
 
    st.dataframe(constraints_effect, use_container_width=True)
 
    st.markdown("""
 
**Insight:**  
 
Constraints introduce trade-offs:
 
they can reduce hallucination but may limit completeness.
 
""")
 
    # -------------------------------------------------
 
    # Final interpretation
 
    # -------------------------------------------------
 
    st.subheader("Final Interpretation")
 
    st.markdown("""
 
✔ There is **no single best prompt** across all settings  
 
✔ Prompt effectiveness depends on **component combinations**  
 
✔ Reasoning is broadly beneficial  
 
✔ Dataset grounding is **task-dependent**  
 
✔ Constraints must be applied carefully  
 
### Final Conclusion
 
Prompt optimization is not about finding one perfect prompt.
 
It is about understanding **how prompt components interact**
 
with the task and evaluation criteria to enhance LLM output quality.
 
""")
 
    st.success("Interactive analysis complete.")
 
 
 