import streamlit as st

import pandas as pd

from pathlib import Path
 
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

 