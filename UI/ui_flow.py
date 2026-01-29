import streamlit as st
import pandas as pd
import re
from pathlib import Path

# -------------------------------------------------
# Paths
# -------------------------------------------------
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
# Page setup
# -------------------------------------------------
st.set_page_config(layout="wide")
st.title("Enhancing LLM Output by Optimizing Prompt Formats")

st.markdown("""
This interface demonstrates how **modular prompt formats**
influence the quality of LLM-generated career guidance.
""")

# -------------------------------------------------
# Sidebar controls
# -------------------------------------------------
step = st.sidebar.radio(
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

judge = st.sidebar.radio(
    "Evaluation Judge",
    ["LLaMA", "Mistral"]
)

judge_col = "judge_raw_llama" if judge == "LLaMA" else "judge_raw_mistral"

st.sidebar.caption(
    "Each judge evaluates responses independently. "
    "Differences reflect model-specific preferences."
)

# -------------------------------------------------
# Section 1: Questions
# -------------------------------------------------
if step == "1. Career Questions":
    st.header("1. Career Questions")

    questions = pd.read_csv(ROOT / "data/questions/dev_questions.csv")
    st.dataframe(questions, use_container_width=True)

# -------------------------------------------------
# Section 2: Prompt Components
# -------------------------------------------------
elif step == "2. Prompt Components":
    st.header("2. Prompt Components")

    COMPONENTS_DIR = ROOT / "prompts/components"

    def show_component(title, filename, desc):
        st.subheader(title)
        st.write(desc)
        path = COMPONENTS_DIR / filename
        st.code(path.read_text() if path.exists() else "File not found")

    st.markdown("### Fixed Components")
    show_component("C1 — Role", "C1_role.txt", "Defines assistant persona.")
    show_component("C2 — Task", "C2_task.txt", "Defines task objective.")
    show_component("C5 — Output Format", "C5_output.txt", "Enforces structure.")
    show_component("C7 — Style", "C7_style.txt", "Controls verbosity.")

    st.markdown("### Variable Components")
    show_component("C3 — Grounding OFF", "C3_grounding_off.txt", "No dataset.")
    show_component("C3 — Grounding ON", "C3_grounding_on.txt", "Injects dataset.")
    show_component("C4 — Reasoning OFF", "C4_reasoning_off.txt", "No reasoning.")
    show_component("C4 — Reasoning ON", "C4_reasoning_on.txt", "Structured reasoning.")
    show_component("C6 — Constraints OFF", "C6_constraints_off.txt", "No constraints.")
    show_component("C6 — Constraints ON", "C6_constraints_on.txt", "Limits hallucination.")

# -------------------------------------------------
# Section 4: Prompts
# -------------------------------------------------
elif step == "4. What Goes Into the LLM":
    st.header("4. What Goes Into the LLM")

    st.markdown("### Prompt Conditions")
    st.table(pd.DataFrame(
        conditions,
        columns=["Prompt ID", "Grounding", "Reasoning", "Constraints"]
    ))

# -------------------------------------------------
# Section 5: LLM Output
# -------------------------------------------------
elif step == "5. LLM Output":
    st.header("5. LLM Output")

    scores = pd.read_csv(ROOT / "evaluation/scoresNewMultiLLM.csv")
    questions = pd.read_csv(ROOT / "data/questions/dev_questions.csv")

    q_map = dict(zip(questions.question_id, questions.question_text))
    qid = st.selectbox("Select question", questions.question_id,
                       format_func=lambda q: f"{q}: {q_map[q]}")

    for pid, grounding, reasoning, constraints in conditions:
        match = scores[
            (scores.question_id == qid) &
            (scores.grounding == grounding) &
            (scores.reasoning == reasoning) &
            (scores.constraints == constraints)
        ]
        if match.empty:
            continue

        r = match.iloc[0]
        st.subheader(f"{pid} — {grounding}, R={reasoning}, C={constraints}")
        st.markdown(r["response"])

# -------------------------------------------------
# Section 6: Automated Evaluation
# -------------------------------------------------
elif step == "6. Automated Evaluation":
    st.header("6. Automated Evaluation")

    scores = pd.read_csv(ROOT / "evaluation/scoresNewMultiLLM.csv")
    questions = pd.read_csv(ROOT / "data/questions/dev_questions.csv")

    q_map = dict(zip(questions.question_id, questions.question_text))
    qid = st.selectbox("Select question", questions.question_id,
                       format_func=lambda q: f"{q}: {q_map[q]}")

    q_data = scores[scores.question_id == qid]
    rows = []

    for pid, grounding, reasoning, constraints in conditions:
        m = q_data[
            (q_data.grounding == grounding) &
            (q_data.reasoning == reasoning) &
            (q_data.constraints == constraints)
        ]
        if m.empty:
            continue

        r = m.iloc[0]
        js = parse_judge_scores(r[judge_col])
        quality = sum(js.values()) / 4

        rows.append({
            "Prompt": pid,
            "Grounding": grounding,
            "Reasoning": reasoning,
            "Constraints": constraints,
            "Quality": round(quality, 2),
            "Length": r["length"],
            "Skill Coverage": r["skill_coverage"],
            "TF-IDF": r["tfidf_similarity"],
        })

        with st.expander(f"{pid} — Details"):
            st.markdown(r["response"])
            st.code(r[judge_col])

    st.dataframe(pd.DataFrame(rows), use_container_width=True)

# -------------------------------------------------
# Section 7: Analysis & Findings
# -------------------------------------------------
elif step == "7. Analysis & Findings":
    st.header("7. Analysis & Findings")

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

    st.subheader(f"Best Prompt ({judge})")
    st.dataframe(summary.head(5), use_container_width=True)

    st.subheader("Component Effects")
    st.write("Grounding")
    st.dataframe(scores.groupby("grounding").quality.mean().reset_index())

    st.write("Reasoning")
    st.dataframe(scores.groupby("reasoning").quality.mean().reset_index())

    st.write("Constraints")
    st.dataframe(scores.groupby("constraints").quality.mean().reset_index())

    st.markdown("""
**Key Takeaway:**  
Prompt optimization is **context-dependent**.  
Different judges and tasks favor different prompt structures.
""")
 # -------------------------------------------------

# OPTIONAL FUTURE EXTENSION (DOES NOT AFFECT CURRENT PIPELINE)

# -------------------------------------------------

uploaded_file = st.sidebar.file_uploader(

    "Upload career questions (CSV/PDF) — future extension",

    type=["csv", "pdf"]

)
 
if uploaded_file is not None:

    st.sidebar.info(

        "File uploaded successfully.\n\n"

        "Note: This upload is NOT used in the current experiment.\n"

        "The project currently runs on fixed DEV questions only."

    )

 
ROOT = Path(__file__).resolve().parents[1]
 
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
# Basic setup
# -------------------------------------------------
st.set_page_config(layout="wide")
st.title("Enhancing LLM Output by Optimizing Prompt Formats")
 
st.markdown("""
This interface explains the research pipeline step by step.
The goal is to show **how prompt design affects AI answers**.
""")
 
# -------------------------------------------------
# Navigation
# -------------------------------------------------
step = st.sidebar.radio(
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
 
# -------------------------------------------------
# Section 1: Career Questions
# -------------------------------------------------
if step == "1. Career Questions":
    st.header("1. Career Questions")
 
    st.markdown("""
These are the **career-related questions** used in this study.
They serve as the **inputs** to the prompt optimization experiments.
""")
 
    ROOT = Path(__file__).resolve().parents[1]
    questions_path = ROOT / "data/questions/dev_questions.csv"
 
    questions = pd.read_csv(questions_path)
 
    st.dataframe(
        questions,
        use_container_width=True
    )
 
    st.info(
        "Each question is answered multiple times using different prompt configurations. "
        "The language model itself remains fixed."
    )
 
# -------------------------------------------------
# Placeholders for next sections (DO NOT FILL YET)
# -------------------------------------------------
elif step == "2. Prompt Components":
    st.header("2. Prompt Components")
 
    st.markdown("""
In this project, prompts are built from **explicit, modular components**.
Each component is stored as a separate file and can be reused across experiments.
 
Components are labeled **C1–C7** to make prompt construction and analysis transparent.
""")
 
    ROOT = Path(__file__).resolve().parents[1]
    COMPONENTS_DIR = ROOT / "prompts" / "components"
 
    def show_component(title, filename, description):
        st.subheader(title)
        # st.caption(f"File: prompts/components/{filename}")
        st.write(description)
 
        path = COMPONENTS_DIR / filename
        if path.exists():
            st.code(path.read_text())
        else:
            st.warning("Component file not found.")
 
    # -----------------------------
    # Fixed components
    # -----------------------------
    st.markdown("### Fixed Prompt Components")
 
    show_component(
        "C1 — Role / Persona",
        "C1_role.txt",
        "Defines the role assumed by the LLM (e.g., career advisor)."
    )
 
    show_component(
        "C2 — Task Instruction",
        "C2_task.txt",
        "Specifies the objective of the response."
    )
 
    show_component(
        "C5 — Output Format",
        "C5_output.txt",
        "Controls the structure and organization of the output."
    )
 
    show_component(
        "C7 — Style / Verbosity",
        "C7_style.txt",
        "Controls tone and level of detail in the response."
    )
 
    # -----------------------------
    # Variable components
    # -----------------------------
    st.markdown("### Variable Prompt Components")
 
    st.info("""
The following components are varied experimentally to study their effect
on LLM output quality.
""")
 
    show_component(
        "C3 — Dataset Grounding (OFF)",
        "C3_grounding_off.txt",
        "No external career dataset is injected into the prompt."
    )
 
    show_component(
        "C3 — Dataset Grounding (ON)",
        "C3_grounding_on.txt",
        "Injects structured career data (O*NET / ESCO) into the prompt."
    )
 
    show_component(
        "C4 — Reasoning (OFF)",
        "C4_reasoning_off.txt",
        "No explicit reasoning structure is requested."
    )
 
    show_component(
        "C4 — Reasoning (ON)",
        "C4_reasoning_on.txt",
        "Encourages structured or step-by-step reasoning."
    )
 
    show_component(
        "C6 — Constraints (OFF)",
        "C6_constraints_off.txt",
        "No explicit constraints are imposed on the response."
    )
 
    show_component(
        "C6 — Constraints (ON)",
        "C6_constraints_on.txt",
        "Limits hallucination and enforces dataset usage."
    )
 
 
elif step == "4. What Goes Into the LLM":
    st.header("4. What Goes Into the LLM")
 
    st.markdown("""
This section shows **all 12 prompt conditions** generated for a **single career question (DEV1)**.
 
The **question remains fixed**.  
Only **prompt components** are varied.
""")
 
    # -----------------------------
    # Fixed question
    # -----------------------------
    st.subheader("Career Question (DEV1)")
    st.markdown("""
**How can a data analyst transition into a data scientist role?**
""")
 
    ROOT = Path(__file__).resolve().parents[1]
    COMPONENTS_DIR = ROOT / "prompts" / "components"
 
    # -----------------------------
    # Define 12 conditions
    # -----------------------------
   
 
    st.markdown("### Prompt Conditions Overview")
    st.table(
        pd.DataFrame(
            conditions,
            columns=["Prompt ID", "Grounding", "Reasoning", "Constraints"]
        )
    )
 
    # -----------------------------
    # Show each prompt
    # -----------------------------
    st.markdown("### Prompt Variants")
 
    for pid, grounding, reasoning, constraints in conditions:
        st.markdown(f"---")
        st.subheader(f"{pid} — Grounding={grounding}, Reasoning={reasoning}, Constraints={constraints}")
 
        component_files = [
            "C1_role.txt",
            "C2_task.txt",
        ]
 
        if grounding == "ONET":
            component_files.append("C3_grounding_on.txt")
        elif grounding == "ESCO":
            component_files.append("C3_grounding_on.txt")
        else:
            component_files.append("C3_grounding_off.txt")
 
        component_files.append(
            "C4_reasoning_on.txt" if reasoning == 1 else "C4_reasoning_off.txt"
        )
 
        component_files.append("C5_output.txt")
 
        component_files.append(
            "C6_constraints_on.txt" if constraints == 1 else "C6_constraints_off.txt"
        )
 
        component_files.append("C7_style.txt")
 
        st.markdown("**Components used:**")
        st.code("\n".join(component_files))
 
        prompt_parts = []
        for file in component_files:
            path = COMPONENTS_DIR / file
            if path.exists():
                prompt_parts.append(path.read_text())
 
        final_prompt = "\n\n".join(prompt_parts)
        st.markdown("**Final Prompt Text:**")
        st.code(final_prompt)
 
 
elif step == "5. LLM Output":
    st.header("5. LLM Output")
 
    st.markdown("""
This section shows the **LLM-generated answers** for the **same career question (DEV1)**  
under **12 different prompt conditions (P1–P12)**.
""")
 
    ROOT = Path(__file__).resolve().parents[1]
    scores_path = ROOT / "evaluation" / "scores.csv"
    scores = pd.read_csv(scores_path)
 
    # -------------------------------------------------
    # Define the 12 prompt conditions (same as Section 4)
    # -------------------------------------------------
   
 
    st.subheader("Career Question (DEV1)")
    st.markdown("**How can a data analyst transition into a data scientist role?**")
 
    # -------------------------------------------------
    # Show outputs per condition with P-ID
    # -------------------------------------------------
    for pid, grounding, reasoning, constraints in conditions:
        match = scores[
            (scores["question_id"] == "DEV1") &
            (scores["grounding"] == grounding) &
            (scores["reasoning"] == reasoning) &
            (scores["constraints"] == constraints)
        ]
 
        if match.empty:
            continue
 
        row = match.iloc[0]
 
        st.markdown("---")
        st.subheader(
            f"{pid} — Grounding={grounding} | Reasoning={reasoning} | Constraints={constraints}"
        )
 
        st.markdown("**LLM Output:**")
        st.markdown(row["response"])
 
elif step == "6. Automated Evaluation":
    st.header("6. Automated Evaluation")
 
    st.markdown("""
In this section, each LLM response is evaluated **automatically**.
 
Evaluation consists of:
- **LLM-as-a-Judge** (qualitative scoring)
- **Additional automatic metrics** (length, skill coverage, semantic similarity)
 
No human labels are used.
""")
 
    scores = pd.read_csv(ROOT / "evaluation" / "scores.csv")
    dev1 = scores[scores.question_id == "DEV1"]
 
    st.subheader("Evaluation Results for DEV1 (All Prompt Conditions)")
 
    summary_rows = []
 
    for pid, grounding, reasoning, constraints in conditions:
        match = dev1[
            (dev1.grounding == grounding) &
            (dev1.reasoning == reasoning) &
            (dev1.constraints == constraints)
        ]
 
        if match.empty:
            continue
 
        r = match.iloc[0]
        js = parse_judge_scores(r["judge_raw"])
 
        quality = (
            js["relevance"]
            + js["completeness"]
            + js["judge_reasoning"]
            + js["alignment"]
        ) / 4
 
        # -----------------------------
        # Summary table row
        # -----------------------------
        summary_rows.append({
            "Prompt ID": pid,
            "Grounding": grounding,
            "Reasoning": reasoning,
            "Constraints": constraints,
            "Relevance": js["relevance"],
            "Completeness": js["completeness"],
            "Reasoning Quality": js["judge_reasoning"],
            "Alignment": js["alignment"],
            "Quality": round(quality, 2),
            "Length": r["length"],
            "Skill Coverage": r["skill_coverage"],
            "TF-IDF Similarity": r["tfidf_similarity"],
        })
 
        # -----------------------------
        # Detailed per-prompt breakdown
        # -----------------------------
        with st.expander(f"{pid} — Full Evaluation Details"):
            st.markdown(
                f"""
**Prompt configuration**
- Grounding: `{grounding}`
- Reasoning: `{reasoning}`
- Constraints: `{constraints}`
"""
            )
 
            st.markdown("**LLM Output**")
            st.markdown(r["response"])
 
            st.markdown("**Raw Judge Output**")
            st.code(r["judge_raw"])
 
            st.markdown("**Parsed Judge Scores**")
            st.write({
                "Relevance": js["relevance"],
                "Completeness": js["completeness"],
                "Reasoning Quality": js["judge_reasoning"],
                "Alignment": js["alignment"],
                "Final Quality Score": round(quality, 2),
            })
 
            st.markdown("**Additional Automatic Metrics**")
            st.write({
                "Response Length": r["length"],
                "Skill Coverage": r["skill_coverage"],
                "TF-IDF Similarity": r["tfidf_similarity"],
            })
 
    # -----------------------------
    # Summary table (all prompts)
    # -----------------------------
    st.subheader("Summary Comparison (P1–P12)")
    st.dataframe(
        pd.DataFrame(summary_rows),
        use_container_width=True
    )
 
    st.info("""
This table and the expandable sections together provide **full transparency**:
raw judgments, parsed scores, and auxiliary metrics for every prompt variant.
""")
 
elif step == "7. Analysis & Findings":
    st.header("7. Analysis & Findings")
 
    st.markdown("""
This section analyzes the evaluation results to answer the core research questions:
 
• **Which prompt configuration performs best?**  
• **Why do certain prompt components improve or degrade output quality?**
""")
 
    scores = pd.read_csv(ROOT / "evaluation" / "scores.csv")
    dev1 = scores[scores.question_id == "DEV1"].copy()
 
    # -------------------------------------------------
    # Parse judge scores
    # -------------------------------------------------
    parsed = dev1["judge_raw"].apply(parse_judge_scores)
 
    dev1["relevance"] = parsed.apply(lambda x: x["relevance"])
    dev1["completeness"] = parsed.apply(lambda x: x["completeness"])
    dev1["judge_reasoning"] = parsed.apply(lambda x: x["judge_reasoning"])
    dev1["alignment"] = parsed.apply(lambda x: x["alignment"])
 
    dev1["quality"] = (
        dev1["relevance"]
        + dev1["completeness"]
        + dev1["judge_reasoning"]
        + dev1["alignment"]
    ) / 4
 
    # -------------------------------------------------
    # 1. Best prompt for this task
    # -------------------------------------------------
    st.subheader("Best Prompt Configuration for DEV1")
 
    best = dev1.sort_values("quality", ascending=False).iloc[0]
 
    st.markdown(f"""
**Best-performing prompt:**
 
- Grounding: **{best.grounding}**
- Reasoning: **{best.reasoning}**
- Constraints: **{best.constraints}**
- Final quality score: **{round(best.quality, 2)}**
""")
 
    st.markdown("""
This configuration achieves the highest average score across relevance,
completeness, reasoning quality, and dataset alignment.
""")
 
    # -------------------------------------------------
    # 2. Component-level effects
    # -------------------------------------------------
    st.subheader("Effect of Individual Prompt Components")
 
    st.markdown("### Dataset Grounding")
    grounding_effect = dev1.groupby("grounding")["quality"].mean().reset_index()
    st.dataframe(grounding_effect, use_container_width=True)
 
    st.markdown("""
**Interpretation:**  
Grounding improves quality when the dataset is relevant to the question
(O*NET performs better than ESCO for this task).
""")
 
    st.markdown("### Reasoning Structure")
    reasoning_effect = dev1.groupby("reasoning")["quality"].mean().reset_index()
    st.dataframe(reasoning_effect, use_container_width=True)
 
    st.markdown("""
**Interpretation:**  
Explicit reasoning instructions consistently improve output quality
by increasing structure and completeness.
""")
 
    st.markdown("### Constraints")
    constraints_effect = dev1.groupby("constraints")["quality"].mean().reset_index()
    st.dataframe(constraints_effect, use_container_width=True)
 
    st.markdown("""
**Interpretation:**  
Constraints can reduce quality by limiting expressiveness,
especially when grounding is weak or irrelevant.
""")
 
    # -------------------------------------------------
    # 3. Key findings
    # -------------------------------------------------
    st.subheader("Key Findings")
 
    st.markdown("""
• There is **no single best prompt format** across all settings  
• Prompt effectiveness depends on **task context**  
• Reasoning instructions are broadly beneficial  
• Dataset grounding helps only when the dataset matches the task  
• Constraints introduce trade-offs between safety and completeness
""")
 
    st.markdown("""
**Final Conclusion:**  
Prompt optimization is not about selecting one fixed prompt.
It is about understanding **how prompt components interact**
with the task and evaluation criteria to enhance LLM output quality.
""")
 
 
 
