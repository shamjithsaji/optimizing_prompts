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
