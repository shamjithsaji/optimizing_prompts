def run_live_app():
    import streamlit as st
    import pandas as pd
    from pathlib import Path
    import re
    import subprocess
    from sentence_transformers import SentenceTransformer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    st.set_page_config(layout="wide")
    st.title("Interactive Prompt Optimization Playground")

    # -------------------------------------------------
    # Helper: Parse judge scores
    # -------------------------------------------------
    def parse_judge_scores(text):
        kv = dict(re.findall(r"(relevance|completeness|reasoning|alignment)\s*=\s*([0-9X])", str(text)))
        def to_int(v): return int(v) if str(v).isdigit() else 0
        return {
            "relevance": to_int(kv.get("relevance", 0)),
            "completeness": to_int(kv.get("completeness", 0)),
            "judge_reasoning": to_int(kv.get("reasoning", 0)),
            "alignment": to_int(kv.get("alignment", 0)),
        }

    # -------------------------------------------------
    # Sidebar
    # -------------------------------------------------
    stage = st.sidebar.radio(
        "Interactive Stages",
        [
            "Stage A — Upload Questions",
            "Stage B — Select Prompt Components",
            "Stage C — Build Final Prompts",
            "Stage D — Run LLaMA (Compare Prompts)",
            "Stage E — Automated Evaluation",
            "Stage F — Analysis & Best Prompt"
        ]
    )

    EXPECTED_COLUMNS = ["question_id", "question_text", "job_category"]

    # =================================================
    # STAGE A
    # =================================================
    if stage == "Stage A — Upload Questions":
        st.header("Stage A — Upload Career Questions")
        file = st.file_uploader("Upload CSV", type=["csv"])
        if file:
            df = pd.read_csv(file)
            missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
            if missing:
                st.error(f"Missing columns: {missing}")
                st.stop()
            st.session_state["questions"] = df
            st.dataframe(df, use_container_width=True)
            st.success("Questions loaded.")

    # =================================================
    # STAGE B
    # =================================================
    elif stage == "Stage B — Select Prompt Components":
        st.header("Stage B — Select Prompt Components")
        if "questions" not in st.session_state:
            st.stop()

        col1, col2, col3, col4 = st.columns(4)
        with col1: grounding = st.multiselect("Grounding", ["OFF","ONET","ESCO"], default=["OFF","ONET","ESCO"])
        with col2: reasoning = st.multiselect("Reasoning", [0,1], default=[0,1])
        with col3: constraints = st.multiselect("Constraints", [0,1], default=[0,1])
        with col4: emotion = st.multiselect("Emotion", [0,1], default=[0,1])

        rows = []
        pid = 1
        for g in grounding:
            for r in reasoning:
                for c in constraints:
                    for e in emotion:
                        rows.append((f"P{pid}", g, r, c, e))
                        pid += 1

        df_cond = pd.DataFrame(rows, columns=["Prompt ID","Grounding","Reasoning","Constraints","Emotion"])
        st.dataframe(df_cond, use_container_width=True)

        Path("data/interactive_config").mkdir(parents=True, exist_ok=True)
        df_cond.to_csv("data/interactive_config/prompt_conditions.csv", index=False)
        st.success("Prompt configurations saved.")

    # =================================================
    # STAGE C
    # =================================================
    elif stage == "Stage C — Build Final Prompts":
        if "questions" not in st.session_state:
            st.stop()

        df_cond = pd.read_csv("data/interactive_config/prompt_conditions.csv")
        questions = st.session_state["questions"]
        q_idx = st.selectbox("Select Question", questions.index,
                             format_func=lambda i: questions.loc[i,"question_text"])
        question = questions.loc[q_idx,"question_text"]

        comp_dir = Path("prompts/components")

        for _, row in df_cond.iterrows():
            files = [
                "C1_role.txt","C2_task.txt",
                "C3_grounding_on.txt" if row["Grounding"]!="OFF" else "C3_grounding_off.txt",
                "C4_reasoning_on.txt" if row["Reasoning"] else "C4_reasoning_off.txt",
                "C5_output.txt",
                "C6_constraints_on.txt" if row["Constraints"] else "C6_constraints_off.txt",
                "C7_style.txt",
                "C8_emotion_on.txt" if row["Emotion"] else "C8_emotion_off.txt"
            ]
            prompt = "\n\n".join((comp_dir/f).read_text() for f in files if (comp_dir/f).exists())
            st.code(prompt + "\n\nQuestion:\n" + question)

    # =================================================
    # STAGE D — RUN LLaMA
    # =================================================
    elif stage == "Stage D — Run LLaMA (Compare Prompts)":
        if "questions" not in st.session_state:
            st.stop()

        questions = st.session_state["questions"]
        df_cond = pd.read_csv("data/interactive_config/prompt_conditions.csv")
        q_idx = st.selectbox("Select Question", questions.index,
                             format_func=lambda i: questions.loc[i,"question_text"])
        question = questions.loc[q_idx,"question_text"]

        selected = st.multiselect("Select TWO prompts", df_cond.index,
                                  format_func=lambda i: df_cond.loc[i,"Prompt ID"])
        if len(selected) != 2:
            st.stop()

        comp_dir = Path("prompts/components")
        out_file = Path("data/interactive_outputs/interactive_results.csv")
        out_file.parent.mkdir(parents=True, exist_ok=True)

        if st.button("Run LLaMA"):
            for idx in selected:
                row = df_cond.loc[idx]
                files = [
                    "C1_role.txt","C2_task.txt",
                    "C3_grounding_on.txt" if row["Grounding"]!="OFF" else "C3_grounding_off.txt",
                    "C4_reasoning_on.txt" if row["Reasoning"] else "C4_reasoning_off.txt",
                    "C5_output.txt",
                    "C6_constraints_on.txt" if row["Constraints"] else "C6_constraints_off.txt",
                    "C7_style.txt",
                    "C8_emotion_on.txt" if row["Emotion"] else "C8_emotion_off.txt"
                ]
                prompt = "\n\n".join((comp_dir/f).read_text() for f in files if (comp_dir/f).exists())
                final_prompt = prompt + "\n\nQuestion:\n" + question

                result = subprocess.run(["ollama","run","llama3"], input=final_prompt, text=True, capture_output=True)
                response = result.stdout.strip()
                st.subheader(f"Response — {row['Prompt ID']}")
                st.markdown(response)

                pd.DataFrame([{
                    "question_text": question,
                    "prompt_id": row["Prompt ID"],
                    "grounding": row["Grounding"],
                    "reasoning": row["Reasoning"],
                    "constraints": row["Constraints"],
                    "emotion": row["Emotion"],
                    "response": response
                }]).to_csv(out_file, mode="a", header=not out_file.exists(), index=False)

    # =================================================
    # STAGE E — FULL EVALUATION
    # =================================================
    elif stage == "Stage E — Automated Evaluation":
        INPUT = Path("data/interactive_outputs/interactive_results.csv")
        if not INPUT.exists():
            st.stop()

        df = pd.read_csv(INPUT)
        onet = pd.read_csv("data/onet/onet_occupation_skills.csv")
        esco = pd.read_csv("data/esco/esco_occupation_skills.csv")
        sbert = SentenceTransformer("all-MiniLM-L6-v2")

        def judge_llm(ans, model):
            prompt = f"Score 1-5 for relevance, completeness, reasoning, alignment.\nAnswer:\n{ans}"
            return subprocess.run(["ollama","run",model],input=prompt,text=True,capture_output=True).stdout.strip()

        rows = []
        for _, r in df.iterrows():
            answer = r.response
            grounding = r.grounding
            skills_df = onet if grounding=="ONET" else esco if grounding=="ESCO" else None

            judge_llama = judge_llm(answer,"llama3.2:3b")
            judge_mistral = judge_llm(answer,"mistral:7b")

            coverage = 0
            tfidf_sim = 0
            sem_sim = 0

            if skills_df is not None:
                skills = skills_df.skill.dropna().astype(str)
                coverage = sum(1 for s in skills if s.lower() in answer.lower()) / len(skills)

                ref_text = " ".join(skills.head(50))
                vec = TfidfVectorizer(stop_words="english").fit_transform([answer, ref_text])
                tfidf_sim = cosine_similarity(vec[0], vec[1])[0][0]

                sem_sim = cosine_similarity(
                    sbert.encode(answer).reshape(1,-1),
                    sbert.encode(" ".join(skills.head(200))).reshape(1,-1)
                )[0][0]

            rows.append({
                **r,
                "judge_llama": judge_llama,
                "judge_mistral": judge_mistral,
                "length": len(answer.split()),
                "skill_coverage": coverage,
                "tfidf_similarity": tfidf_sim,
                "semantic_similarity": sem_sim
            })

        out = pd.DataFrame(rows)
        out.to_csv("data/interactive_outputs/interactive_scores.csv", index=False)
        st.dataframe(out)

    # =================================================
    # STAGE F — ANALYSIS
    # =================================================
    elif stage == "Stage F — Analysis & Best Prompt":
        df = pd.read_csv("data/interactive_outputs/interactive_scores.csv")
        df["quality"] = df["skill_coverage"] + df["semantic_similarity"]
        best = df.sort_values("quality",ascending=False).iloc[0]
        st.markdown(f"## 🏆 Best Prompt: {best['prompt_id']}")

        st.dataframe(df.groupby("emotion")["quality"].mean().reset_index())
        st.dataframe(df.groupby("grounding")["quality"].mean().reset_index())
        st.dataframe(df.groupby("reasoning")["quality"].mean().reset_index())
        st.dataframe(df.groupby("constraints")["quality"].mean().reset_index())
