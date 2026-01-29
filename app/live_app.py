def run_live_app():
    import streamlit as st
    import pandas as pd
    import subprocess

    # -------------------------------------------------
    # Sidebar (LIVE ONLY)
    # -------------------------------------------------
    with st.sidebar:
        st.markdown("## Live Interactive Playground")

        stage = st.radio(
            "Stages",
            [
                "Upload Questions",
                "Select Components",
                "Build Prompts",
                "Run LLaMA",
                "Automated Evaluation",
                "Analysis & Best Prompt",
            ],
            key="live_stage"
        )

    st.header("Live Interactive Prompt Playground")

    # -------------------------------------------------
    # Stage A — Upload Questions
    # -------------------------------------------------
    if stage == "Upload Questions":
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded:
            df = pd.read_csv(uploaded)
            st.session_state["questions"] = df
            st.success("Questions loaded")
            st.dataframe(df, width="stretch")

    # -------------------------------------------------
    # Stage B — Select Components
    # -------------------------------------------------
    elif stage == "Select Components":
        st.session_state["components"] = {
            "grounding": st.multiselect("Grounding", ["OFF", "ONET", "ESCO"], default=["OFF"]),
            "reasoning": st.multiselect("Reasoning", [0, 1], default=[0]),
            "constraints": st.multiselect("Constraints", [0, 1], default=[0]),
        }
        st.success("Components saved")

    # -------------------------------------------------
    # Stage C — Build Prompts
    # -------------------------------------------------
    elif stage == "Build Prompts":
        if "questions" not in st.session_state:
            st.warning("Upload questions first")
        else:
            st.info("Prompt construction preview (demo)")
            st.json(st.session_state.get("components", {}))

    # -------------------------------------------------
    # Stage D — Run LLaMA
    # -------------------------------------------------
    elif stage == "Run LLaMA":
        if st.button("Run LLaMA (Demo)"):
            try:
                result = subprocess.run(
                    ["ollama", "run", "llama3"],
                    input="Explain why prompt structure matters for LLMs.",
                    text=True,
                    capture_output=True,
                    timeout=300
                )

                response = result.stdout.strip()
                st.subheader("LLM Output")
                st.markdown(response)

                st.session_state.setdefault("outputs", [])
                st.session_state["outputs"].append({
                    "response": response,
                    "length": len(response.split())
                })

            except Exception as e:
                st.error(str(e))

    # -------------------------------------------------
    # Stage E — Automated Evaluation
    # -------------------------------------------------
    elif stage == "Automated Evaluation":
        if "outputs" not in st.session_state:
            st.warning("Run LLaMA first")
        else:
            rows = []
            for i, o in enumerate(st.session_state["outputs"], 1):
                rows.append({
                    "Run": i,
                    "Response Length": o["length"],
                    "Quality (proxy)": min(5, o["length"] // 40 + 1),
                })

            df = pd.DataFrame(rows)
            st.session_state["evaluation"] = df
            st.dataframe(df, width="stretch")

    # -------------------------------------------------
    # Stage F — Analysis & Best Prompt
    # -------------------------------------------------
    elif stage == "Analysis & Best Prompt":
        if "evaluation" not in st.session_state:
            st.warning("Run automated evaluation first")
        else:
            df = st.session_state["evaluation"]
            best = df.sort_values("Quality (proxy)", ascending=False).iloc[0]

            st.markdown(f"""
### Best Interactive Run

- **Run:** {best['Run']}
- **Quality score:** {best['Quality (proxy)']}
- **Response length:** {best['Response Length']} words

This mirrors trends observed in the static research pipeline.
""")
