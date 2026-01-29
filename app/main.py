import streamlit as st
from static_app import run_static_app
from live_app import run_live_app

st.set_page_config(
    page_title="Prompt Optimization Project",
    layout="wide"
)

st.title("Optimizing Prompt Formats for LLMs")

# 🔑 THIS is the key change
mode = st.radio(
    "Select Interface",
    [
        "Static Research Pipeline ",
        "Live Interactive Playground ",
    ],
    horizontal=True,
)

st.markdown("---")

if mode == "Static Research Pipeline ":
    run_static_app()

elif mode == "Live Interactive Playground ":
    run_live_app()
