
# Live Prompt Optimization Extension (Experimental)

## Purpose

This extension adds an **interactive mode** to the original project
*Enhancing LLM Output by Optimizing Prompt Formats*.

The goal is to allow users to upload a **small set of career questions**
and observe how different prompt components affect LLM outputs **in real time**.

This extension does **not** change the original experimental design.
It only modifies the **input source**.

---

## What Stays the Same

- Fixed LLM (LLaMA via Ollama)
- Same 7 prompt components
- Same 12 prompt configurations
- Same automated evaluation metrics
- No fine-tuning
- No human labeling

---

## What Is New

- User-uploaded question sets (CSV initially)
- Interactive execution triggered from the UI
- Live visualization of outputs and scores

---

## Incremental Development Plan

### Step 1 (Current)

- Add CSV upload to UI
- Parse questions
- Display them without running the pipeline

### Step 2

- Connect uploaded questions to prompt generator

### Step 3

- Run LLM and evaluation live

### Step 4

- Aggregate and analyze results for uploaded questions

Each step is implemented and validated independently to preserve correctness.