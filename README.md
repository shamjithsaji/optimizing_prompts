# Enhancing LLM Output by Optimizing Prompt Formats

## Overview
This project studies how different prompt components influence the quality of
Large Language Model (LLM) outputs for career-related questions.

The LLM (LLaMA) remains fixed throughout the project. No fine-tuning or
reinforcement learning is performed. Instead, we systematically vary prompt
formats and evaluate their effects using automated metrics.

## Key Constraints
- Fixed LLM (LLaMA)
- No model training or fine-tuning
- Prompt components treated as modular units
- Fully automated evaluation
- Focus on analysis, not deployment

## Project Structure
- data/        : career questions and structured datasets (O*NET, ESCO)
- prompts/     : prompt components and templates
- retrieval/   : lightweight dataset retrieval
- generation/  : LLM execution
- evaluation/  : automated scoring
- analysis/    : aggregation and analysis of results

## Objective
The objective is not to find a single best prompt, but to demonstrate that
prompt effectiveness is context-dependent and driven by prompt components.

## Question Datasets
Two question sets are used:

- Development set (`dev_questions.csv`): manually constructed questions used for
  prompt experimentation and pipeline development.

- Evaluation set (`test_questions.csv`): real-world career questions curated from
  publicly available sources and used only for final evaluation.

## Phase 2 — Prompt Component Design
- Defined modular prompt components (role, task, grounding, reasoning, output format)
- Stored each prompt component as a separate reusable file
- Enabled component-level analysis by allowing prompt components to be switched on/off
- Avoided full prompt construction to preserve experimental control

**Status:** Completed

Note: Authoritative ESCO and O*NET datasets are used as grounding sources.
Only job titles and associated skills are extracted to maintain lightweight
retrieval and controlled prompt conditioning.

## Phase 3 — Lightweight Retrieval (O*NET / ESCO)
- Extracted occupation–skill mappings from O*NET using direct SOC-based joins
- Extracted occupation–skill mappings from ESCO using official relation tables
- Standardized both sources into a common (occupation, skill, source) format
- Enabled controlled grounding via dataset-specific injection (ON/OFF)

**Status:** Completed


## Phase 4 — Prompt Generation & LLM Execution
- Implemented a prompt builder that combines modular prompt components
- Enabled dataset grounding to be switched ON/OFF programmatically
- Executed prompts using a fixed local LLaMA model via Ollama
- Stored all generated responses in a structured CSV for evaluation

**Status:** Completed


## Phase 5 — Automated Evaluation
- Implemented LLM-as-a-Judge to score relevance, completeness, reasoning, and alignment
- Added automatic metrics for verbosity and lexical diversity
- Stored all evaluation results in a structured CSV for analysis

**Status:** Completed
