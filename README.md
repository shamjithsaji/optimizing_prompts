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
Project Structure
data/        : career questions and structured datasets (O*NET, ESCO)
prompts/     : modular prompt components
retrieval/   : lightweight dataset extraction and normalization
generation/  : prompt construction and LLM execution
evaluation/  : automated evaluation metrics
analysis/    : aggregation and interpretation of results

Objective

The objective of this project is not to identify a single best prompt.
Instead, the goal is to demonstrate that:

prompt effectiveness is context-dependent

individual prompt components contribute differently across tasks

prompt quality emerges from component interactions, not fixed templates

Question Datasets

Two question sets are defined:

Development set (dev_questions.csv)
Manually constructed career-related questions used for pipeline development,
prompt experimentation, and debugging.

Evaluation set (test_questions.csv)
Intended for real-world career questions curated from publicly available
sources and reserved for final evaluation.

Each question may optionally be assigned a job category
(e.g., Data, Software, Management, General) to enable category-wise analysis.

Phase 2 — Prompt Component Design

Defined modular prompt components (role, task, grounding, reasoning, output format, constraints, style)

Stored each prompt component as a separate reusable file

Enabled component-level analysis by allowing components to be switched ON/OFF

Avoided fixed prompt templates to preserve experimental control

Status: Completed

Note: Authoritative ESCO and O*NET datasets are used as grounding sources.
Only job titles and associated skills are extracted to maintain lightweight
retrieval and controlled prompt conditioning.

Phase 3 — Lightweight Retrieval (O*NET / ESCO)

Extracted occupation–skill mappings from O*NET using official SOC-based tables

Extracted occupation–skill mappings from ESCO using official relation files

Standardized both datasets into a common (occupation, skill, source) format

Enabled dataset-specific grounding (ONET / ESCO / OFF) at prompt level

Status: Completed

Phase 4 — Prompt Generation & LLM Execution

Implemented a prompt builder that combines modular prompt components

Enabled dataset grounding, reasoning, and constraints to be toggled programmatically

Executed prompts using a fixed local LLaMA model via Ollama

Stored all generated responses in a structured CSV file

Status: Completed

Phase 5 — Automated Evaluation

Implemented LLM-as-a-Judge to score:

relevance

completeness

reasoning quality

dataset alignment

Added lightweight automated metrics:

verbosity (response length)

skill coverage (dataset-based string matching)

TF-IDF cosine similarity (CPU-friendly lexical-semantic signal)

Stored all evaluation results in a structured CSV for downstream analysis

Status: Completed

Phase 6 — Analysis and Interpretation

Aggregated evaluation scores across prompt configurations

Identified:

best-performing prompt per job category

best-performing prompt overall (qualified)

Analyzed individual component effects (grounding, reasoning, constraints)

Examined interaction effects between prompt components

Demonstrated trade-offs between quality, verbosity, and grounding

Status: Completed

Key Findings

No single prompt configuration performs best across all contexts

Structured reasoning consistently improves output quality

Dataset grounding provides task-dependent benefits

Prompt components interact rather than contributing independently

These results support the conclusion that prompt effectiveness is inherently
context-dependent, rather than universal.