#!/usr/bin/env python3
"""
analysis/analyze.py
-------------------
Analyzes evaluation results produced by evaluate.py.

Reads:
  evaluation/scores_combined.csv

Writes (CSV) into:
  evaluation/analysis/
    - summary_overall.csv
    - best_overall_per_judge_llama.csv
    - best_overall_per_judge_mistral.csv
    - best_overall_combined.csv
    - best_per_job_category_llama.csv
    - best_per_job_category_mistral.csv
    - component_effects_llama.csv
    - component_effects_mistral.csv
    - judge_disagreements_top10.csv

Console:
  Prints judge agreement + best configs + component effects + disagreements.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd


# ============================================================
# Paths
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "evaluation" / "scores_combined.csv"
OUTDIR = ROOT / "evaluation" / "analysis"
OUTDIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Column normalization
# ============================================================

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize expected column names across pipeline versions."""
    # flags
    if "reasoning_flag" not in df.columns and "reasoning" in df.columns:
        df = df.rename(columns={"reasoning": "reasoning_flag"})
    if "constraints_flag" not in df.columns and "constraints" in df.columns:
        df = df.rename(columns={"constraints": "constraints_flag"})

    # defaults if missing
    if "reasoning_flag" not in df.columns:
        df["reasoning_flag"] = 0
    if "constraints_flag" not in df.columns:
        df["constraints_flag"] = 0
    if "grounding" not in df.columns:
        df["grounding"] = "OFF"
    if "job_category" not in df.columns:
        df["job_category"] = "unknown"

    return df


# ============================================================
# Judge parsing
# ============================================================

SCORE_KEYS = ("relevance", "completeness", "reasoning", "alignment")

def parse_scores(text: str) -> pd.Series:
    """
    Robust parser for judge output.

    Accepts formats like:
      relevance=4, completeness=5, reasoning=4, alignment=3
      relevance: 4 | completeness: 5 | reasoning: 4 | alignment: 3
    """
    t = str(text).lower()

    # allow ":" or "=", allow spaces, accept single digit
    pairs = re.findall(
        r"(relevance|completeness|reasoning|alignment)\s*[:=]\s*([0-9])",
        t
    )
    d = {k: int(v) for k, v in pairs}

    # fill missing keys with 0
    for k in SCORE_KEYS:
        d.setdefault(k, 0)

    return pd.Series(d)


def attach_judge_scores(df: pd.DataFrame, raw_col: str, prefix: str) -> pd.DataFrame:
    """Attach parsed judge score columns to df."""
    if raw_col not in df.columns:
        # keep analysis running even if a judge column is missing
        for k in SCORE_KEYS:
            df[f"{prefix}_{k}"] = 0
        return df

    parsed = df[raw_col].apply(parse_scores).add_prefix(f"{prefix}_")
    return pd.concat([df, parsed], axis=1)


def mean_quality(df: pd.DataFrame, prefix: str) -> pd.Series:
    cols = [f"{prefix}_{k}" for k in SCORE_KEYS]
    for c in cols:
        if c not in df.columns:
            df[c] = 0
    return df[cols].mean(axis=1)


# ============================================================
# Main analysis
# ============================================================

def main() -> None:
    if not INPUT.exists():
        print(f"[ERROR] Input not found: {INPUT}")
        sys.exit(1)

    df = pd.read_csv(INPUT)
    df = normalize_columns(df)

    # -------------------------
    # Parse judge scores
    # -------------------------
    df = attach_judge_scores(df, raw_col="judge_raw_llama", prefix="llama")
    df = attach_judge_scores(df, raw_col="judge_raw_mistral", prefix="mistral")
    print("Parsed scores for both judges ✔")

    # -------------------------
    # Quality per judge
    # -------------------------
    df["quality_llama"] = mean_quality(df, "llama")
    df["quality_mistral"] = mean_quality(df, "mistral")
    df["quality_avg_judges"] = df[["quality_llama", "quality_mistral"]].mean(axis=1)

    # sanity check (avoid silent parsing failure)
    if df["quality_llama"].mean() == 0 and df["quality_mistral"].mean() == 0:
        raise ValueError(
            "Both judge qualities are 0. Parsing likely failed. "
            "Check judge_raw_llama / judge_raw_mistral formatting in scores_combined.csv."
        )

    # -------------------------
    # Judge agreement
    # -------------------------
    corr = df["quality_llama"].corr(df["quality_mistral"])
    print(f"\nJudge agreement (Pearson r): {corr:.3f}")

    group_keys = ["grounding", "reasoning_flag", "constraints_flag"]

    # ============================================================
    # Best prompt per job category (per judge)
    # ============================================================
    print("\n=== BEST PROMPT PER JOB CATEGORY (LLAMA) ===")
    best_llama = (
        df.groupby(["job_category"] + group_keys, as_index=False)["quality_llama"]
          .mean()
          .sort_values("quality_llama", ascending=False)
    )
    print(best_llama.groupby("job_category", as_index=False).head(1).to_string(index=False))

    print("\n=== BEST PROMPT PER JOB CATEGORY (MISTRAL) ===")
    best_mistral = (
        df.groupby(["job_category"] + group_keys, as_index=False)["quality_mistral"]
          .mean()
          .sort_values("quality_mistral", ascending=False)
    )
    print(best_mistral.groupby("job_category", as_index=False).head(1).to_string(index=False))

    # ============================================================
    # Best prompt overall (per judge + combined)
    # ============================================================
    print("\n=== BEST PROMPT OVERALL (LLAMA) ===")
    best_overall_llama = (
        df.groupby(group_keys)["quality_llama"].mean()
          .sort_values(ascending=False)
          .head(10)
    )
    print(best_overall_llama)

    print("\n=== BEST PROMPT OVERALL (MISTRAL) ===")
    best_overall_mistral = (
        df.groupby(group_keys)["quality_mistral"].mean()
          .sort_values(ascending=False)
          .head(10)
    )
    print(best_overall_mistral)

    print("\n=== BEST PROMPT OVERALL (COMBINED JUDGES) ===")
    best_overall_combined = (
        df.groupby(group_keys)["quality_avg_judges"].mean()
          .sort_values(ascending=False)
          .head(10)
    )
    print(best_overall_combined)

    # ============================================================
    # Component effects (per judge)
    # ============================================================
    print("\n=== COMPONENT EFFECTS (LLAMA) ===")
    print("\nGrounding:")
    print(df.groupby("grounding")["quality_llama"].mean())
    print("\nReasoning:")
    print(df.groupby("reasoning_flag")["quality_llama"].mean())
    print("\nConstraints:")
    print(df.groupby("constraints_flag")["quality_llama"].mean())

    print("\n=== COMPONENT EFFECTS (MISTRAL) ===")
    print("\nGrounding:")
    print(df.groupby("grounding")["quality_mistral"].mean())
    print("\nReasoning:")
    print(df.groupby("reasoning_flag")["quality_mistral"].mean())
    print("\nConstraints:")
    print(df.groupby("constraints_flag")["quality_mistral"].mean())

    # ============================================================
    # Judge disagreements (FIXED)
    # ============================================================
    df["judge_gap"] = df["quality_llama"] - df["quality_mistral"]
    df["abs_gap"] = df["judge_gap"].abs()

    print("\n=== LARGEST JUDGE DISAGREEMENTS ===")
    top_disagree = (
        df.sort_values("abs_gap", ascending=False)
          .head(10)[[
              "job_category",
              "grounding",
              "reasoning_flag",
              "constraints_flag",
              "quality_llama",
              "quality_mistral",
              "judge_gap",
          ]]
    )
    print(top_disagree.to_string(index=False))

    # ============================================================
    # Save outputs (CSV summaries for thesis / plots)
    # ============================================================

    # Overall descriptive summary
    keep_cols = [
        "job_category", "grounding", "reasoning_flag", "constraints_flag",
        "quality_llama", "quality_mistral", "quality_avg_judges",
        "length", "skill_coverage", "tfidf_similarity", "semantic_similarity"
    ]
    for c in keep_cols:
        if c not in df.columns:
            df[c] = pd.NA

    df[keep_cols].describe(include="all").to_csv(OUTDIR / "summary_overall.csv")
    print(f"\n[OK] Wrote: {OUTDIR / 'summary_overall.csv'}")

    # Best overall tables
    (
        df.groupby(group_keys, as_index=False)["quality_llama"].mean()
          .sort_values("quality_llama", ascending=False)
          .to_csv(OUTDIR / "best_overall_per_judge_llama.csv", index=False)
    )
    (
        df.groupby(group_keys, as_index=False)["quality_mistral"].mean()
          .sort_values("quality_mistral", ascending=False)
          .to_csv(OUTDIR / "best_overall_per_judge_mistral.csv", index=False)
    )
    (
        df.groupby(group_keys, as_index=False)["quality_avg_judges"].mean()
          .sort_values("quality_avg_judges", ascending=False)
          .to_csv(OUTDIR / "best_overall_combined.csv", index=False)
    )

    print(f"[OK] Wrote: {OUTDIR / 'best_overall_per_judge_llama.csv'}")
    print(f"[OK] Wrote: {OUTDIR / 'best_overall_per_judge_mistral.csv'}")
    print(f"[OK] Wrote: {OUTDIR / 'best_overall_combined.csv'}")

    # Best per job category (top-1)
    (
        df.groupby(["job_category"] + group_keys, as_index=False)["quality_llama"].mean()
          .sort_values(["job_category", "quality_llama"], ascending=[True, False])
          .groupby("job_category", as_index=False)
          .head(1)
          .to_csv(OUTDIR / "best_per_job_category_llama.csv", index=False)
    )
    (
        df.groupby(["job_category"] + group_keys, as_index=False)["quality_mistral"].mean()
          .sort_values(["job_category", "quality_mistral"], ascending=[True, False])
          .groupby("job_category", as_index=False)
          .head(1)
          .to_csv(OUTDIR / "best_per_job_category_mistral.csv", index=False)
    )

    print(f"[OK] Wrote: {OUTDIR / 'best_per_job_category_llama.csv'}")
    print(f"[OK] Wrote: {OUTDIR / 'best_per_job_category_mistral.csv'}")

    # Component effects tables
    component_effects_llama = pd.concat([
        df.groupby("grounding", as_index=False)["quality_llama"].mean()
          .rename(columns={"grounding": "value", "quality_llama": "quality"})
          .assign(component="grounding")[["component", "value", "quality"]],
        df.groupby("reasoning_flag", as_index=False)["quality_llama"].mean()
          .rename(columns={"reasoning_flag": "value", "quality_llama": "quality"})
          .assign(component="reasoning")[["component", "value", "quality"]],
        df.groupby("constraints_flag", as_index=False)["quality_llama"].mean()
          .rename(columns={"constraints_flag": "value", "quality_llama": "quality"})
          .assign(component="constraints")[["component", "value", "quality"]],
    ], ignore_index=True)

    component_effects_mistral = pd.concat([
        df.groupby("grounding", as_index=False)["quality_mistral"].mean()
          .rename(columns={"grounding": "value", "quality_mistral": "quality"})
          .assign(component="grounding")[["component", "value", "quality"]],
        df.groupby("reasoning_flag", as_index=False)["quality_mistral"].mean()
          .rename(columns={"reasoning_flag": "value", "quality_mistral": "quality"})
          .assign(component="reasoning")[["component", "value", "quality"]],
        df.groupby("constraints_flag", as_index=False)["quality_mistral"].mean()
          .rename(columns={"constraints_flag": "value", "quality_mistral": "quality"})
          .assign(component="constraints")[["component", "value", "quality"]],
    ], ignore_index=True)

    component_effects_llama.to_csv(OUTDIR / "component_effects_llama.csv", index=False)
    component_effects_mistral.to_csv(OUTDIR / "component_effects_mistral.csv", index=False)

    print(f"[OK] Wrote: {OUTDIR / 'component_effects_llama.csv'}")
    print(f"[OK] Wrote: {OUTDIR / 'component_effects_mistral.csv'}")

    # Disagreements CSV (top 10)
    top_disagree.to_csv(OUTDIR / "judge_disagreements_top10.csv", index=False)
    print(f"[OK] Wrote: {OUTDIR / 'judge_disagreements_top10.csv'}")

    print("\nDONE ✔ Analysis complete.")
    print(f"Outputs saved in: {OUTDIR}")


if __name__ == "__main__":
    main()