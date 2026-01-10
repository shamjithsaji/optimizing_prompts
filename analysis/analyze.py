import pandas as pd
import re

# -------------------------
# Load data
# -------------------------
df = pd.read_csv("evaluation/scores.csv")

# -------------------------
# Normalize prompt component column names
# -------------------------
if "reasoning_flag" not in df.columns and "reasoning" in df.columns:
    df = df.rename(columns={"reasoning": "reasoning_flag"})

if "constraints_flag" not in df.columns and "constraints" in df.columns:
    df = df.rename(columns={"constraints": "constraints_flag"})

# Sanity check
required = ["job_category", "grounding", "reasoning_flag", "constraints_flag"]
for col in required:
    if col not in df.columns:
        raise ValueError(f"Missing required column: {col}")

# -------------------------
# Parse LLM-as-a-Judge scores
# -------------------------
def parse_scores(text):
    scores = dict(re.findall(r"(relevance|completeness|reasoning|alignment)=(\d)", str(text)))
    return pd.Series({k: int(v) for k, v in scores.items()})

score_cols = df["judge_raw"].apply(parse_scores)
df = pd.concat([df, score_cols], axis=1)

# -------------------------
# Composite quality score
# -------------------------
df["quality"] = df[["relevance", "completeness", "reasoning", "alignment"]].mean(axis=1)

print("Parsed judge scores ✔")

# -------------------------
# Best prompt per job category
# -------------------------
print("\n=== BEST PROMPT PER JOB CATEGORY ===")

best_per_job = (
    df.groupby(["job_category", "grounding", "reasoning_flag", "constraints_flag"])
      .quality.mean()
      .reset_index()
      .sort_values("quality", ascending=False)
)

print(best_per_job.groupby("job_category").head(1))

# -------------------------
# Best prompt overall
# -------------------------
print("\n=== BEST PROMPT OVERALL ===")

best_overall = (
    df.groupby(["grounding", "reasoning_flag", "constraints_flag"])
      .quality.mean()
      .sort_values(ascending=False)
)

print(best_overall.head())

# -------------------------
# Component effects
# -------------------------
print("\n=== COMPONENT EFFECTS ===")

print("\nGrounding:")
print(df.groupby("grounding").quality.mean())

print("\nReasoning:")
print(df.groupby("reasoning_flag").quality.mean())

print("\nConstraints:")
print(df.groupby("constraints_flag").quality.mean())

# -------------------------
# Interaction effect
# -------------------------
print("\n=== GROUNDING × REASONING INTERACTION ===")

interaction = (
    df.groupby(["grounding", "reasoning_flag"])
      .quality.mean()
      .reset_index()
)

print(interaction)
