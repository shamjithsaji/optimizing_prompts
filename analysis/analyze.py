# import pandas as pd
# import re

# # -------------------------
# # Load data
# # -------------------------
# df = pd.read_csv("evaluation/scores.csv")

# # -------------------------
# # Normalize prompt component column names
# # -------------------------
# if "reasoning_flag" not in df.columns and "reasoning" in df.columns:
#     df = df.rename(columns={"reasoning": "reasoning_flag"})

# if "constraints_flag" not in df.columns and "constraints" in df.columns:
#     df = df.rename(columns={"constraints": "constraints_flag"})

# # Sanity check
# required = ["job_category", "grounding", "reasoning_flag", "constraints_flag"]
# for col in required:
#     if col not in df.columns:
#         raise ValueError(f"Missing required column: {col}")

# # -------------------------
# # Parse LLM-as-a-Judge scores
# # -------------------------
# def parse_scores(text):
#     scores = dict(re.findall(r"(relevance|completeness|reasoning|alignment)=(\d)", str(text)))
#     return pd.Series({k: int(v) for k, v in scores.items()})

# score_cols = df["judge_raw"].apply(parse_scores)
# df = pd.concat([df, score_cols], axis=1)

# # -------------------------
# # Composite quality score
# # -------------------------
# df["quality"] = df[["relevance", "completeness", "reasoning", "alignment"]].mean(axis=1)

# print("Parsed judge scores ✔")

# # -------------------------
# # Best prompt per job category
# # -------------------------
# print("\n=== BEST PROMPT PER JOB CATEGORY ===")

# best_per_job = (
#     df.groupby(["job_category", "grounding", "reasoning_flag", "constraints_flag"])
#       .quality.mean()
#       .reset_index()
#       .sort_values("quality", ascending=False)
# )

# print(best_per_job.groupby("job_category").head(1))

# # -------------------------
# # Best prompt overall
# # -------------------------
# print("\n=== BEST PROMPT OVERALL ===")

# best_overall = (
#     df.groupby(["grounding", "reasoning_flag", "constraints_flag"])
#       .quality.mean()
#       .sort_values(ascending=False)
# )

# print(best_overall.head())

# # -------------------------
# # Component effects
# # -------------------------
# print("\n=== COMPONENT EFFECTS ===")

# print("\nGrounding:")
# print(df.groupby("grounding").quality.mean())

# print("\nReasoning:")
# print(df.groupby("reasoning_flag").quality.mean())

# print("\nConstraints:")
# print(df.groupby("constraints_flag").quality.mean())

# # -------------------------
# # Interaction effect
# # -------------------------
# print("\n=== GROUNDING × REASONING INTERACTION ===")

# interaction = (
#     df.groupby(["grounding", "reasoning_flag"])
#       .quality.mean()
#       .reset_index()
# )

# print(interaction)
import pandas as pd
import re

# -------------------------
# Load MULTI-LLM scores
# -------------------------
df = pd.read_csv("evaluation/scoresNewMultiLLM.csv")

# -------------------------
# Normalize column names
# -------------------------
if "reasoning_flag" not in df.columns and "reasoning" in df.columns:
    df = df.rename(columns={"reasoning": "reasoning_flag"})

if "constraints_flag" not in df.columns and "constraints" in df.columns:
    df = df.rename(columns={"constraints": "constraints_flag"})

required = ["job_category", "grounding", "reasoning_flag", "constraints_flag"]
for col in required:
    if col not in df.columns:
        raise ValueError(f"Missing required column: {col}")

# -------------------------
# Parse judge scores
# -------------------------
def parse_scores(text):
    scores = dict(
        re.findall(
            r"(relevance|completeness|reasoning|alignment)=(\d)",
            str(text)
        )
    )
    return pd.Series({k: int(v) for k, v in scores.items()})

# Parse LLaMA scores
llama = df["judge_raw_llama"].apply(parse_scores)
llama = llama.add_prefix("llama_")

# Parse Mistral scores
mistral = df["judge_raw_mistral"].apply(parse_scores)
mistral = mistral.add_prefix("mistral_")

df = pd.concat([df, llama, mistral], axis=1)

print("Parsed scores for both judges ✔")

# -------------------------
# Quality per judge
# -------------------------
df["quality_llama"] = df[
    ["llama_relevance", "llama_completeness", "llama_reasoning", "llama_alignment"]
].mean(axis=1)

df["quality_mistral"] = df[
    ["mistral_relevance", "mistral_completeness", "mistral_reasoning", "mistral_alignment"]
].mean(axis=1)

# -------------------------
# Judge agreement (global)
# -------------------------
corr = df["quality_llama"].corr(df["quality_mistral"])
print(f"\nJudge agreement (Pearson r): {corr:.3f}")

# -------------------------
# Best prompt per job category (PER JUDGE)
# -------------------------
print("\n=== BEST PROMPT PER JOB CATEGORY (LLAMA) ===")

best_llama = (
    df.groupby(["job_category", "grounding", "reasoning_flag", "constraints_flag"])
      .quality_llama.mean()
      .reset_index()
      .sort_values("quality_llama", ascending=False)
)

print(best_llama.groupby("job_category").head(1))


print("\n=== BEST PROMPT PER JOB CATEGORY (MISTRAL) ===")

best_mistral = (
    df.groupby(["job_category", "grounding", "reasoning_flag", "constraints_flag"])
      .quality_mistral.mean()
      .reset_index()
      .sort_values("quality_mistral", ascending=False)
)

print(best_mistral.groupby("job_category").head(1))

# -------------------------
# Best prompt overall (PER JUDGE)
# -------------------------
print("\n=== BEST PROMPT OVERALL (LLAMA) ===")
print(
    df.groupby(["grounding", "reasoning_flag", "constraints_flag"])
      .quality_llama.mean()
      .sort_values(ascending=False)
      .head()
)

print("\n=== BEST PROMPT OVERALL (MISTRAL) ===")
print(
    df.groupby(["grounding", "reasoning_flag", "constraints_flag"])
      .quality_mistral.mean()
      .sort_values(ascending=False)
      .head()
)

# -------------------------
# Component effects (PER JUDGE)
# -------------------------
print("\n=== COMPONENT EFFECTS (LLAMA) ===")

print("\nGrounding:")
print(df.groupby("grounding").quality_llama.mean())

print("\nReasoning:")
print(df.groupby("reasoning_flag").quality_llama.mean())

print("\nConstraints:")
print(df.groupby("constraints_flag").quality_llama.mean())


print("\n=== COMPONENT EFFECTS (MISTRAL) ===")

print("\nGrounding:")
print(df.groupby("grounding").quality_mistral.mean())

print("\nReasoning:")
print(df.groupby("reasoning_flag").quality_mistral.mean())

print("\nConstraints:")
print(df.groupby("constraints_flag").quality_mistral.mean())

# -------------------------
# Judge disagreement analysis
# -------------------------
df["judge_gap"] = df["quality_llama"] - df["quality_mistral"]

print("\n=== LARGEST JUDGE DISAGREEMENTS ===")
print(
    df[[
        "job_category",
        "grounding",
        "reasoning_flag",
        "constraints_flag",
        "quality_llama",
        "quality_mistral",
        "judge_gap"
    ]]
    .sort_values("judge_gap", key=abs, ascending=False)
    .head(10)
)
