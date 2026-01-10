import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ESCO_DIR = ROOT / "data" / "esco" / "esco_db"

# Load correct ESCO files
occupations = pd.read_csv(ESCO_DIR / "occupations_en.csv")
skills = pd.read_csv(ESCO_DIR / "skills_en.csv")
relations = pd.read_csv(ESCO_DIR / "occupationSkillRelations_en.csv")

# Select needed columns
occupations = occupations[["conceptUri", "preferredLabel"]]
skills = skills[["conceptUri", "preferredLabel"]]
relations = relations[["occupationUri", "skillUri"]]

# Join
tmp = relations.merge(
    occupations, left_on="occupationUri", right_on="conceptUri"
)
final = tmp.merge(
    skills, left_on="skillUri", right_on="conceptUri"
)

# Clean output
final = final[["preferredLabel_x", "preferredLabel_y"]].drop_duplicates()
final.columns = ["occupation", "skill"]
final["source"] = "ESCO"

# Save
OUT = ROOT / "data" / "esco" / "esco_occupation_skills.csv"
final.to_csv(OUT, index=False)

print("DONE ✔")
print("Rows:", len(final))
print("Saved to:", OUT)