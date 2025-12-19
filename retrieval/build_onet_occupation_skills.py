import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ONET_DIR = ROOT / "data" / "onet" / "onet_db"
TEXT_DIR = [p for p in ONET_DIR.iterdir() if p.is_dir() and p.name.endswith("_text")][0]

# Load files
occupation = pd.read_csv(TEXT_DIR / "Occupation Data.txt", sep="\t")
skills = pd.read_csv(TEXT_DIR / "Skills.txt", sep="\t")

# Select required columns
occupation = occupation[["O*NET-SOC Code", "Title"]]
skills = skills[["O*NET-SOC Code", "Element Name"]]

# Join directly on occupation code
final = skills.merge(occupation, on="O*NET-SOC Code", how="inner")

# Clean output
final = final[["Title", "Element Name"]].drop_duplicates()
final.columns = ["occupation", "skill"]
final["source"] = "O*NET"

# Save
OUT = ROOT / "data" / "onet" / "onet_occupation_skills.csv"
final.to_csv(OUT, index=False)

print("DONE ✔")
print("Rows:", len(final))
print("Saved to:", OUT)
