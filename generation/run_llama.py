import pandas as pd
import subprocess
from pathlib import Path
from build_prompt import build_prompt

ROOT = Path(__file__).resolve().parents[1]

questions = pd.read_csv(ROOT / "data/questions/dev_questions.csv")
onet = pd.read_csv(ROOT / "data/onet/onet_occupation_skills.csv")
esco = pd.read_csv(ROOT / "data/esco/esco_occupation_skills.csv")

OUT = ROOT / "generation/outputs.csv"

def retrieve_skills(df):
    return "\n".join(df["skill"].dropna().unique()[:10])

def run_llama(prompt):
    result = subprocess.run(
        ["ollama", "run", "llama3.2:3b"],
        input=prompt,
        text=True,
        capture_output=True
    )
    return result.stdout.strip()

rows = []

for _, q in questions.iterrows():
    for grounding in ["OFF", "ONET", "ESCO"]:
        for reasoning in [0, 1]:
            for constraints in [0, 1]:

                if grounding == "ONET":
                    gtext = retrieve_skills(onet)
                elif grounding == "ESCO":
                    gtext = retrieve_skills(esco)
                else:
                    gtext = ""

                prompt = build_prompt(
                    q.question_text,
                    gtext,
                    grounding != "OFF",
                    reasoning,
                    constraints
                )

                response = run_llama(prompt)

                rows.append({
                    "question_id": q.question_id,
                    "job_category": q.job_category,
                    "grounding": grounding,
                    "reasoning": reasoning,
                    "constraints": constraints,
                    "response": response
                })

pd.DataFrame(rows).to_csv(OUT, index=False)
print("DONE ✔ Generated responses:", len(rows))
