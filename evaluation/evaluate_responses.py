import csv
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INP = ROOT / "generation" / "outputs" / "responses.csv"
OUT = ROOT / "evaluation" / "scores.csv"

JUDGE_PROMPT = """You are an impartial evaluator of career guidance answers.
Score the answer from 1 (poor) to 5 (excellent) on:
- Relevance
- Completeness
- Reasoning quality
- Dataset alignment

Return ONLY a single line:
relevance=<n>, completeness=<n>, reasoning=<n>, alignment=<n>
"""

def run_llama(prompt):
    r = subprocess.run(
        ["ollama", "run", "llama3.2:3b"],
        input=prompt,
        text=True,
        capture_output=True
    )
    return r.stdout.strip()

def simple_metrics(text):
    words = text.split()
    return {
        "length": len(words),
        "unique_words": len(set(words)),
    }

with open(INP, newline="", encoding="utf-8") as fin, \
     open(OUT, "w", newline="", encoding="utf-8") as fout:

    reader = csv.DictReader(fin)
    fieldnames = reader.fieldnames + [
        "judge_relevance", "judge_completeness",
        "judge_reasoning", "judge_alignment",
        "length", "unique_words"
    ]
    writer = csv.DictWriter(fout, fieldnames=fieldnames)
    writer.writeheader()

    for row in reader:
        judge_input = (
            JUDGE_PROMPT
            + "\nQuestion:\n" + row.get("question", "")
            + "\nAnswer:\n" + row["response"]
        )
        score_text = run_llama(judge_input)

        scores = {
            k.strip(): v.strip()
            for k, v in (p.split("=") for p in score_text.replace(" ", "").split(",") if "=" in p)
        }

        metrics = simple_metrics(row["response"])

        row.update({
            "judge_relevance": scores.get("relevance", ""),
            "judge_completeness": scores.get("completeness", ""),
            "judge_reasoning": scores.get("reasoning", ""),
            "judge_alignment": scores.get("alignment", ""),
            "length": metrics["length"],
            "unique_words": metrics["unique_words"],
        })

        writer.writerow(row)

print("DONE ✔ Scores saved to:", OUT)
