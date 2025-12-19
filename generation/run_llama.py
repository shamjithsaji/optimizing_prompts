import subprocess
import csv
from pathlib import Path
from build_prompt import build_prompt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "generation" / "outputs" / "responses.csv"

# Example questions (Phase 1 dev set)
questions = [
    (1, "How can a data analyst transition into a data scientist role?"),
    (2, "What skills are required for a software engineer to move into management?")
]

# Example grounding text (placeholder)
GROUNDING_TEXT = """
Relevant career data:
Job Role: Data Scientist
- Python
- Machine Learning
- Statistics
"""

def run_llama(prompt):
    result = subprocess.run(
        ["ollama", "run", "llama3.2:3b"],
        input=prompt,
        text=True,
        capture_output=True
    )
    return result.stdout.strip()

with open(OUT, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["question_id", "grounding", "response"])

    for qid, question in questions:
        # Grounding OFF
        prompt = build_prompt(question, grounding=False)
        resp = run_llama(prompt)
        writer.writerow([qid, "off", resp])

        # Grounding ON
        prompt = build_prompt(question, grounding_text=GROUNDING_TEXT, grounding=True)
        resp = run_llama(prompt)
        writer.writerow([qid, "on", resp])

print("DONE ✔ Responses saved to:", OUT)
