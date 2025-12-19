from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMP_DIR = ROOT / "prompts" / "components"

def load(name):
    p = COMP_DIR / name
    return p.read_text().strip() if p.exists() else ""

def build_prompt(question, grounding_text="", grounding=False):
    parts = [
        load("role_career_advisor.txt"),
        load("task_career_guidance.txt"),
    ]

    if grounding:
        parts.append(load("grounding_on.txt"))
        parts.append(grounding_text)
        parts.append(load("constraints_dataset.txt"))
    else:
        parts.append(load("grounding_off.txt"))

    parts.append(load("reasoning_structured.txt"))
    parts.append(load("output_structured.txt"))

    parts.append(f"\nQuestion:\n{question}")

    return "\n\n".join([p for p in parts if p])
