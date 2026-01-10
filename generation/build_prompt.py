from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMP = ROOT / "prompts" / "components"

def load(name):
    return (COMP / name).read_text().strip()

def build_prompt(question, grounding_text,
                 grounding, reasoning, constraints):

    parts = [
        load("C1_role.txt"),
        load("C2_task.txt"),
        load("C3_grounding_on.txt") if grounding else load("C3_grounding_off.txt"),
    ]

    if grounding:
        parts.append(grounding_text)

    parts.append(
        load("C6_constraints_on.txt") if constraints else load("C6_constraints_off.txt")
    )

    parts.append(
        load("C4_reasoning_on.txt") if reasoning else load("C4_reasoning_off.txt")
    )

    parts.extend([
        load("C5_output.txt"),
        load("C7_style.txt"),
        f"\nQuestion:\n{question}"
    ])

    return "\n\n".join(parts)
