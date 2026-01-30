from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMP = ROOT / "prompts" / "components"


def load(name: str) -> str:
    """Load a prompt component file safely."""
    path = COMP / name
    if not path.exists():
        raise FileNotFoundError(f"Prompt component not found: {path}")
    return path.read_text(encoding="utf-8").strip()


def build_prompt(
    question: str,
    grounding_mode: str,   # "OFF", "ONET", "ESCO"
    grounding_text: str,
    reasoning: int,        # 0 = off, 1 = on
    constraints: int,      # 0 = off, 1 = on
    emotion: int,          # 0 = off, 1 = on
) -> str:
    """Builds a modular prompt from experimental components."""

    parts = [
        load("C1_role.txt"),
        load("C2_task.txt"),
    ]

    # ---- C3: Grounding (categorical, explicit) ----
    if grounding_mode == "OFF":
        parts.append(load("C3_grounding_off.txt"))
    else:
        parts.append(load("C3_grounding_on.txt"))
        parts.append(f"Grounding source: {grounding_mode}")
        parts.append(grounding_text.strip())

    # ---- C6: Constraints ----
    parts.append(
        load("C6_constraints_on.txt") if constraints else load("C6_constraints_off.txt")
    )

    # ---- C4: Reasoning ----
    parts.append(
        load("C4_reasoning_on.txt") if reasoning else load("C4_reasoning_off.txt")
    )

    # ---- C8: Emotion (stimulus-based) ----
    parts.append(
        load("C8_emotion_on.txt") if emotion else load("C8_emotion_off.txt")
    )

    # ---- Fixed output + style ----
    parts.extend([
        load("C5_output.txt"),
        load("C7_style.txt"),
        f"\nQuestion:\n{question.strip()}",
    ])

    return "\n\n".join(parts)
