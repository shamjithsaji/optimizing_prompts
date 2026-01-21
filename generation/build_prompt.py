from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMP = ROOT / "prompts" / "components"


def load(name: str) -> str:
    return (COMP / name).read_text().strip()


def build_prompt(
    question: str,
    grounding_mode: str,   # "OFF", "ONET", "ESCO"
    grounding_text: str,
    reasoning: int,
    constraints: int,
    emotion: int,
) -> str:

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
        parts.append(grounding_text)

    # ---- C6: Constraints ----
    parts.append(
        load("C6_constraints_on.txt") if constraints else load("C6_constraints_off.txt")
    )

    # ---- C4: Reasoning ----
    parts.append(
        load("C4_reasoning_on.txt") if reasoning else load("C4_reasoning_off.txt")
    )

   # ---- C8: Emotion (stimulus-based) ----
    if emotion == "EP01":
        parts.append(load("C8_emotion_EP01.txt"))
    elif emotion == "EP02":
        parts.append(load("C8_emotion_EP02.txt"))
    else:
        parts.append(load("C8_emotion_off.txt"))


    # ---- Fixed output + style ----
    parts.extend([
        load("C5_output.txt"),
        load("C7_style.txt"),
        f"\nQuestion:\n{question}"
    ])

    return "\n\n".join(parts)
