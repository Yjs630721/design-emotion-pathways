"""Prompt construction from the coding manual."""

from __future__ import annotations

from design_emotion.constructs import ANNOTATED_VARS


def build_system_prompt(codebook: dict) -> str:
    """Render the fixed system prompt: instructions plus, for every variable, definition, examples, and borderline rule."""
    lines = [codebook["instructions"].strip(), ""]
    for key in ANNOTATED_VARS:
        v = codebook["variables"][key]
        scale = "0 or 1" if v["type"] == "binary" else "0, 1, 2, or 3"
        lines.append(f"[{key}] {v['name']} ({scale})")
        lines.append(f"Definition: {v['definition']}")
        lines.append("Positive examples: " + " | ".join(v["positive"]))
        lines.append("Negative examples: " + " | ".join(v["negative"]))
        lines.append(f"Borderline rule: {v['borderline']}")
        lines.append("")
    lines.append("Output keys: " + ", ".join(ANNOTATED_VARS))
    return "\n".join(lines)


def build_user_prompt(text: str) -> str:
    """Only the post text is sent; destination name, platform, and posting date are withheld."""
    return f"Post:\n{text}"


def check_codebook(codebook: dict) -> None:
    """Validate that every variable has a definition, three positive and three negative examples, and a rule."""
    for key in ANNOTATED_VARS:
        if key not in codebook["variables"]:
            raise ValueError(f"codebook lacks variable {key}")
        v = codebook["variables"][key]
        for field in ("type", "name", "definition", "borderline"):
            if not v.get(field):
                raise ValueError(f"codebook variable {key} lacks {field}")
        if len(v["positive"]) != 3 or len(v["negative"]) != 3:
            raise ValueError(f"codebook variable {key} needs three positive and three negative examples")
