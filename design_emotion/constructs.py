"""Single source of truth for variable codes, names, groups, and outcome order."""

from __future__ import annotations

DIMENSIONS: tuple[str, ...] = ("D1", "D2", "D3", "D4", "D5", "D6")

DIMENSION_NAMES: dict[str, str] = {
    "D1": "Local materials and texture",
    "D2": "Color, light, and vegetation composition",
    "D3": "Multisensory environmental design",
    "D4": "Local cultural symbols and visual identity",
    "D5": "Historical memory and productive-life narrative",
    "D6": "Participatory cultural experience space",
}

SHORT_NAMES: dict[str, str] = {
    "D1": "Materials and texture",
    "D2": "Color, light, vegetation",
    "D3": "Multisensory design",
    "D4": "Symbols and identity",
    "D5": "Historical narrative",
    "D6": "Participatory space",
}

SENSORY = "sensory"
NARRATIVE = "narrative"

GROUPS: dict[str, str] = {
    "D1": SENSORY,
    "D2": SENSORY,
    "D3": SENSORY,
    "D4": NARRATIVE,
    "D5": NARRATIVE,
    "D6": NARRATIVE,
}

GROUP_LABELS: dict[str, str] = {
    SENSORY: "Sensory-aesthetic",
    NARRATIVE: "Meaning-narrative",
}

GROUP_SHORT: dict[str, str] = {SENSORY: "Sensory", NARRATIVE: "Narrative"}

MEDIATOR = "EPI"
MEDIATOR_NAME = "Expressed place identity"

# Ordered by how far each depends on a cultivated relation to the place.
OUTCOMES: tuple[str, ...] = ("nostalgia", "immersion", "restoration", "pleasure")

OUTCOME_NAMES: dict[str, str] = {o: o.capitalize() for o in OUTCOMES}

BINARY_VARS: tuple[str, ...] = DIMENSIONS + (MEDIATOR,)
GRADED_VARS: tuple[str, ...] = OUTCOMES
ANNOTATED_VARS: tuple[str, ...] = BINARY_VARS + GRADED_VARS

VISUAL_DIMENSIONS: tuple[str, ...] = ("D1", "D2", "D3")

PLATFORMS: tuple[str, ...] = ("ctrip", "mafengwo", "dianping")

PLATFORM_NAMES: dict[str, str] = {"ctrip": "Ctrip", "mafengwo": "Mafengwo", "dianping": "Dianping"}

EPI_CRITERIA: tuple[str, ...] = ("familiarity", "memory", "return", "self_definition")

EPI_CRITERIA_NAMES: dict[str, str] = {
    "familiarity": "Familiarity or closeness to the place",
    "memory": "Link to personal experience or memory",
    "return": "Intention to return or to recommend",
    "self_definition": "Explicit self-definitional linkage",
}

# Nine candidate dimensions entering the expert review; the first six are D1-D6.
CANDIDATES: tuple[str, ...] = DIMENSIONS + ("C7", "C8", "C9")

CANDIDATE_NAMES: dict[str, str] = {
    **DIMENSION_NAMES,
    "C7": "General spatial scale and openness",
    "C8": "Richness of commercial service facilities",
    "C9": "Intensity of activity programming and operation",
}


def dims_in_group(group: str) -> list[str]:
    """Return the dimension codes belonging to a theoretical group."""
    return [d for d in DIMENSIONS if GROUPS[d] == group]


def var_label(v: str) -> str:
    """Display label for a dimension, the mediator, or an outcome."""
    if v in SHORT_NAMES:
        return f"{v} {SHORT_NAMES[v]}"
    if v == MEDIATOR:
        return MEDIATOR_NAME
    return OUTCOME_NAMES[v]
