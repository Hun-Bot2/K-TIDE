"""Fixed model colors from Tableau 20, shared by the W&B views and the local figures.

Each condition owns one Tableau hue pair (dark, light); M0 is the gray reference.
Order chosen so every pair of M1-M4 stays apart under color-vision deficiency
(dataviz validate_palette.js --pairs all: worst CVD dE 16.8, normal-vision dE 18.6).
The dark shade is data-v1; the light shade marks data-v2 and the BF16 pilot.
Colors follow the model, never its rank, so adding a run never repaints the others.
"""

from __future__ import annotations

import re

TABLEAU = {  # condition -> (dark, light)
    "M0": ("#7f7f7f", "#c7c7c7"),
    "M1": ("#1f77b4", "#aec7e8"),
    "M2": ("#ff7f0e", "#ffbb78"),
    "M3": ("#d62728", "#ff9896"),
    "M4": ("#17becf", "#9edae5"),
    # assignment model: the only Tableau 20 hues that keep CVD dE >= 8 against M0-M4
    # (validate_palette.js --pairs all: light green 10.3, light olive 10.3)
    "A1": ("#98df8a", "#dbdb8d"),
    # two-stage assignment models (stage 1 public pool, stage 2 assignment QA): A2 full FT, A3 LoRA.
    # light brown passes CVD dE >= 8 against all above; no Tableau 20 hue is left for an 8th model,
    # so A3's purple clashes with M1 under protanopia (dE 1.7) and relies on the bar/axis labels
    "A2": ("#c49c94", "#e7cfc9"),
    "A3": ("#9467bd", "#c5b0d5"),
    # teacher-rewrite experiment (A2 recipe): A4 paired rows as-is, A5 GPT rewrite.
    # No Tableau 20 hue left passes CVD dE >= 8 against all above; these rely on labels too
    "A4": ("#e377c2", "#f7b6d2"),
    "A5": ("#bcbd22", "#dbdb8d"),
    "EXP906": ("#8c564b", "#c49c94"),
}
DATA_VERSIONS = ("data-v1", "data-v2", "data-v3", "data-v4")
ASSIGNMENT_DATA = {
    "A1": ("asg-v1.2",),
    "A2": ("pool-v1",),
    "A3": ("pool-v1",),
    "A4": ("rwa-v1",),
    "A5": ("rwg-v1",),
    "EXP906": ("asg-v1.2",),
}
PILOT = "BF16 pilot"


def data_label(text: str) -> str | None:
    """'...colab-t4-data-v1-mxijw344' -> 'data-v1'; assignment data 'asg-v1.2' likewise."""
    found = re.search(r"(?:data|asg|pool|rwa|rwg)-v\d+(?:\.\d+)?", text)
    return found.group(0) if found else None


def model_label(condition: str, data: str | None, study_phase: str | None) -> str | None:
    """One name per trained model, shared by its training and evaluation runs (W&B group key)."""
    if condition == "M0":
        return "M0 · base model"
    if condition == "EXP906":
        return "EXP906 · asg-v1.2"
    if condition not in TABLEAU or not data:
        return None
    return f"{condition} · {data}" + (f" · {PILOT}" if study_phase == "pilot" else "")


def color(label: str) -> str:
    condition = label.split(" · ")[0]
    dark, light = TABLEAU.get(condition, ("#8c564b", "#c49c94"))
    version = data_label(label)
    number = int(re.search(r"\d+", version).group(0)) if version else 1
    return light if PILOT in label or number % 2 == 0 else dark


def known_labels() -> list[str]:
    """Every label a view may show, so new runs get their color without saving the view."""
    labels = [model_label("M0", None, None)]
    for condition in ("M1", "M2", "M3", "M4"):
        for data in DATA_VERSIONS:
            labels.append(model_label(condition, data, "controlled"))
            labels.append(model_label(condition, data, "pilot"))
    for condition, versions in ASSIGNMENT_DATA.items():
        for data in versions:
            labels.append(model_label(condition, data, "optimization"))
    return labels
