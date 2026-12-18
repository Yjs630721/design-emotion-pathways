"""Robustness of the indirect effects under the five checks used for the direct effects.

For the main model and each check (three single-platform subsamples, the photograph subsample
with continuous visual D1-D3, dictionary-based outcomes), refit path a and the four outcome
models and report, over the 24 dimension-outcome indirect effects: how many are positive,
how many have delta-method intervals excluding zero, how many of the nine narrative-sensory
pairs keep the narrative dimension's larger path a, and the ratio of group-mean path a.

Inputs: processed analysis tables (entries_annotated, visual_entry, emotion_dictionary).
Outputs in --out: result.csv (long, one row per check x outcome x dimension), table.md.

    python experiments/exp_tableS5_indirect_robustness.py --data real --out outputs/exp_indirect_robustness
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from design_emotion.constructs import DIMENSIONS, GROUPS, NARRATIVE, SENSORY
from design_emotion.data.loaders import load_analysis_frame
from design_emotion.estimation.mediation import ModelSpec, fit_mediation
from design_emotion.estimation.robustness import apply_check
from design_emotion.utils.config import REPO_ROOT, load_config
from design_emotion.utils.io import ensure_dir, to_markdown
from design_emotion.utils.seed import set_seed


def summarize(name: str, fit) -> dict:
    e = fit.effects
    a = fit.path_a.set_index("dimension")["coef"]
    narr = [d for d in DIMENSIONS if GROUPS[d] == NARRATIVE]
    sens = [d for d in DIMENSIONS if GROUPS[d] == SENSORY]
    pairs = sum(a[n] > a[s] for n in narr for s in sens)
    return {
        "Check": name,
        "n": int(fit.a_model.n_obs),
        "Indirect > 0": f"{int((e.indirect > 0).sum())}/24",
        "CI excludes 0": f"{int(((e.ci_low > 0) | (e.ci_high < 0)).sum())}/24",
        "Narrative a > sensory a": f"{pairs}/9",
        "Group-mean a, N/S": f"{a[narr].mean() / a[sens].mean():.2f}",
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/main.yaml")
    p.add_argument("--data", choices=["synthetic", "real"], default=None)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", default="outputs/exp_indirect_robustness")
    args = p.parse_args()
    set_seed(args.seed)
    cfg = load_config(args.config, data=args.data)
    out = ensure_dir(Path(args.out) if Path(args.out).is_absolute() else REPO_ROOT / args.out)
    df = load_analysis_frame(cfg, visual=True, dictionary=True)
    spec = ModelSpec.from_config(cfg)
    rows, long = [], []
    main_fit = fit_mediation(df, spec)
    rows.append(summarize("Main model", main_fit))
    long.append(main_fit.effects.assign(check="Main model"))
    for path in cfg["robustness"]:
        check = yaml.safe_load(open(REPO_ROOT / path, encoding="utf-8"))
        sub, cspec = apply_check(df, spec, check)
        fit = fit_mediation(sub, cspec)
        label = check["label"] + (" (a for D1-D3 per SD)" if "dimension_columns" in check else "")
        rows.append(summarize(label, fit))
        long.append(fit.effects.assign(check=check["label"]))
    pd.concat(long, ignore_index=True).to_csv(out / "result.csv", index=False)
    table = pd.DataFrame(rows)
    (out / "table.md").write_text(to_markdown(table), encoding="utf-8")
    print(to_markdown(table))


if __name__ == "__main__":
    main()
