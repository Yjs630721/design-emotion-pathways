"""Assemble the reported tables (Markdown + CSV in outputs/tables); file names follow the reported numbering."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from design_emotion.constructs import (
    CANDIDATE_NAMES,
    DIMENSION_NAMES,
    DIMENSIONS,
    GROUP_LABELS,
    GROUP_SHORT,
    OUTCOME_NAMES,
    OUTCOMES,
)
from design_emotion.utils.cli import base_parser, setup
from design_emotion.utils.config import resolve_resource
from design_emotion.utils.io import read_csv, read_json, write_table

log = logging.getLogger("make_tables")


def fmt_p(p: float) -> str:
    """Format p values: three decimals, four below 0.01, scientific below 0.001."""
    if p < 0.001:
        mant, exp = f"{p:.1e}".split("e")
        return f"{mant}e{int(exp)}"
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.3f}"


def table6_dimension_structure(out: Path, cfg: dict) -> pd.DataFrame:
    """Dimension structure: definition, group, CVR / agreement."""
    cvr = read_csv(out / "panel" / "cvr.csv").set_index("candidate")
    grp = read_csv(out / "panel" / "group_agreement.csv").set_index("dimension")
    book = resolve_resource(cfg.get("codebook"), "codebook")["variables"]
    rows = []
    for d in DIMENSIONS:
        rows.append(
            {
                "Dimension": f"{d} {DIMENSION_NAMES[d]}",
                "Definition": book[d]["definition"],
                "Group": GROUP_LABELS[grp.loc[d, "group"]],
                "CVR / Agreement": f"{cvr.loc[d, 'cvr']:.3f} / {100 * grp.loc[d, 'agreement']:.1f}%",
            }
        )
    discarded = [f"{CANDIDATE_NAMES[c]} (CVR = {cvr.loc[c, 'cvr']:.3f})" for c in cvr.index if not cvr.loc[c, "retained"]]
    (out / "tables" / "table6_discarded.txt").write_text("\n".join(discarded) + "\n", encoding="utf-8")
    return pd.DataFrame(rows)


def table1_descriptives(out: Path) -> pd.DataFrame:
    """Descriptive statistics and Spearman correlations."""
    return read_csv(out / "results" / "descriptives.csv")


def table2_reliability(out: Path) -> pd.DataFrame:
    """Annotation reliability on the validation sample."""
    df = read_csv(out / "validation" / "reliability.csv")
    return pd.DataFrame(
        {
            "Variable": df["Variable"],
            "Agreement": df["Agreement"].map(lambda v: f"{v:.1f}%"),
            "Model kappa": df["Model kappa"].round(3),
            "Coder kappa": df["Coder kappa"].round(3),
        }
    )


def table3_identity_validation(out: Path) -> pd.DataFrame:
    """Blind validation of expressed place identity."""
    df = read_csv(out / "validation" / "identity_validation.csv")
    return pd.DataFrame(
        {
            "Criterion": df["Criterion"],
            "Present": df["Present"].map(lambda v: f"{v:.1f}%"),
            "Absent": df["Absent"].map(lambda v: f"{v:.1f}%"),
            "Coder kappa": df["Coder kappa"].round(3),
        }
    )


def table4_paths(res: Path) -> pd.DataFrame:
    """Path a (log-odds) and path b (outcome scale) side by side."""
    a = read_csv(res / "path_a.csv")
    b = read_csv(res / "path_b.csv")
    rows = []
    for i in range(len(a)):
        row = {"Dimension": a.loc[i, "dimension"], "a Coef.": f"{a.loc[i, 'coef']:.3f}", "a SE": f"{a.loc[i, 'se']:.3f}", "a p": fmt_p(a.loc[i, "p"])}
        if i < len(b):
            row.update({"Outcome": OUTCOME_NAMES[b.loc[i, "outcome"]], "b Coef.": f"{b.loc[i, 'coef']:.3f}", "b SE": f"{b.loc[i, 'se']:.3f}", "b p": fmt_p(b.loc[i, "p"])})
        else:
            row.update({"Outcome": "", "b Coef.": "", "b SE": "", "b p": ""})
        rows.append(row)
    return pd.DataFrame(rows)


def table5_effects(res: Path) -> pd.DataFrame:
    """Direct and indirect effects by outcome with Holm-adjusted p and VIF."""
    e = read_csv(res / "effects.csv")
    rows = []
    for o in OUTCOMES:
        rows.append({"Code": f"Outcome: {o}", "Group": "", "Direct, c'": "", "SE": "", "p": "", "p_adj": "", "Indirect [95% CI]": "", "VIF": ""})
        for _, r in e.loc[e["outcome"] == o].iterrows():
            rows.append(
                {
                    "Code": r["dimension"],
                    "Group": GROUP_SHORT[r["group"]],
                    "Direct, c'": f"{r['direct']:.3f}",
                    "SE": f"{r['direct_se']:.3f}",
                    "p": fmt_p(r["p"]),
                    "p_adj": fmt_p(r["p_adj"]),
                    "Indirect [95% CI]": f"{r['indirect']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]",
                    "VIF": f"{r['vif']:.2f}",
                }
            )
    return pd.DataFrame(rows)


def group_comparison(res: Path) -> pd.DataFrame:
    """Group means, ratios, and bootstrap BC intervals of the group differences."""
    gm = read_csv(res / "group_means.csv").set_index("outcome")
    gd = read_csv(res / "group_differences.csv").set_index("statistic")
    rows = []
    for o in OUTCOMES:
        di, dd = gd.loc[f"diff_indirect_{o}"], gd.loc[f"diff_direct_{o}"]
        rows.append(
            {
                "Outcome": OUTCOME_NAMES[o],
                "Indirect, narrative": round(gm.loc[o, "indirect_narrative"], 3),
                "Indirect, sensory": round(gm.loc[o, "indirect_sensory"], 3),
                "Indirect ratio": round(gm.loc[o, "indirect_ratio"], 2),
                "Indirect difference [BC 95%]": f"{di['estimate']:.3f} [{di['ci_low']:.3f}, {di['ci_high']:.3f}]",
                "Direct, sensory": round(gm.loc[o, "direct_sensory"], 3),
                "Direct, narrative": round(gm.loc[o, "direct_narrative"], 3),
                "Direct ratio": round(gm.loc[o, "direct_ratio"], 2),
                "Direct difference [BC 95%]": f"{dd['estimate']:.3f} [{dd['ci_low']:.3f}, {dd['ci_high']:.3f}]",
            }
        )
    da = gd.loc["diff_a"]
    rows.append({"Outcome": "Path a (all outcomes)", "Indirect difference [BC 95%]": f"{da['estimate']:.3f} [{da['ci_low']:.3f}, {da['ci_high']:.3f}]"})
    return pd.DataFrame(rows)


def tableS1_probe_check(out: Path) -> pd.DataFrame:
    """Probe blind check on top and bottom images."""
    return read_csv(out / "validation" / "probe_check.csv")


def tableS2_icc_fit(res: Path) -> pd.DataFrame:
    """Intraclass correlations of the unconditional models and ML fit statistics of the outcome models."""
    icc = read_csv(res / "icc.csv").set_index("variable")
    lrt = read_csv(res / "lrt.csv").set_index("outcome")
    rows = []
    for o in OUTCOMES:
        ll, k, n = lrt.loc[o, "loglik_partial"], lrt.loc[o, "n_params"], lrt.loc[o, "n_obs"]
        rows.append(
            {
                "Outcome": OUTCOME_NAMES[o],
                "ICC": f"{icc.loc[o, 'icc']:.3f}",
                "Destination variance": f"{icc.loc[o, 'between_var']:.3f}",
                "Residual variance": f"{icc.loc[o, 'within_var']:.3f}",
                "Log-likelihood": f"{ll:.2f}",
                "AIC": f"{2 * k - 2 * ll:.2f}",
                "BIC": f"{k * np.log(n) - 2 * ll:.2f}",
            }
        )
    return pd.DataFrame(rows)


def tableS3_lrt(res: Path) -> pd.DataFrame:
    """Partial vs full mediation likelihood ratio."""
    df = read_csv(res / "lrt.csv")
    df["outcome"] = df["outcome"].map(lambda v: OUTCOME_NAMES.get(v, "Pooled"))
    df["p"] = df["p"].map(fmt_p)
    df = df.drop(columns=["n_params", "n_obs"])
    return df.rename(columns={"outcome": "Outcome", "loglik_partial": "Log-likelihood, partial", "loglik_full": "Log-likelihood, full", "chi2": "Chi-square", "df": "df"})


def tableS4_robustness(out: Path, res: Path) -> pd.DataFrame:
    """Robustness checks against the main model (R writes them next to its other results)."""
    r_file = res / "robustness_summary.csv"
    return read_csv(r_file if r_file.exists() else out / "robustness" / "summary.csv")


def tableS7_destinations(cfg: dict) -> pd.DataFrame:
    """Eligible destinations with the record used to verify design intervention."""
    d = read_csv(cfg["paths"]["eligible_destinations"])
    d = d.loc[d["eligible"]]
    return d[["destination_id", "name", "province", "operation_start", "intervention_record"]].rename(
        columns={"destination_id": "ID", "name": "Destination", "province": "Provincial-level unit", "operation_start": "Operating since", "intervention_record": "Design intervention record"}
    )


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--source", choices=["python", "r"], default="python", help="model results to tabulate: outputs/results (python) or outputs/R (r)")
    args = p.parse_args()
    cfg, out = setup(args)
    res = out / ("R" if args.source == "r" else "results")
    t = out / ("tables_R" if args.source == "r" else "tables")
    def emit(builder, name: str, *a, **kw) -> None:
        try:
            write_table(builder(*a), t, name, **kw)
        except FileNotFoundError as exc:
            log.warning("skipped %s: %s", name, exc)

    # Tables that do not depend on the model fits come from the shared pipeline outputs;
    # they are skipped when their inputs (expert panel, coder files, screening) are absent.
    emit(table6_dimension_structure, "table6_dimension_structure", out, cfg)
    emit(table1_descriptives, "table1_descriptives", out)
    emit(table2_reliability, "table2_reliability", out)
    emit(table3_identity_validation, "table3_identity_validation", out)
    emit(tableS1_probe_check, "tableS1_probe_check", out)
    emit(tableS7_destinations, "tableS7_destinations", cfg)
    s6 = out / "tables" / "tableS8_collection_record.csv"
    if t != out / "tables" and s6.exists():
        write_table(read_csv(s6), t, "tableS8_collection_record", floatfmt=".0f")
    # Model tables from the chosen source.
    emit(table4_paths, "table4_path_coefficients", res)
    emit(table5_effects, "table5_direct_indirect", res)
    emit(group_comparison, "group_comparison", res)
    emit(tableS2_icc_fit, "tableS2_icc_fit", res)
    emit(tableS3_lrt, "tableS3_lrt", res, floatfmt=".2f")
    emit(tableS4_robustness, "tableS4_robustness", out, res)
    info_json, info_csv = res / "bootstrap_info.json", res / "bootstrap_info.csv"
    if info_json.exists() or info_csv.exists():
        n_boot = read_json(info_json)["n_boot"] if info_json.exists() else int(read_csv(info_csv)["n_boot"].iloc[0])
        log.info("tables from %s results written to %s (bootstrap resamples: %d)", args.source, t, n_boot)


if __name__ == "__main__":
    main()
