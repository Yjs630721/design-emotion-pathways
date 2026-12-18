"""Compare R (lme4) and Python estimates written in the same schema.

Usage:
    python scripts/compare_r_python.py --python outputs/results --r outputs/R [--tol 0.01]

Reports the largest absolute difference per quantity and exits non-zero if any exceeds ``--tol``.
Path a can differ slightly when glmer uses the Laplace approximation (``--nagq 1``) while
Python uses 30-node quadrature; ``--nagq 25`` in R brings them closer.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

CHECKS = [
    ("path_a.csv", ["dimension"], ["coef", "se"]),
    ("path_b.csv", ["outcome"], ["coef", "se"]),
    ("effects.csv", ["outcome", "dimension"], ["direct", "direct_se", "p_adj", "indirect", "ci_low", "ci_high", "vif"]),
    ("icc.csv", ["variable"], ["icc"]),
    ("lrt.csv", ["outcome"], ["chi2"]),
]


def compare(py_dir: Path, r_dir: Path) -> pd.DataFrame:
    """Largest absolute and relative difference for every compared column."""
    rows = []
    for name, keys, cols in CHECKS:
        py = pd.read_csv(py_dir / name)
        r = pd.read_csv(r_dir / name)
        m = py.merge(r, on=keys, suffixes=("_py", "_r"))
        if len(m) != len(py):
            raise ValueError(f"{name}: {len(py)} Python rows but {len(m)} matched rows")
        for c in cols:
            diff = (m[f"{c}_py"] - m[f"{c}_r"]).abs()
            scale = m[f"{c}_py"].abs().clip(lower=1e-12)
            rows.append({"table": name, "column": c, "max_abs_diff": diff.max(), "max_rel_diff": (diff / scale).max()})
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--python", default="outputs/results")
    p.add_argument("--r", default="outputs/R")
    p.add_argument("--tol", type=float, default=0.01, help="tolerance on absolute differences")
    args = p.parse_args()
    out = compare(Path(args.python), Path(args.r))
    print(out.to_string(index=False, float_format=lambda v: f"{v:.2e}"))
    # chi-square and VIF are on larger scales; judge them relative to their size.
    big = out["column"].isin(["chi2", "vif"])
    bad = out.loc[(~big & (out["max_abs_diff"] > args.tol)) | (big & (out["max_rel_diff"] > args.tol))]
    if len(bad):
        print(f"\n{len(bad)} quantities differ by more than {args.tol}")
        sys.exit(1)
    print(f"\nAll quantities agree within {args.tol}.")


if __name__ == "__main__":
    main()
