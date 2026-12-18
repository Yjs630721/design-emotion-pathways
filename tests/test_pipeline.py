"""End-to-end run of every script on a tiny synthetic dataset in a temporary folder."""

from __future__ import annotations

import subprocess
import sys

import pandas as pd

from design_emotion.utils.config import REPO_ROOT, load_config

from conftest import write_test_config

STEPS = [
    "prepare_data",
    "screen_posts",
    "expert_panel",
    "annotate",
    "extract_visual",
    "score_dictionary",
    "validate",
    "run",
    "robustness",
    "make_tables",
    "plot_fig2_group_effects",
    "plot_figS1_destinations",
]

TABLES = [
    "table6_dimension_structure",
    "table1_descriptives",
    "table2_reliability",
    "table3_identity_validation",
    "table4_path_coefficients",
    "table5_direct_indirect",
    "group_comparison",
    "tableS1_probe_check",
    "tableS2_icc_fit",
    "tableS3_lrt",
    "tableS4_robustness",
    "tableS7_destinations",
    "tableS8_collection_record",
]


def _run(script: str, cfg_path, *extra: str) -> str:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / f"{script}.py"), "--config", str(cfg_path), *extra],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert proc.returncode == 0, f"{script} failed:\n{proc.stderr[-3000:]}"
    return proc.stdout


def test_full_pipeline(tmp_path):
    cfg_path = write_test_config(tmp_path)
    outputs = []
    for step in STEPS:
        outputs.append(_run(step, cfg_path))
    assert all("Synthetic demo data; numbers are illustrative only." in o for o in outputs)
    _run("validate", cfg_path, "draw")
    out = tmp_path / "outputs"
    for name in TABLES:
        t = out / "tables" / f"{name}.csv"
        assert t.exists(), name
        assert (out / "tables" / f"{name}.md").exists()
    for fig in ("fig2.pdf", "figS1.pdf"):
        assert (out / "figures" / fig).stat().st_size > 1000
    effects = pd.read_csv(out / "results" / "effects.csv")
    assert len(effects) == 24 and not effects.isna().any().any()
    diffs = pd.read_csv(out / "results" / "group_differences.csv")
    assert not diffs[["estimate", "ci_low", "ci_high"]].isna().any().any()
    assert len(pd.read_csv(out / "robustness" / "summary.csv")) == 5

    # Tables from R-style results (same schema; bootstrap info and robustness summary as R writes them).
    import json
    import shutil

    r_out = out / "R"
    shutil.copytree(out / "results", r_out)
    n_boot = json.loads((r_out / "bootstrap_info.json").read_text())["n_boot"]
    (r_out / "bootstrap_info.json").unlink()
    pd.DataFrame({"n_boot": [n_boot], "failed": [0]}).to_csv(r_out / "bootstrap_info.csv", index=False)
    shutil.copy(out / "robustness" / "summary.csv", r_out / "robustness_summary.csv")
    _run("make_tables", cfg_path, "--source", "r")
    for name in TABLES:
        assert (out / "tables_R" / f"{name}.md").exists(), name
    assert (out / "tables_R" / "table5_direct_indirect.csv").read_text() == (out / "tables" / "table5_direct_indirect.csv").read_text()

    # Comparison script: identical tables agree; a perturbed copy is flagged.
    r_dir = tmp_path / "r_like"
    shutil.copytree(out / "results", r_dir)
    ok = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "compare_r_python.py"), "--python", str(out / "results"), "--r", str(r_dir)], capture_output=True, text=True)
    assert ok.returncode == 0 and "agree" in ok.stdout
    pa = pd.read_csv(r_dir / "path_a.csv")
    pa["coef"] += 0.05
    pa.to_csv(r_dir / "path_a.csv", index=False)
    bad = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "compare_r_python.py"), "--python", str(out / "results"), "--r", str(r_dir)], capture_output=True, text=True)
    assert bad.returncode == 1


def test_real_layout_requires_files(tmp_path):
    cfg_path = write_test_config(tmp_path, data="real")
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "prepare_data.py"), "--config", str(cfg_path)],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert proc.returncode != 0 and "data/README.md" in proc.stderr
    assert load_config(cfg_path)["data"] == "real"


def test_validate_skips_missing_and_uses_coder_file(tmp_path):
    import shutil

    cfg_path = write_test_config(tmp_path, validation={"n_sample": 120, "epi_per_group": 40, "probe_top_k": 10, "epi_sample": "coder_file"})
    for step in ("prepare_data", "screen_posts", "annotate"):
        _run(step, cfg_path)
    raw = tmp_path / "data" / "raw"
    # keep only 30 judged entries, as if coders had judged a fixed earlier sample
    epi = pd.read_csv(raw / "coder_epi.csv", dtype={"entry_id": str})
    ann = pd.read_csv(tmp_path / "data" / "processed" / "entries_annotated.csv", dtype={"entry_id": str})
    epi.loc[epi["entry_id"].isin(ann["entry_id"])].head(30).to_csv(raw / "coder_epi.csv", index=False)
    shutil.rmtree(raw / "images")
    out = _run("validate", cfg_path)
    vdir = tmp_path / "outputs" / "validation"
    assert (vdir / "reliability.csv").exists() and (vdir / "identity_validation.csv").exists()
    assert not (vdir / "probe_check.csv").exists()
    assert "Synthetic" in out
