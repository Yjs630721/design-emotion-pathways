"""Unit tests of every component: panel, annotation, validation, visual, dictionary, estimation."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from sklearn.metrics import cohen_kappa_score

from design_emotion.annotation.aggregate import aggregate_runs
from design_emotion.annotation.codebook import build_system_prompt, build_user_prompt, check_codebook
from design_emotion.annotation.llm import ReplayBackend, annotate, parse_response
from design_emotion.constructs import ANNOTATED_VARS, DIMENSIONS, OUTCOMES, var_label
from design_emotion.emotion.dictionary import score_texts, to_intensity, weighted_hits
from design_emotion.estimation.descriptives import descriptive_table, merge_check
from design_emotion.estimation.group_compare import bc_interval, group_means, group_statistics
from design_emotion.estimation.mediation import ModelSpec, fit_mediation, icc_table, indirect_delta, lrt_full_vs_partial
from design_emotion.estimation.mixed_linear import fit_lmm
from design_emotion.estimation.mixed_logit import fit_glmm_logit
from design_emotion.estimation.multiplicity import holm
from design_emotion.estimation.robustness import apply_check, compare_to_main
from design_emotion.estimation.vif import vif
from design_emotion.panel.cvr import code_rating, critical_cvr, cvr, cvr_table, group_agreement, retention_margin
from design_emotion.utils.config import load_resource
from design_emotion.validation.agreement import cohen_kappa, percent_agreement, reliability_table
from design_emotion.validation.identity_check import identity_validation_table
from design_emotion.validation.probe_check import probe_check_table
from design_emotion.validation.sampling import epi_check_sample, stratified_sample
from design_emotion.visual.clip_probes import entry_visual_scores, probe_scores
from design_emotion.visual.lowlevel import FEATURES, edge_density, features_table, texture_contrast


# ---------------------------------------------------------------- expert panel
def test_cvr_critical_value_for_13():
    assert critical_cvr(13) == pytest.approx(0.538, abs=1e-3)
    assert cvr(13, 13) == 1.0 and cvr(11, 13) == pytest.approx(0.692, abs=1e-3)
    assert [code_rating(r) for r in (7, 6, 5, 4, 3, 1)] == ["essential", "essential", "useful", "useful", "not_necessary", "not_necessary"]


def test_cvr_table_and_groups(small_raw):
    cfg = small_raw["cfg"]
    table, crit = cvr_table(pd.read_csv(cfg["paths"]["expert_ratings"]))
    assert table.loc[table["retained"], "candidate"].tolist() == list(DIMENSIONS)
    lo, hi = retention_margin(table)
    assert lo < crit <= hi
    groups = group_agreement(pd.read_csv(cfg["paths"]["expert_groups"]))
    assert groups["classified"].all()


# ---------------------------------------------------------------- annotation
def test_codebook_and_prompt():
    book = load_resource("codebook")
    check_codebook(book)
    system = build_system_prompt(book)
    for v in ANNOTATED_VARS:
        assert f"[{v}]" in system
    user = build_user_prompt("text only")
    assert "Town" not in user and "ctrip" not in user.lower()
    broken = json.loads(json.dumps(book))
    broken["variables"]["D1"]["positive"] = ["one"]
    with pytest.raises(ValueError):
        check_codebook(broken)


def test_parse_response_validation():
    good = {v: 1 for v in ANNOTATED_VARS}
    assert parse_response("```json\n" + json.dumps(good) + "\n```")["D1"] == 1
    bad = dict(good, D1=2)
    with pytest.raises(ValueError):
        parse_response(json.dumps(bad))
    with pytest.raises(ValueError):
        parse_response(json.dumps(dict(good, nostalgia=5)))
    with pytest.raises(ValueError):
        parse_response("no json")


def test_aggregate_mode_and_median():
    rows = []
    for r, (d1, nos) in enumerate([(1, 0), (0, 2), (1, 3)]):
        rows.append({"entry_id": "e2", "run": r, **{v: 0 for v in ANNOTATED_VARS}, "D1": d1, "nostalgia": nos})
        rows.append({"entry_id": "e1", "run": r, **{v: 0 for v in ANNOTATED_VARS}})
    out, stats = aggregate_runs(pd.DataFrame(rows))
    e2 = out.set_index("entry_id").loc["e2"]
    assert e2["D1"] == 1 and e2["nostalgia"] == 2
    assert stats["all_differ_nostalgia"] == 0.5


class FlakyBackend:
    """Returns malformed output once, then valid JSON."""

    def __init__(self):
        self.calls = 0

    def complete(self, entry_id, run, system, user):
        self.calls += 1
        if self.calls == 1:
            return "sorry"
        return json.dumps({v: (1 if v == "D5" else 0) for v in ANNOTATED_VARS})


def test_annotate_retries_and_caches(tmp_path):
    entries = pd.DataFrame({"entry_id": ["a", "b"], "text": ["x", "y"]})
    backend = FlakyBackend()
    codes, _ = annotate(entries, load_resource("codebook"), backend, tmp_path / "c.jsonl")
    assert codes["D5"].tolist() == [1, 1]
    replay = ReplayBackend(tmp_path / "c.jsonl")
    codes2, _ = annotate(entries, load_resource("codebook"), replay, tmp_path / "c2.jsonl")
    assert codes2.equals(codes)
    with pytest.raises(KeyError):
        replay.complete("zzz", 0, "", "")


# ---------------------------------------------------------------- validation
def test_kappa_matches_sklearn():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 4, 300)
    y = np.clip(x + rng.integers(-1, 2, 300), 0, 3)
    assert cohen_kappa(x, y, [0, 1, 2, 3]) == pytest.approx(cohen_kappa_score(x, y))
    assert cohen_kappa(x, y, [0, 1, 2, 3], "quadratic") == pytest.approx(cohen_kappa_score(x, y, weights="quadratic"))
    assert percent_agreement([1, 0], [1, 1]) == 0.5
    with pytest.raises(ValueError):
        cohen_kappa(x, y, weights="cubic")


def test_validation_tables(small_raw, processed):
    cfg = small_raw["cfg"]
    ann = processed["annotated"]
    rel = reliability_table(ann, pd.read_csv(cfg["paths"]["coder_validation"], dtype={"entry_id": str}))
    assert len(rel) == len(ANNOTATED_VARS)
    assert (rel["Model kappa"] > 0.5).all()
    sample = epi_check_sample(ann, 40, seed=1)
    assert sample["EPI"].sum() == 40 and len(sample) == 80
    ident = identity_validation_table(sample, pd.read_csv(cfg["paths"]["coder_epi"], dtype={"entry_id": str}))
    assert (ident["Present"] > ident["Absent"]).all()
    strat = stratified_sample(processed["entries"], 50, seed=2)
    assert len(strat) == 50


def test_probe_check_and_visual(small_raw, processed, tmp_path):
    cfg = small_raw["cfg"]
    usable = processed["usable"]
    files = usable["image_file"].tolist()[:80]
    low = features_table(cfg["paths"]["images"], files)
    assert list(low.columns) == ["image_file", *FEATURES] and not low.isna().any().any()
    scores = pd.read_csv(cfg["paths"]["clip_scores"])
    scores = scores.loc[scores["image_file"].isin(files)]
    tab = probe_check_table(scores, pd.read_csv(cfg["paths"]["coder_probes"]), low, k=10)
    assert (tab["Separation (pp)"] > 0).all()
    entry = entry_visual_scores(scores, usable, low)
    assert {"D1_vis", "D2_vis", "D3_vis", "n_images"} <= set(entry.columns)


def test_lowlevel_features_on_known_images(tmp_path):
    flat = np.full((16, 16), 0.5)
    assert texture_contrast(flat) == 0.0 and edge_density(flat) == 0.0
    stripes = np.tile([0.0, 1.0], (16, 8))
    assert texture_contrast(stripes) > 100
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(tmp_path / "black.png")
    assert features_table(tmp_path, ["black.png"]).loc[0, "value_mean"] == 0.0


class StubEncoder:
    """Deterministic embeddings: images by brightness, texts by keyword."""

    def encode_images(self, paths):
        out = []
        for p in paths:
            v = np.asarray(Image.open(p).convert("L"), dtype=float).mean() / 255
            out.append([v, 1 - v, 0.1])
        return np.array(out)

    def encode_texts(self, texts):
        return np.array([[1.0, 0.0, 0.1] if "absence" not in t else [0.0, 1.0, 0.1] for t in texts])


def test_probe_scores_with_stub_encoder(tmp_path):
    for name, val in (("bright.png", 230), ("dark.png", 20)):
        Image.fromarray(np.full((8, 8, 3), val, dtype=np.uint8)).save(tmp_path / name)
    probes = {d: {"presence": "presence", "absence": "absence"} for d in ("D1", "D2", "D3")}
    s = probe_scores(StubEncoder(), [tmp_path / "bright.png", tmp_path / "dark.png"], probes)
    assert s.loc[0, "D1"] > 0 > s.loc[1, "D1"]


# ---------------------------------------------------------------- dictionary
def test_dictionary_scoring_and_negation():
    lex = load_resource("lexicon")
    assert weighted_hits("很开心很开心", {"开心": 1}, ["不"], 2) == 2
    assert weighted_hits("并不开心", {"开心": 1}, ["不", "并不"], 2) == 0
    assert weighted_hits("没有很开心", {"开心": 1}, ["没有"], 3) == 0
    assert weighted_hits("没有，很开心", {"开心": 1}, ["没有"], 3) == 1
    assert weighted_hits("没有，很开心", {"开心": 1}, ["没有"], 3, stop_at_punctuation=False) == 0
    assert weighted_hits("不知道为什么很开心", {"开心": 1}, ["不"], 3) == 1
    assert to_intensity(5, [1, 2, 3]) == 3 and to_intensity(0, [1, 2, 3]) == 0
    out = score_texts(pd.Series(["很怀念，很放松", "没什么"]), lex)
    assert out.loc[0, "nostalgia_dict"] == 1 and out.loc[0, "restoration_dict"] == 1 and out.loc[1].sum() == 0


# ---------------------------------------------------------------- estimation primitives
def _clustered(seed=0, n=1500, J=30, tau=0.5):
    rng = np.random.default_rng(seed)
    g = rng.integers(0, J, n)
    X = np.c_[np.ones(n), rng.normal(size=(n, 2))]
    u = rng.normal(0, tau, J)
    return rng, g, X, u


def test_lmm_matches_dense_gls_and_recovers():
    rng, g, X, u = _clustered()
    y = X @ [1.0, 0.5, -0.3] + u[g] + rng.normal(0, 1, len(g))
    res = fit_lmm(y, X, g, ["Intercept", "x1", "x2"])
    lam = res.tau2 / res.sigma2
    V = np.eye(len(g)) + lam * (g[:, None] == g[None, :])
    Vi = np.linalg.inv(V)
    dense = np.linalg.solve(X.T @ Vi @ X, X.T @ Vi @ y)
    assert np.allclose(res.params, dense, atol=1e-8)
    assert res.coef("x1")[0] == pytest.approx(0.5, abs=0.08)
    assert 0.1 < res.tau2 < 0.5 and 0 < res.icc < 1
    ml = fit_lmm(y, X, g, method="ml")
    assert ml.tau2 <= res.tau2 + 1e-9
    with pytest.raises(ValueError):
        fit_lmm(y, X, g, method="gls")


def test_glmm_logit_recovers():
    rng, g, X, u = _clustered(seed=3, n=3000)
    eta = X @ [-0.5, 0.8, -0.4] + u[g]
    y = (rng.random(len(g)) < 1 / (1 + np.exp(-eta))).astype(float)
    res = fit_glmm_logit(y, X, g, ["Intercept", "x1", "x2"])
    assert res.converged
    assert res.coef("x1")[0] == pytest.approx(0.8, abs=0.12)
    assert 0.25 < res.sigma < 0.8 and 0 < res.icc_latent < 1
    quick = fit_glmm_logit(y, X, g, start=np.r_[res.params, np.log(res.sigma)], compute_se=False)
    assert np.allclose(quick.params, res.params, atol=1e-3) and np.isnan(quick.cov).all()


def test_holm_vif_delta_bc():
    assert np.allclose(holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])
    rng = np.random.default_rng(1)
    a = rng.normal(size=500)
    X = np.c_[np.ones(500), a, a + rng.normal(0, 0.5, 500), rng.normal(size=500)]
    v = vif(X, ["Intercept", "a", "b", "c"], ["a", "c"])
    assert v["a"] > 3 and v["c"] == pytest.approx(1, abs=0.1)
    ab, se, lo, hi = indirect_delta(0.5, 0.1, 0.2, 0.02)
    assert ab == pytest.approx(0.1) and se == pytest.approx(np.sqrt(0.04 * 0.01 + 0.25 * 0.0004))
    assert lo < ab < hi
    boot = rng.normal(1.0, 0.1, 2000)
    lo, hi = bc_interval(1.0, boot)
    assert lo == pytest.approx(0.8, abs=0.03) and hi == pytest.approx(1.2, abs=0.03)
    stats = group_statistics(np.array([0.3, 0.3, 0.3, 0.6, 0.6, 0.6]), {o: 0.1 for o in OUTCOMES}, {o: np.array([0.2] * 3 + [0.1] * 3) for o in OUTCOMES})
    assert stats[0] == pytest.approx(0.3) and stats[1] == pytest.approx(0.1) and stats[5] == pytest.approx(0.03)


# ---------------------------------------------------------------- mediation on synthetic data
@pytest.fixture(scope="module")
def mediation(processed):
    spec = ModelSpec()
    return spec, fit_mediation(processed["annotated"], spec)


def test_fit_mediation_shapes(mediation, processed):
    spec, fit = mediation
    assert len(fit.path_a) == 6 and len(fit.path_b) == 4 and len(fit.effects) == 24
    assert not fit.effects.isna().any().any()
    assert (fit.path_a["coef"] > 0).sum() >= 4
    gm = group_means(fit)
    assert set(gm.columns) >= {"indirect_ratio", "direct_ratio"}
    assert np.allclose(fit.effects["indirect"], fit.effects.apply(lambda r: fit.path_a.set_index("dimension").loc[r["dimension"], "coef"] * fit.path_b.set_index("outcome").loc[r["outcome"], "coef"], axis=1))


def test_lrt_icc_descriptives(processed):
    df = processed["annotated"]
    spec = ModelSpec()
    lrt = lrt_full_vs_partial(df, spec)
    assert lrt.iloc[-1]["df"] == 24 and lrt["chi2"].iloc[-1] == pytest.approx(lrt["chi2"].iloc[:4].sum())
    assert lrt["n_params"].iloc[:4].gt(8).all() and lrt["n_obs"].iloc[:4].eq(len(df)).all()
    icc = icc_table(df, spec)
    assert icc["icc"].between(0, 1).all() and len(icc) == 5
    desc = descriptive_table(df)
    assert len(desc) == 11 and desc.iloc[-1]["4"] == 1.0
    assert "max_rho" in merge_check(df)
    assert var_label("EPI") == "Expressed place identity"


def test_robustness_helpers(mediation, processed):
    spec, fit = mediation
    df = processed["annotated"]
    sub, cspec = apply_check(df, spec, {"platform": "ctrip", "outcome_columns": {"nostalgia": "pleasure"}})
    assert (sub["platform"] == "ctrip").all() and cspec.out_cols["nostalgia"] == "pleasure" and spec.out_cols["nostalgia"] == "nostalgia"
    same = compare_to_main(fit.effects, fit.effects)
    assert same["sign_agree"] == 24 and same["changed"] == []
    flipped = fit.effects.assign(direct=-fit.effects["direct"])
    assert compare_to_main(fit.effects, flipped)["sign_agree"] == 0


def test_bootstrap_hypotheses_and_checks(mediation, processed, tmp_path):
    from design_emotion.estimation.group_compare import cluster_bootstrap, group_difference_table, hypothesis_summary
    from design_emotion.estimation.robustness import long_effects, run_checks
    from design_emotion.utils.figures import destinations_figure, group_effects_figure

    spec, fit = mediation
    df = processed["annotated"]
    boot, failed = cluster_bootstrap(df, spec, 6, seed=3)
    assert boot.shape == (6, 9) and failed == 0
    diffs = group_difference_table(fit, boot)
    assert diffs["ci_low"].le(diffs["ci_high"]).all()
    hyp = hypothesis_summary(fit, diffs)
    assert hyp["hypothesis"].tolist()[:4] == ["H1", "H2", "H3", "H4"]
    checks = [{"name": "c", "label": "Ctrip only", "platform": "ctrip"}]
    summary, per_dim, effects = run_checks(df, spec, checks, fit.effects)
    assert summary.loc[0, "Sign agreement"].endswith("/24") and per_dim["of"].eq(1).all()
    assert len(long_effects(effects)) == 24
    group_effects_figure(group_means(fit), tmp_path / "f2.pdf")
    destinations_figure(pd.DataFrame({"province": ["A", "B"], "n": [3, 1]}), tmp_path / "s1.pdf")
    assert all((tmp_path / f).stat().st_size > 1000 for f in ("f2.pdf", "s1.pdf"))


def test_bootstrap_independent_of_jobs(processed):
    from design_emotion.estimation.group_compare import cluster_bootstrap

    df = processed["annotated"]
    one, _ = cluster_bootstrap(df, ModelSpec(), 4, seed=11, n_jobs=1)
    two, _ = cluster_bootstrap(df, ModelSpec(), 4, seed=11, n_jobs=2)
    assert np.allclose(one, two)


def test_ordinal_glmm_recovers():
    from design_emotion.estimation.mixed_ordinal import fit_ordinal_glmm

    rng = np.random.default_rng(5)
    g = rng.integers(0, 40, 4000)
    X = rng.normal(size=(4000, 3))
    u = rng.normal(0, 0.6, 40)
    ys = X @ [0.8, -0.5, 0.0] + u[g] + rng.logistic(size=4000)
    y = (ys[:, None] > np.array([-1.0, 0.3, 1.6])[None, :]).sum(1)
    res = fit_ordinal_glmm(y, X, g, ["a", "b", "c"])
    assert res.converged and np.all(np.diff(res.thresholds) > 0)
    assert res.coef("a")[0] == pytest.approx(0.8, abs=0.08) and res.coef("b")[0] == pytest.approx(-0.5, abs=0.08)
    est, se, p = res.contrast({"a": 1, "b": 1})
    assert est == pytest.approx(res.params[0] + res.params[1]) and se > 0
    with pytest.raises(ValueError):
        fit_ordinal_glmm(np.array([1, 2, 3]), np.ones((3, 1)), np.array([0, 0, 1]))


def test_experiment_scripts_run(small_raw, tmp_path):
    import subprocess
    import sys

    from conftest import write_test_config
    from design_emotion.utils.config import REPO_ROOT

    cfg = write_test_config(tmp_path)
    for step in ("prepare_data", "screen_posts", "annotate", "extract_visual", "score_dictionary"):
        subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / f"{step}.py"), "--config", str(cfg)], check=True, capture_output=True)
    for exp in ("exp_tableS5_indirect_robustness", "exp_tableS6_ordinal_outcomes"):
        out = tmp_path / exp
        proc = subprocess.run([sys.executable, str(REPO_ROOT / "experiments" / f"{exp}.py"), "--config", str(cfg), "--out", str(out)], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr[-2000:]
        assert (out / "table.md").exists() and (out / "result.csv").exists()
