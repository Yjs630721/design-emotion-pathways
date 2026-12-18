# design-emotion-pathways

Two-level mediation analysis of how cultural design elements mentioned in travel posts relate to visitor emotion, directly and through expressed place identity, with LLM-based annotation, CLIP probe scoring, validation against human coders, and robustness checks.

## Overview

Public travel posts from redesigned rural destinations are screened, anonymized, and annotated three times by a large language model against a fixed coding manual: six binary design element dimensions (D1–D6), a binary indicator of expressed place identity (EPI), and four emotional outcomes scored 0–3 (nostalgia, immersion, restoration, pleasure). The six dimensions form two theoretical groups, sensory–aesthetic (D1–D3) and meaning–narrative (D4–D6), retained and classified by an expert panel through content validity ratios. Annotation agreement is checked against two human coders, CLIP text probes are checked blind on extreme images, and EPI is validated on four criteria.

Path *a* (dimension → EPI) is a random-intercept logistic model; path *b* and the direct paths *c'* come from one random-intercept linear model per outcome with all six dimensions entered together. Indirect effects are *a*·*b* with delta-method intervals. Group differences use destination-level cluster bootstrap with bias-corrected intervals. Five robustness checks restrict the sample or substitute measures.

| Component | Module |
|---|---|
| Destination inclusion criteria | `design_emotion/data/sites.py` |
| Post screening, anonymization, collection record | `design_emotion/data/screening.py` |
| Face exclusion of photographs | `design_emotion/data/faces.py` |
| Expert panel: CVR, binomial critical value, group agreement | `design_emotion/panel/cvr.py` |
| Coding manual and prompt | `design_emotion/annotation/codebook.py`, `design_emotion/resources/codebook.yaml` |
| LLM annotation (three runs, cached, replayable) | `design_emotion/annotation/llm.py` |
| Run aggregation (mode / median) | `design_emotion/annotation/aggregate.py` |
| CLIP probe scores | `design_emotion/visual/clip_probes.py`, `design_emotion/resources/probes.yaml` |
| Low-level visual features | `design_emotion/visual/lowlevel.py` |
| Agreement and Cohen's kappa | `design_emotion/validation/agreement.py` |
| EPI blind validation | `design_emotion/validation/identity_check.py` |
| Probe blind check | `design_emotion/validation/probe_check.py` |
| Validation sampling | `design_emotion/validation/sampling.py` |
| Random-intercept linear model (ML / REML) | `design_emotion/estimation/mixed_linear.py` |
| Random-intercept logistic model (Gauss–Hermite) | `design_emotion/estimation/mixed_logit.py` |
| Mediation, indirect effects, ICC, LRT | `design_emotion/estimation/mediation.py` |
| Holm adjustment, VIF | `design_emotion/estimation/multiplicity.py`, `design_emotion/estimation/vif.py` |
| Group means, cluster bootstrap, hypothesis summary | `design_emotion/estimation/group_compare.py` |
| Robustness checks | `design_emotion/estimation/robustness.py` |
| Random-intercept cumulative-logit model | `design_emotion/estimation/mixed_ordinal.py` |
| Dictionary-based emotion scores (DUTIR categories, 3-character negation window) | `design_emotion/emotion/dictionary.py`, `design_emotion/resources/lexicon.yaml` |

## Data

| Dataset | Source | License / access | Location |
|---|---|---|---|
| Public travel posts and photographs | Ctrip, Mafengwo, Dianping public posts, 1 Oct 2023 – 30 Sep 2026 | Not redistributed (platform terms of service, author privacy). The annotation protocol is available from the maintainers on reasonable request. | `data/raw/` |
| Derived analysis table, 8750 entries | Annotations, visual scores, and dictionary scores derived from the posts | Included; anonymous entry codes, no post text or user identifiers | `data/processed/` |
| Expert panel ratings and group votes | Two-round consultation with 13 experts | Available on request | `data/raw/` |
| Human-coder validation files | Two trained coders | Available on request | `data/raw/` |

The raw-file schema and the sampling protocol are in [`data/README.md`](data/README.md). `data/processed/` holds the derived analysis table behind the reported results, so the estimation steps run directly on it. `data/synthetic/` holds generated data in exactly the same schema, so the earlier steps run without the restricted raw data.

The dictionary-based robustness check used the Affective Lexicon Ontology of Dalian University of Technology (DUTIR, release of 3 August 2021), which is not redistributed; `design_emotion/resources/lexicon.yaml` documents how to build the lexicon file from it and ships an illustrative lexicon for the demo.

The coding manual, text probes, and screening terms in `design_emotion/resources/` are templates in the format the scripts read. The annotation protocol and prompts behind the reported results are available from the maintainers on reasonable request.

The CLIP model is `openai/clip-vit-large-patch14` (https://github.com/openai/CLIP, MIT License), loaded through Hugging Face `transformers` when the optional `clip` extra is installed.

## Repository layout

```
design-emotion-pathways/
├── design_emotion/        # library code
│   ├── data/              # site selection, screening, faces, loaders, synthetic generator
│   ├── panel/             # expert-panel content validity
│   ├── annotation/        # coding manual prompt, LLM backends, run aggregation
│   ├── visual/            # CLIP probe scores, low-level image features
│   ├── emotion/           # dictionary-based emotion scores
│   ├── validation/        # kappa, EPI validation, probe check, sampling
│   ├── estimation/        # mixed models, mediation, bootstrap, robustness
│   ├── resources/         # codebook, lexicon, probes, screening rules (YAML)
│   └── utils/             # config, IO, seeding, plotting style and figures
├── configs/               # main.yaml (full analysis), demo.yaml, robustness/*.yaml
├── scripts/               # one entry point per pipeline step, table, and figure
├── R/                     # lme4 cross-check of the models and bootstrap
├── experiments/           # supplementary analyses (indirect-effect robustness, ordinal outcomes)
├── data/                  # README with schema; processed/ holds the derived analysis table; synthetic/ is generated by the demo
├── outputs/               # reported results; tables and figures are created at run time
├── tests/                 # unit and end-to-end tests
├── run_demo.sh            # one-command synthetic demo
└── Makefile
```

## Usage

### Quick demo

```bash
pip install -e .[dev]
make demo            # or: bash run_demo.sh
```

The demo generates synthetic data, runs every step, and writes tables to `outputs/tables/` and figures to `outputs/figures/` in about one minute on a CPU. It prints `Synthetic demo data; numbers are illustrative only.`: the synthetic generator builds in the hypothesized pattern, so the outputs only show that the pipeline works.

In the demo, the two external models are replaced by simulated outputs written by the generator: annotation runs through the `replay` backend, and CLIP scores are read from a precomputed file. Everything downstream (aggregation, validation, low-level features, models) runs as in the full analysis.

### Full pipeline

Place the raw files as described in `data/README.md`, set `OPENAI_API_KEY`, install the extras, and run:

```bash
pip install -e .[llm,clip,faces]
make full            # every step with configs/main.yaml and --data real
```

or step by step:

```bash
python scripts/prepare_data.py --data real          # check inputs
python scripts/screen_posts.py --data real [--detect-faces]
python scripts/expert_panel.py --data real
python scripts/annotate.py --data real              # GPT-4.1 (2025-04-14), T = 0.2, 3 runs, cached
python scripts/extract_visual.py --data real        # CLIP probes + low-level features
python scripts/score_dictionary.py --data real
python scripts/validate.py draw --data real         # samples for the human coders
python scripts/validate.py --data real              # after coder files are in data/raw/
python scripts/run.py --data real                   # models, ICC, LRT, 5000 bootstrap resamples
python scripts/robustness.py --data real
python scripts/make_tables.py --data real
python scripts/plot_fig2_group_effects.py --data real
python scripts/plot_figS1_destinations.py --data real
```

Annotation responses are appended to `data/processed/annotation_cache.jsonl`; re-running `annotate.py --backend replay --replay-source data/processed/annotation_cache.jsonl` rebuilds the annotated table without new API calls.

### R cross-check

The reported results come from the Python code. `R/` is an independent cross-check on the synthetic data: it contains the same estimation in R with `lme4` (path a by `glmer`, outcome models by `lmer`, Wald z tests, Holm, VIF, ICC, ML likelihood ratio, destination-cluster bootstrap with BC intervals, five robustness checks). It reads the processed tables written by the Python steps and writes CSVs in the same schema to `outputs/R/`, plus `model_info.txt` with `length(fixef(.))` and `VarCorr(.)` for every model.

```bash
make demo                      # Python pipeline (creates the processed tables)
make r-install                 # installs lme4
make r                         # Rscript R/run_analysis.R on the synthetic data
make compare                   # largest R-vs-Python differences per quantity
python scripts/make_tables.py --config configs/demo.yaml --source r   # formatted tables from the R results -> outputs/tables_R/
```

Control coding is the same in both languages: posting year as a factor with the earliest year as reference, platform as a factor with Ctrip as reference, photograph presence 0/1, and length as ln(characters). `model.controls.length_transform` in the config (Python) and `--length` (R) switch it to `logz`, `z`, or `raw`. `glmer` uses the Laplace approximation by default (`--nagq 1`); `--nagq 25` matches the Python quadrature more closely.

### Supplementary experiments

`experiments/` holds the two supplementary tables that need their own models:

- `exp_tableS5_indirect_robustness.py` — the five robustness checks applied to the indirect effects (sign, intervals excluding zero, ordering of path a across groups, group-mean ratio).
- `exp_tableS6_ordinal_outcomes.py` — the four outcome models refitted as random-intercept cumulative-logit models (`design_emotion/estimation/mixed_ordinal.py`), compared with the linear models.

```bash
python experiments/exp_tableS5_indirect_robustness.py --data real --out outputs/exp_indirect_robustness
python experiments/exp_tableS6_ordinal_outcomes.py --data real --out outputs/exp_ordinal
```

### Configs

- `configs/main.yaml` — full analysis: paths, inclusion criteria, annotation and CLIP settings, validation sizes, model options, 5000 bootstrap resamples, list of robustness checks.
- `configs/demo.yaml` — inherits `main.yaml`; synthetic data, replay and precomputed backends, 99 resamples.
- `configs/robustness/*.yaml` — one file per check: `platform_{ctrip,mafengwo,dianping}`, `photo_visual` (photograph subsample with continuous visual D1–D3), `dictionary_emotion` (dictionary-based outcomes).

Outputs: `outputs/results/` (coefficients, effects, ICC, LRT, bootstrap differences, hypothesis summary), `outputs/validation/`, `outputs/panel/`, `outputs/robustness/`, `outputs/tables/` (Markdown and CSV), `outputs/figures/` (PDF).

## Dependencies

- Python ≥ 3.9; `numpy`, `scipy`, `pandas`, `matplotlib`, `pyyaml`, `pillow`.
- The mixed models are implemented directly (profile-likelihood linear model; Gauss–Hermite logistic model), so no compiled statistics package is needed.
- The reported results were computed with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, and pandas 3.0.5.
- Optional extras: `llm` (`openai`), `clip` (`torch`, `transformers`), `faces` (`opencv-python`), `dev` (`pytest`, `scikit-learn`, `ruff`, `coverage`).
- CPU is sufficient for everything except large-scale CLIP scoring, which benefits from a GPU (`visual.device` in the config).

## Results

Reported results on the derived analysis table in `data/processed/` (8750 entries, 45 destinations, 5000 destination-level bootstrap resamples). `python scripts/run.py --data real` regenerates them; the full output files are in `outputs/`.

| Outcome | Path *b* | Mean indirect, meaning–narrative | Mean indirect, sensory–aesthetic | Mean direct, sensory–aesthetic | Mean direct, meaning–narrative |
|---|---|---|---|---|---|
| Nostalgia | 0.110 | 0.073 | 0.037 | 0.084 | 0.067 |
| Immersion | 0.089 | 0.059 | 0.030 | 0.134 | 0.073 |
| Restoration | 0.088 | 0.058 | 0.030 | 0.123 | 0.056 |
| Pleasure | 0.109 | 0.072 | 0.037 | 0.124 | 0.064 |

Path *a* (log-odds): D1 0.262, D2 0.287, D3 0.469, D4 0.676, D5 0.663, D6 0.646. Group difference in mean path *a* 0.323 [0.244, 0.406]. Direct effects significant after Holm adjustment in 18 of 24 cases; pooled likelihood ratio of partial vs full mediation χ² = 1210.17 on 24 df.

## License

MIT, see [LICENSE](LICENSE).

## Citation

See [CITATION.cff](CITATION.cff).
