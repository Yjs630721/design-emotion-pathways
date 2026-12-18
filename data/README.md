# Data

The raw posts, photographs, expert ratings, and coder files are **not redistributed**, to comply with the terms of service of the source platforms and to protect the privacy of the content authors. The derived analysis table behind the reported results is included in `data/processed/` (anonymous entry codes, no post text or user identifiers). The annotation protocol and prompts are available from the maintainers upon reasonable request.

`data/synthetic/` is filled by `make demo` (or `python scripts/prepare_data.py --config configs/demo.yaml`) with generated files in exactly the schema below.

## Sampling protocol

- **Population**: rural settlements in mainland China systematically redesigned or newly built by professional design teams and operating continuously as tourism destinations.
- **Inclusion** (all four required): continuous operation for at least three years; professional design intervention documented by the design practice, public reporting, or a local cultural and tourism bulletin; at least 100 public posts across the source platforms; obtainable on-site photographs.
- **Sources**: public reviews and travelogues with attached photographs from Ctrip, Mafengwo, and Dianping, published between 1 October 2023 and 30 September 2026, collected in accordance with each platform's terms of service.
- **Screening**: removal of purely transactional entries (prices, orders, refunds), promotional and duplicated postings, and content unrelated to the destination (`design_emotion/resources/screening.yaml`).
- **Privacy**: user identifiers replaced at collection by non-reversible codes; no account names, profile links, or contact details retained; photographs with identifiable faces excluded; original images not redistributed.

## Real-data layout

Place files under `data/raw/`; processed files are written to `data/processed/`.

| File | Columns | Notes |
|---|---|---|
| `raw/destinations.csv` | `destination_id, name, province, operation_start, intervention_record, n_public_posts, onsite_photos` | `intervention_record` empty when no record exists; `onsite_photos` 0/1 |
| `raw/raw_posts.csv` | `post_id, platform, destination_id, user_id, posted_at, text, photo_files` | `platform` in `ctrip, mafengwo, dianping`; `posted_at` as `YYYY-MM-DD`; `photo_files` semicolon-separated file names in `raw/images/` |
| `raw/images/` | image files | any format readable by Pillow |
| `raw/image_manifest.csv` | `image_file, post_id, has_face` | `has_face` 0/1; fill with `screen_posts.py --detect-faces` |
| `raw/expert_ratings.csv` | `expert_id, field, candidate, rating` | ratings 1–7; candidates `D1`–`D6`, `C7`–`C9` |
| `raw/expert_groups.csv` | `expert_id, dimension, group` | `group` in `sensory, narrative` |
| `raw/coder_validation.csv` | `entry_id`, and for each of `D1..D6, EPI, nostalgia, immersion, restoration, pleasure`: `coder1_<v>, coder2_<v>, consensus_<v>` | 600 entries drawn by `validate.py draw` |
| `raw/coder_epi.csv` | `entry_id`, and for each criterion `familiarity, memory, return, self_definition`: `coder1_<c>, coder2_<c>` (optional `consensus_<c>`) | judgments for the 200 + 200 entries in `processed/epi_check_sample.csv` |
| `raw/coder_probes.csv` | `image_file`, and for `D1, D2, D3`: `coder1_<d>, coder2_<d>` (optional `consensus_<d>`) | salience judgments, at least for the 20 highest- and 20 lowest-scoring images per dimension |

Coders judge blind: the coding files contain only entry ids and text (or images), never model codes or probe scores.

## Synthetic data

`design_emotion/data/synthetic.py` writes all files above plus two stand-ins for external model outputs used only by the demo: `raw/synthetic_responses.jsonl` (simulated annotation responses for the `replay` backend) and `raw/clip_scores.csv` (simulated probe scores for the `precomputed` visual backend). Numbers obtained from synthetic data are illustrative only.
