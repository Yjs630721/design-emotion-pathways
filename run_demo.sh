#!/usr/bin/env bash
# One-command demo on synthetic data: generate -> screen -> panel -> annotate -> visual ->
# dictionary -> validate -> estimate -> robustness -> tables -> figures.
set -euo pipefail
cd "$(dirname "$0")"
CFG="${1:-configs/demo.yaml}"
rm -rf data/synthetic/raw data/synthetic/processed outputs/*/
for step in prepare_data screen_posts expert_panel annotate extract_visual score_dictionary validate run robustness make_tables plot_fig2_group_effects plot_figS1_destinations; do
  echo ">> ${step}"
  python3 scripts/${step}.py --config "${CFG}"
done
echo "Synthetic demo data; numbers are illustrative only."
echo "Tables: outputs/tables/   Figures: outputs/figures/"
