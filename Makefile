.PHONY: install demo test clean full r-install r compare

CONFIG ?= configs/main.yaml

install:
	pip install -e .[dev]

demo:
	bash run_demo.sh configs/demo.yaml

test:
	python3 -m pytest -q

# Full pipeline on real data placed under data/raw (see data/README.md).
full:
	for s in prepare_data screen_posts expert_panel annotate extract_visual score_dictionary validate run robustness make_tables plot_fig2_group_effects plot_figS1_destinations; do \
		python3 scripts/$$s.py --config $(CONFIG) --data real || exit 1; \
	done

# R (lme4) estimation on the same processed data, then a numeric comparison with Python.
r-install:
	Rscript R/install.R

r:
	Rscript R/run_analysis.R --data-dir data/synthetic/processed --out outputs/R

compare:
	python3 scripts/compare_r_python.py --python outputs/results --r outputs/R

clean:
	rm -rf data/synthetic/raw data/synthetic/processed outputs/*/ .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
