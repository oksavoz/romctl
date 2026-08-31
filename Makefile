.PHONY: run sweep summary

# Run the main pipeline with the default configuration
run:
	uv run python scripts/run.py

# Run a hyperparameter sweep defined in conf/sweep.yaml, then summarize results
sweep:
	uv run python scripts/run.py --config-name sweep --multirun
	uv run python scripts/summarize_sweep.py $$(ls -dt sweeps/*/ | head -1)

# Summarize an existing sweep directory, e.g. `make summary DIR=sweeps/2026-08-21_12-00-00`
summary:
	uv run python scripts/summarize_sweep.py $(DIR)