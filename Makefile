# Skeleton: M0 completes it; later milestones add the scripts each target calls.
PY := uv run python
RUN ?= $(shell cat results/main_run.txt 2>/dev/null)
SPLIT ?= probe_val
SUITE ?= core
METHODS ?= course,controls
.PHONY: test test-all lint fmt data checks cache train grid glassbox xai examples global xai-eval reliance \
        intervention figures tables gallery report xai-final final-eval fetch-checkpoints

test:              ; uv run pytest tests/unit tests/data -q -m "not slow"
test-all:          ; uv run pytest -q
lint:              ; uv run ruff check . && uv run ruff format --check .
fmt:               ; uv run ruff format . && uv run ruff check --fix .
data:              ; bash scripts/download_data.sh
checks:            ; $(PY) scripts/data_checks.py
cache:             ; $(PY) scripts/make_cache.py && $(PY) scripts/make_probes.py
# DEVICE: cpu (laptop) or cuda (Kaggle, D-020)
DEVICE ?= cpu
train:             ; $(PY) scripts/train.py --config $(CFG) --seed $(SEED) --device $(DEVICE)
grid:              ; bash scripts/launch_grid.sh $(GRID)
# glassbox: STAGE=lr first (check convergence), then STAGE=ebm N_JOBS=6
glassbox:          ; $(PY) scripts/run_glassbox.py --stage $(STAGE) --n-jobs $(N_JOBS) --seed 0
xai:               ; $(PY) scripts/run_xai.py --run $(RUN) --methods $(METHODS) --split $(SPLIT) --device $(DEVICE)
examples:          ; $(PY) scripts/run_xai.py --run $(RUN) --examples --split $(SPLIT)
# global: RUNS=<R1 s0>,<R1 s1>,<R1 s2> (GPU run_ids, D-020) IG_BASELINE=<baseline chosen on probe_val, docs/decisions.md>
global:            ; $(PY) scripts/run_global.py --runs $(RUNS) --ig-baseline $(IG_BASELINE) --device $(DEVICE)
# xai-eval aux runs (GPU run_ids, D-020): SHUFFLED=<R4> SEEDS=<R1 s1>,<R1 s2>,... ARCH=<R3 s0> SUB=<R2 s0>
xai-eval:          ; $(PY) scripts/run_xai_eval.py --run $(RUN) --split $(SPLIT) --suite $(SUITE) --device $(DEVICE) $(if $(SHUFFLED),--shuffled-run $(SHUFFLED)) $(if $(SEEDS),--seed-runs $(SEEDS)) $(if $(ARCH),--arch-run $(ARCH)) $(if $(SUB),--sub-run $(SUB))
reliance:          ; $(PY) scripts/run_xai_eval.py --split $(SPLIT) --suite reliance
intervention:      ; $(PY) scripts/run_intervention.py --name $(NAME)
figures:           ; $(PY) scripts/make_figures.py --all
tables:            ; $(PY) scripts/make_tables.py --all
gallery:           ; $(PY) scripts/build_gallery.py
report:            ; bash scripts/build_report.sh   # report/main.md -> report/main.pdf (pandoc + xelatex + bibtex, D-025)
xai-final:         ; bash scripts/dgx/run_m14.sh   # DGX GPU (D-035): fold-10 probe-set XAI, core battery, per-sample reliance for the frozen runs
final-eval:        ; test -f results/FINAL_EVAL_UNLOCKED && $(PY) scripts/final_eval.py $(FINAL_ARGS)   # DGX: FINAL_ARGS="--device cuda" (D-043)
fetch-checkpoints: ; $(PY) scripts/release_checkpoints.py --fetch
