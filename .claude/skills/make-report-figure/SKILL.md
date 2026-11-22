---
name: make-report-figure
description: Create or update one report or demo figure or table (F1..F12, T1..T6, G1) from cached results following the project figure style. Use when a figure or table must be produced, fixed or restyled.
argument-hint: "[figure or table id, e.g. F5]"
---
# Make a report figure

Figure: $ARGUMENTS. Specification of each figure and table: [docs/FIGURES.md](../../../docs/FIGURES.md).

1. Read the spec row and list the input files it needs in results/. If any is missing, stop and report which milestone
   produces it.
2. Implement or edit `fig_<id>(results_root: Path, out_dir: Path) -> list[Path]` in `src/ecgxai/viz/figures.py`
   (tables: `table_<id>` in `src/ecgxai/viz/tables.py`) and register it in `scripts/make_figures.py` / `make_tables.py`.
3. Follow `.claude/rules/figures.md` (style, colours, group-level limb display, distributions, PDF + PNG).
4. Run `uv run python scripts/make_figures.py --fig <id>` (or `make_tables.py --table <id>`) and show the output paths.
5. Verify: files exist, PNG width >= 1200 px, no NaN in plotted arrays (assert inside the function). Open the PNG and
   describe what it shows in two sentences; check the description matches the spec's "message". If it does not, say so:
   do not restyle a figure to make a weak result look strong.
6. Write the caption (<= 60 words; states n, split, CI method and seeds) to report/captions/<id>.md.
