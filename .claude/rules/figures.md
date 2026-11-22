---
paths:
  - "src/ecgxai/viz/**/*.py"
  - "scripts/make_figures.py"
  - "scripts/make_tables.py"
  - "scripts/build_gallery.py"
  - "demo/**/*"
---
# Figure rules
- Figures are produced only from files in results/; no training or attribution computation inside plotting code.
- Use `ecgxai.viz.style.apply()`; save PDF (report) and PNG at 200 dpi to report/figures/<ID>.{pdf,png}.
- ECG plots: 12 leads in LEADS order, mV on y, seconds on x; attribution as a diverging background (red supports,
  blue opposes) with symmetric limits per figure; limb-lead attribution drawn at limb-plane group level; waves shaded.
- Distributions are shown as distributions (box/violin + median), never as a mean bar alone; state n and the CI method.
- Titles and labels in English; IDs as in docs/FIGURES.md. Colourblind-safe palettes only; no rainbow colormaps.
- Every gallery case shows a "how to read / how not to read" note (group level, plausibility is not faithfulness).
