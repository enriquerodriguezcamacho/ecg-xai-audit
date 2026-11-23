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
- ECG plots: 12 leads in LEADS order, mV on y, seconds on x; signed attribution as a diverging PuOr background
  (purple supports, orange opposes, white = 0) with symmetric limits per figure; limb-lead attribution drawn at
  limb-plane group level; waves shaded.
- Distributions are shown as distributions (box/violin + median), never as a mean bar alone; state n and the CI method.
- Titles and labels in English; IDs as in docs/FIGURES.md.
- Colourblind-safe palettes only, defined once in `ecgxai.viz.style`:
  - Categorical (methods, classes, subsets, sex/age groups): Okabe-Ito, in this order: `#E69F00` orange, `#56B4E9`
    sky blue, `#009E73` bluish green, `#F0E442` yellow, `#0072B2` blue, `#D55E00` vermillion, `#CC79A7` reddish
    purple, `#000000` black. More than 8 categories: facet or group, do not extend the palette.
  - Sequential, unsigned magnitudes (abs attribution, densities, coverage, heatmaps of metrics): `cividis` (default) or
    `viridis`.
  - Diverging, signed quantities (signed attribution, deltas vs baseline): `PuOr` with a symmetric norm centred at 0.
  - Never red against green (no `RdYlGn`, `RdGn`, red/green pass-fail marks; pass/fail uses Okabe-Ito blue vs
    vermillion plus a marker shape or text label). No rainbow/jet/hsv colormaps.
  - Colour is never the only channel: add marker shape, line style or direct labels where categories must be told apart.
- Every gallery case shows a "how to read / how not to read" note (group level, plausibility is not faithfulness).
