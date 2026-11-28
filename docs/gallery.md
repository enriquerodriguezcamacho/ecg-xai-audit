# Gallery

Six figures that carry most of the argument, in the report's figure style (colour-blind-safe greys plus one blue
accent). Four come from the frozen fold-10 evaluation (250 probe records, 180 subclass records, R1 seed 0 unless
stated); the first summarises the audit. One figure is a development figure by
design and is marked as such. Numbers in the captions are fold-10 numbers unless a caption says development.

## 1. The audit at a glance

![Summary of the audit](gallery/summary.png)

(a) The data protocol: folds 1-8 train, fold 9 is split by patient into val_a (every choice) and val_b (conformal
calibration only), fold 10 is opened once. (b) What the model sees: 2.5 s of a training record with the ECGDeli
waves shaded; the eight independent leads (black) are the only ones perturbations edit. (c) Six families of
pre-registered checks feed one fixed rule that labels each method; on fold 10 all eight are "not trustworthy".
(d) Actions before (grey) and after (blue). Every criterion was fixed before the first explanation was computed.

## 2. Do the maps depend on what the model learned? (fold 10)

![Randomisation checks](gallery/F4_final.png)

(a) Maps after re-initialising the network block by block, from the head down. IG, Input x Gradient and occlusion
keep a median rank correlation of 0.50-0.54 with the original even when every block is random, Saliency and
SmoothGrad 0.27, and Grad-CAM-1D ends at 0.11 without dropping early enough. (b) The same comparison against a
model trained on shuffled labels. (c) Explaining a different class for the same record (0.56-0.70). No method
passes the pre-registered weight-randomisation check.

## 3. Do the maps point at what the model uses? (fold 10)

![Faithfulness](gallery/F5_final.png)

Deleting (top) or inserting (bottom) lead-group chunks in the order a map ranks them, compared with random orderings,
under four ways of removing signal (infill, interpolation, mean, zero; 246-249 valid records of 250). Values above
zero mean the map beats chance. Saliency and SmoothGrad beat chance under all four strategies, IG, Input x Gradient
and occlusion under some, Grad-CAM-1D under none. On the development probe set the faithful methods were different
ones (occlusion and IG-NORM-beat), which is the instability the report discusses.

## 4. Where the model looks, globally (development, by design)

![Global profiles and permutation importance](gallery/F3_dev.png)

This figure is a development figure by design: it was built on development data (probe_val for the profiles,
rank_val for permutation importance) because it fixes the lead ranking used by lead reduction, which had to be
frozen before fold 10 was opened. Top: average IG-low-pass relevance per lead group and wave for correctly classified
records of each class. Bottom: how much the AUROC drops when one lead group is shuffled across records. On fold 10
permutation importance puts the limb group first for every class, hypertrophy included (on development data V5 led
for hypertrophy). The limb group holds two independent leads against one per precordial group, which explains part
of its lead.

## 5. Do methods, seeds and architectures agree? (fold 10)

![Agreement and stability](gallery/F6_final.png)

Left: agreement between pairs of methods at three levels of detail. Right: the same method across seeds of the model
and across the two architectures (dashed: the pre-registered stability bound). Saliency and SmoothGrad are the most
stable (0.91 across seeds, 0.87 across architectures); Grad-CAM-1D barely agrees across architectures (0.16).

## 6. Are the maps clinically plausible, and does that mean anything? (fold 10)

![Localisation](gallery/F7_final.png)

Share of relevance inside the clinical lead-group x wave mask of each subclass, relative to a uniform map (log scale;
the dashed line is "no better than uniform"; 30 records per subclass). IG clears the line for every subclass, but so
does the random control for four of the six, because for contribution maps the limb group sums six leads. Compared
with random maps grouped the same way (exploratory, D-044), IG-low-pass stays 1.8-9.7 times above random for every
subclass, and an edge detector that knows nothing about the model is above random for five of the six. Plausibility
is not faithfulness.

