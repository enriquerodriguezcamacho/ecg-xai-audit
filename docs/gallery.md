# Gallery

Six figures that carry most of the argument. The pipeline diagram is final. The other five come from the development
probe set (official GPU outputs, R1 seed 0) and will be swapped for their fold-10 versions once the frozen evaluation
is in [FINAL]. Numbers in the captions are development numbers unless marked otherwise.

## 1. The audit pipeline

![Pipeline](gallery/F0_pipeline.png)

Data, models, explanations, evaluation and actions, in that order. Every pass/fail criterion was fixed before the
first explanation was computed, and the test fold was opened once, after everything upstream was frozen.

## 2. Do the maps depend on what the model learned?

![Randomisation checks](gallery/F4_dev.png)

Left: maps after re-initialising the network block by block, from the head down. IG, Input x Gradient and occlusion
keep a rank correlation of about 0.5 with the original even when every layer is random; only Grad-CAM-1D drops
clearly. Middle: the same comparison against a model trained on shuffled labels. Right: explaining a different class
for the same record. No method passes the pre-registered weight-randomisation bound. Fold 10: [FINAL].

## 3. Do the maps point at what the model uses?

![Faithfulness](gallery/F5_dev.png)

Deleting (top) or inserting (bottom) lead-group chunks in the order a map ranks them, compared with random orderings,
under three ways of removing signal. Values above zero mean the map beats chance. Every non-control method does under mean
replacement; under interpolation and zero replacement IG-zero, IG-low-pass and Input x Gradient do not clear the
random floor. Infill and fold 10: [FINAL].

## 4. Where the model looks, globally

![Global profiles and permutation importance](gallery/F3_dev.png)

Top: average IG-low-pass relevance per lead group and wave for correctly classified records of each class. Bottom:
how much the AUROC drops when one lead group is shuffled across records, which is an intervention rather than an
attribution. Both put the limb leads and the QRS complex first; for hypertrophy the largest drop is V5. The limb group
holds two independent leads against one per precordial group, which explains part of its lead. Fold 10: [FINAL].

## 5. Do methods, seeds and architectures agree?

![Agreement and stability](gallery/F6_dev.png)

Left: agreement between pairs of methods at three levels of detail. Right: the same method across seeds of the model
and across the two architectures (dashed: the pre-registered stability bound). Saliency and SmoothGrad are the most
stable (0.90 across seeds); Grad-CAM-1D barely agrees across architectures (0.15). Fold 10: [FINAL].

## 6. Are the maps clinically plausible, and does that mean anything?

![Localisation](gallery/F7_dev.png)

Share of relevance inside the clinical lead-group x wave mask of each subclass, relative to a uniform map (log scale;
the dashed line is "no better than uniform"). IG clears the line for every subclass, but so does the random control on
the masks that contain the limb group, because that group sums six leads. Compared with random maps grouped the same
way (an exploratory check, D-044), IG stays 1.8-12 times above random, and so does an edge detector that knows nothing
about the model for five of the six subclasses. Plausible-looking maps are cheap here. Fold 10: [FINAL].
