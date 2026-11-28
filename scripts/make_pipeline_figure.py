"""Figure 1 of the report: the audit pipeline (data -> models -> explanations -> evaluation -> actions).

uv run python scripts/make_pipeline_figure.py   -> report/figures/F0_pipeline.{pdf,png}
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from ecgxai.data import REPO_ROOT

STAGES = [
    ("Data", "PTB-XL 1.0.3, 100 Hz\nPTB-XL+ features\nfolds 1-8 / 9 / 10\nfrozen probe sets"),
    ("Models", "1D ResNet (5 seeds)\nXResNet, subclass\ncontrols R4, R4b, R9\nglass-box LR / EBM"),
    ("Explanations", "8 local methods\n3 controls\nlead groups x time\nphysical perturbations"),
    ("Evaluation", "pre-registered P2-P7\nsanity, faithfulness,\nrobustness, stability,\nlocalisation, artefact"),
    ("Actions", "lead reduction\nfairness, noise\ncalibration, conformal\ntrust scorecard (P9)"),
]


def main() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 1.55))
    ax.set_xlim(0, 10.8)
    ax.set_ylim(0, 2)
    ax.axis("off")
    w, gap = 1.88, 0.33
    for i, (title, body) in enumerate(STAGES):
        x = 0.05 + i * (w + gap)
        ax.add_patch(
            FancyBboxPatch(
                (x, 0.08), w, 1.84, boxstyle="round,pad=0.02,rounding_size=0.08", fc="#eef3f8", ec="#46607a", lw=0.8
            )
        )
        ax.text(x + w / 2, 1.68, title, ha="center", va="center", fontsize=8.5, weight="bold", color="#1f3346")
        ax.text(x + w / 2, 0.82, body, ha="center", va="center", fontsize=5.9, color="#1f3346", linespacing=1.35)
        if i < len(STAGES) - 1:
            ax.add_patch(
                FancyArrowPatch(
                    (x + w + 0.03, 1.0), (x + w + gap - 0.03, 1.0), arrowstyle="-|>", mutation_scale=8, color="#46607a"
                )
            )
    out = REPO_ROOT / "report" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"F0_pipeline.{ext}", bbox_inches="tight", dpi=200)
    print(f"[figure] {out / 'F0_pipeline.pdf'}")


if __name__ == "__main__":
    main()
