"""Figure style and the project palettes, defined once (.claude/rules/figures.md, docs/FIGURES.md)."""

import matplotlib as mpl

OKABE_ITO: tuple[str, ...] = ("#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000")
SEQUENTIAL = "cividis"
SEQUENTIAL_ALT = "viridis"
DIVERGING = "PuOr"
DPI = 200


def apply() -> None:
    """Set matplotlib defaults used by every project figure."""
    mpl.rcParams.update(
        {
            "axes.prop_cycle": mpl.cycler(color=list(OKABE_ITO)),
            "figure.dpi": 100,
            "savefig.dpi": DPI,
            "savefig.bbox": "tight",
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "image.cmap": SEQUENTIAL,
        }
    )
