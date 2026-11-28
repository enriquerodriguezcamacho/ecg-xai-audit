"""Figure style and the project palettes, defined once (.claude/rules/figures.md, docs/FIGURES.md).

Paper style (report v2): vector PDF, the body font of the report (TeX Gyre Pagella) at 8-9 pt at printed size,
greys plus one accent from the Okabe-Ito palette (colourblind-safe), panel labels (a), (b), ... instead of titles,
no boxes with rounded corners or shadows. Figures are drawn at their printed width (``TEXTWIDTH`` inches for a full
column of the report) and included at that width, so the font sizes here are the printed sizes.
"""

from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager

OKABE_ITO: tuple[str, ...] = ("#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000")
ACCENT = "#0072B2"  # Okabe-Ito blue: the single accent colour
ACCENT2 = "#D55E00"  # Okabe-Ito vermillion: only where a second category must stand out (never against green)
GREYS = ("#222222", "#555555", "#888888", "#BBBBBB", "#E5E5E5")
SEQUENTIAL = "cividis"
SEQUENTIAL_ALT = "viridis"
DIVERGING = "PuOr"
DPI = 200
TEXTWIDTH = 6.93  # inches: A4 with 1.7 cm side margins (report/metadata.yaml)
FONT = "TeX Gyre Pagella"
FONT_DIRS = (Path("/usr/share/texmf/fonts/opentype/public/tex-gyre"), Path("/usr/share/fonts"))
FONT_SIZE = 8.5


def _register_font() -> str:
    """Register the report's body font with matplotlib; fall back to the default serif if it is not installed."""
    found = False
    for d in FONT_DIRS:
        for f in sorted(d.rglob("texgyrepagella-*.otf")) if d.is_dir() else []:
            font_manager.fontManager.addfont(str(f))
            found = True
    return FONT if found else "serif"


def apply() -> None:
    """Set matplotlib defaults used by every project figure."""
    family = _register_font()
    mpl.rcParams.update(
        {
            "axes.prop_cycle": mpl.cycler(color=[ACCENT, GREYS[1], ACCENT2, GREYS[2], *OKABE_ITO]),
            "figure.dpi": 100,
            "savefig.dpi": DPI,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "pdf.fonttype": 42,
            "font.family": family,
            "mathtext.fontset": "custom",
            "mathtext.rm": family,
            "mathtext.it": f"{family}:italic",
            "font.size": FONT_SIZE,
            "axes.titlesize": FONT_SIZE,
            "axes.labelsize": FONT_SIZE,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "lines.linewidth": 1.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": GREYS[0],
            "axes.labelcolor": GREYS[0],
            "xtick.color": GREYS[0],
            "ytick.color": GREYS[0],
            "image.cmap": SEQUENTIAL,
        }
    )


def panel(ax, letter: str, x: float = -0.02, y: float = 1.0) -> None:
    """Panel label "(a)" at the top left of ``ax`` (axes coordinates), in the body font, bold."""
    ax.text(x, y, f"({letter})", transform=ax.transAxes, ha="right", va="bottom", fontsize=9, fontweight="bold")


def save(fig, out: Path, fig_id: str) -> list[Path]:
    """Write ``out/<fig_id>.pdf`` (vector, for the report) and ``.png`` (gallery, README)."""
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{fig_id}.pdf", out / f"{fig_id}.png"]
    for p in paths:
        fig.savefig(p)
    import matplotlib.pyplot as plt

    plt.close(fig)
    return paths
