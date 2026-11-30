"""Matplotlib settings of the two papers.

Long paper: STIX serif text and mathtext, so labels match the LaTeX body, a closed frame
with ticks pointing in on all four sides, and a thin square legend frame.

Letter: the look of the earlier PRL letter of the same group (Franciolini, Gouttenoire,
Jinno, PRL 136 (2026) 171404). The canvas is 6.0 x 4.15 in, set at 0.48 textwidth, so
labels land at about 8.5 pt on the page.

Call one of the two functions once, before the first figure is created. A script that
needs a different value overrides it after the call.
"""
import matplotlib as mpl

_PAPER_TEXT = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 11.0,
    "axes.labelsize": 12.5,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 10.2,
}

_PAPER_FRAME = {
    "axes.linewidth": 0.9,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 5.0,
    "ytick.major.size": 5.0,
    "xtick.minor.size": 2.6,
    "ytick.minor.size": 2.6,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "xtick.minor.width": 0.7,
    "ytick.minor.width": 0.7,
    "axes.axisbelow": True,
}

_PAPER_LEGEND = {
    "legend.frameon": True,
    "legend.framealpha": 0.93,
    "legend.edgecolor": "0.75",
    "legend.fancybox": False,
    "legend.borderpad": 0.42,
    "legend.handlelength": 1.8,
    "legend.labelspacing": 0.30,
}

# Type 42 embeds TrueType fonts, which journals accept.
_PAPER_OUTPUT = {
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
}


def apply_paper_style(scale=1.0):
    """Style of the long paper. scale shrinks or enlarges every font size together."""
    params = {**_PAPER_TEXT, **_PAPER_FRAME, **_PAPER_LEGEND, **_PAPER_OUTPUT}
    if scale != 1.0:
        for key in _PAPER_TEXT:
            if key not in ("font.family", "mathtext.fontset"):
                params[key] = params[key] * float(scale)
    mpl.rcParams.update(params)


LETTER_FIGSIZE = (6.0, 4.15)


def apply_letter_style():
    """Style of the letter."""
    mpl.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 14.0,
        "axes.labelsize": 17.0,
        "xtick.labelsize": 14.0,
        "ytick.labelsize": 14.0,
        "legend.fontsize": 13.0,
        "axes.linewidth": 1.5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 7.0,
        "ytick.major.size": 7.0,
        "xtick.minor.size": 3.5,
        "ytick.minor.size": 3.5,
        "xtick.major.width": 1.3,
        "ytick.major.width": 1.3,
        "xtick.minor.width": 0.9,
        "ytick.minor.width": 0.9,
        "xtick.major.pad": 5.0,
        "ytick.major.pad": 5.0,
        "lines.linewidth": 2.2,
        "legend.frameon": True,
        "legend.framealpha": 1.0,
        "legend.edgecolor": "0.15",
        "legend.fancybox": False,
        "legend.borderpad": 0.45,
        "legend.handlelength": 1.6,
        "legend.labelspacing": 0.30,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.0,
        "patch.linewidth": 1.0,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    })
