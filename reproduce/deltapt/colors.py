"""Colours shared by several figures.

RATE_CMAP encodes the nucleation rate beta/H_*. It follows Crameri's batlow (navy, teal,
olive, amber), whose lightness rises monotonically, so it stays ordered in greyscale and
for the common colour-vision deficiencies. The light end stops at a saturated amber that
stays visible as a thin line on white.

SCALE_CMAP encodes the collapse scale L_max calH_max. It is a single red family (cmocean
amp, Crameri bilbao), from wine to blush, chosen to stay clearly apart from RATE_CMAP and
from black.
"""
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

RATE_CMAP = LinearSegmentedColormap.from_list(
    "paper_rate",
    ["#14285F", "#1C5A79", "#2E8A80", "#6FA95C", "#BFB13F", "#E8912F"],
    N=256)

SCALE_CMAP = LinearSegmentedColormap.from_list(
    "paper_scale",
    ["#6E1036", "#8E1F48", "#AA2E52", "#C0425B", "#D25C64", "#DF7A71", "#EB9C85"],
    N=256)

# The ends of each ramp are trimmed, so the darkest line is not read as black and the
# lightest keeps enough chroma.
_RATE_RANGE = (0.03, 0.97)
_SCALE_RANGE = (0.02, 0.96)


def rate_colors(betas):
    """Colours of an ordered list of rates, as a dict beta -> rgba.
    Given an integer n instead, returns a list of n colours."""
    if isinstance(betas, int):
        return [RATE_CMAP(t) for t in np.linspace(*_RATE_RANGE, betas)]
    betas = list(betas)
    return dict(zip(betas, RATE_CMAP(np.linspace(*_RATE_RANGE, len(betas)))))


def scale_colors(n):
    """Colours of n ordered collapse scales."""
    return [SCALE_CMAP(t) for t in np.linspace(*_SCALE_RANGE, n)]


# Letter palette, sampled from the figures of the earlier letter (blue, olive, red, green).
LETTER_BLUE = "#2087c7"
LETTER_OLIVE = "#b9a700"
LETTER_RED = "#d24b31"
LETTER_GREEN = "#1e9972"
LETTER_LIGHT_BLUE = "#d2e7f4"
LETTER_LIGHT_RED = "#f6dbd6"
LETTER_GREY = "#5a5a5a"
