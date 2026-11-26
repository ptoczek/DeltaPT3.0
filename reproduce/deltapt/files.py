"""Where data are read and where figures are written.

The data directory defaults to reproduce/data and can be moved with the environment
variable DELTAPT_DATA. Figures go to reproduce/output, or to DELTAPT_OUTPUT, or to the
--out directory given to a figure script.
"""
import json
import os
from pathlib import Path

REPRODUCE = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("DELTAPT_DATA", REPRODUCE / "data"))
OUTPUT = Path(os.environ.get("DELTAPT_OUTPUT", REPRODUCE / "output"))


def data_path(*parts):
    """Path of a file or folder inside the data directory. Fails early if it is missing."""
    path = DATA.joinpath(*parts)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the data first (see data/README.md), "
            f"or point DELTAPT_DATA to the data directory.")
    return path


def load_json(*parts):
    with open(data_path(*parts)) as f:
        return json.load(f)


def output_dir(out=None):
    path = Path(out) if out else OUTPUT
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_figure(fig, name, out=None, **savefig_kwargs):
    """Write fig to <out>/<name>. The creation date is left out, so that two runs give
    the same file."""
    path = output_dir(out) / name
    fig.savefig(path, metadata={"CreationDate": None}, **savefig_kwargs)
    print("wrote", path)
    return path
