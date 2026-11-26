"""Saving and loading the results of each step.

Every step writes into results/<step>/: results.json (numbers), arrays.npz (arrays),
figures (.png) and table.md. Later steps read what they need from there.
"""

import datetime
import json
import platform
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
DATA = Path(__file__).resolve().parents[1] / "data"


def step_dir(step):
    path = RESULTS / step
    path.mkdir(parents=True, exist_ok=True)
    return path


def _plain(obj):
    """Convert numpy types so that json can write them."""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def save(step, scalars, arrays=None):
    path = step_dir(step)
    run_info = dict(
        finished=datetime.datetime.now().isoformat(timespec="seconds"),
        python=platform.python_version(),
        numpy=np.__version__,
    )
    with open(path / "results.json", "w") as f:
        json.dump(_plain(dict(scalars, run=run_info)), f, indent=1)
    if arrays:
        np.savez_compressed(path / "arrays.npz", **arrays)
    print("saved", path.relative_to(RESULTS.parent))


def exists(step):
    return (RESULTS / step / "results.json").exists()


def load(step):
    """Numbers and arrays of a finished step."""
    path = RESULTS / step
    if not (path / "results.json").exists():
        raise RuntimeError("Step '%s' has not been run yet. Run it first." % step)
    with open(path / "results.json") as f:
        scalars = json.load(f)
    arrays = {}
    if (path / "arrays.npz").exists():
        arrays = dict(np.load(path / "arrays.npz", allow_pickle=False))
    return scalars, arrays


def save_figure(fig, step, name):
    path = step_dir(step) / (name + ".png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


def markdown_table(rows, header):
    """Print a small table and return it as markdown text."""
    widths = [max(len(str(r[k])) for r in [header] + rows) for k in range(len(header))]

    def line(row):
        return "| " + " | ".join(str(c).ljust(widths[k]) for k, c in enumerate(row)) + " |"

    rule = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    text = "\n".join([line(header), rule] + [line(r) for r in rows])
    print(text)
    return text


def save_table(step, text):
    (step_dir(step) / "table.md").write_text(text)


def read_table(step):
    return (RESULTS / step / "table.md").read_text()
