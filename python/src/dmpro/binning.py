"""Probe layouts and chromosome-specific bin parameters."""

from dataclasses import dataclass
import operator
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class BinLayout:
    probe_ids: tuple[str, ...]
    bin_size: int
    step_size: int
    starts: tuple[int, ...]

    @property
    def n_bins(self):
        return len(self.starts)


def _positive_integer(value, name):
    try:
        result = operator.index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be a positive integer") from error
    if isinstance(value, bool) or result < 1:
        raise ValueError(f"{name} must be a positive integer")
    return result


def make_bins(probe_ids, bin_size, step_size):
    """Apply the original sliding-bin rule without removing repeated tails."""
    ids = tuple(probe_ids)
    if not ids or not pd.Index(ids).is_unique:
        raise ValueError("Probe IDs must be nonempty and unique")
    size = _positive_integer(bin_size, "bin_size")
    step = _positive_integer(step_size, "step_size")
    if size > len(ids):
        return BinLayout(ids, len(ids), step, (0,))
    starts = []
    for start in range(0, len(ids), step):
        if start + size > len(ids):
            starts.append(len(ids) - size)
            break
        starts.append(start)
    return BinLayout(ids, size, step, tuple(starts))


def load_bin_table(name):
    """Load the original evo, gtp, or vhas parameter table."""
    names = {"evo": "EVO", "gtp": "GTP", "vhas": "VHAS"}
    try:
        filename = names[name.lower()] + "_bin_size.csv"
    except (KeyError, AttributeError) as error:
        raise ValueError("Unknown bin table; choose evo, gtp, or vhas") from error
    return pd.read_csv(Path(__file__).parent / "resources" / filename)


def bin_parameters(table, platform, chromosome):
    """Return the unique bin and step for one platform/chromosome."""
    rows = table.loc[(table["platform"] == platform)
                     & (table["chr"] == int(chromosome))]
    if len(rows) != 1:
        raise ValueError("Expected exactly one platform/chromosome bin row")
    return (_positive_integer(rows.iloc[0]["bin_size"], "bin_size"),
            _positive_integer(rows.iloc[0]["step_size"], "step_size"))


def generate_bin_table(annotation, platform, bin_size=4000, step_size=None):
    """Use fixed requested sizes, shortened to each chromosome's probe count."""
    size = _positive_integer(bin_size, "bin_size")
    step = _positive_integer(step_size if step_size is not None
                             else max(1, size // 2), "step_size")
    rows = [(platform, int(chromosome), min(size, len(group)), step)
            for chromosome, group in annotation.groupby("chr", sort=True)]
    return pd.DataFrame(rows, columns=["platform", "chr", "bin_size", "step_size"])
