"""Labeled input preparation and model-grid alignment."""

from dataclasses import dataclass
import math
import warnings

import numpy as np
import pandas as pd


@dataclass
class Alignment:
    beta: pd.DataFrame
    measured: pd.Series
    coverage: float
    filled_probes: int


@dataclass
class TrainingData:
    source: pd.DataFrame
    target: pd.DataFrame
    source_annotation: pd.DataFrame
    target_annotation: pd.DataFrame
    train_samples: tuple
    val_samples: tuple


def clean_probe_ids(ids):
    """Remove the underscore suffix while retaining input order."""
    index = pd.Index(ids)
    if index.hasnans:
        raise ValueError("Probe IDs must not be missing")
    return pd.Index([str(value).split("_", 1)[0] for value in index], name=index.name)


def prepare_input(x, probe_ids=None, value="beta"):
    """Validate probe-by-sample input without aggregating duplicate beta rows."""
    if value not in ("beta", "M"):
        raise ValueError("value must be beta or M")
    if isinstance(x, pd.DataFrame):
        if probe_ids is not None:
            raise ValueError("probe_ids is only accepted with array input")
        beta = x.copy()
    else:
        if probe_ids is None:
            raise ValueError("Array input requires probe_ids")
        beta = pd.DataFrame(np.asarray(x), index=probe_ids)
    if beta.empty:
        raise ValueError("Input must contain probes and samples")
    beta.index = clean_probe_ids(beta.index)
    if not beta.index.is_unique or not beta.columns.is_unique:
        raise ValueError("Normalized probe IDs and sample names must be unique")
    beta = beta.astype(float)
    values = beta.to_numpy()
    if np.isinf(values).any():
        raise ValueError("Input must be finite or NaN")
    if value == "M":
        magnitude = np.exp2(-np.abs(values))
        values = np.where(values >= 0, 1 / (1 + magnitude), magnitude / (1 + magnitude))
        beta = pd.DataFrame(values, index=beta.index, columns=beta.columns)
    elif ((values < 0) | (values > 1)).any():
        raise ValueError("Beta values must be in the range [0, 1]")
    return beta


def prepare_annotation(annotation):
    """Normalize annotation and keep its first record per probe ID."""
    result = annotation.copy()
    result = result.rename(columns={name: replacement for name, replacement
                           in (("CHR", "chr"), ("MAPINFO", "pos"))
                           if replacement not in result.columns})
    if not {"ID", "chr", "pos"}.issubset(result.columns):
        raise ValueError("Annotation requires ID, chr, and pos columns")
    result = result.loc[:, ["ID", "chr", "pos"]].dropna()
    result["ID"] = clean_probe_ids(result["ID"]).to_numpy()
    chromosome = pd.to_numeric(result["chr"].astype(str).str.replace(
        r"^chr", "", regex=True), errors="coerce")
    keep = chromosome.between(1, 22) & chromosome.mod(1).eq(0)
    if not keep.all():
        warnings.warn("Ignoring annotation outside autosomes 1-22", stacklevel=2)
    result = result.loc[keep].copy()
    result["chr"] = chromosome.loc[keep].astype(int)
    positions = pd.to_numeric(result["pos"], errors="raise")
    if not (np.isfinite(positions) & positions.gt(0) & positions.mod(1).eq(0)).all():
        raise ValueError("Annotation positions must be positive integers")
    result["pos"] = positions.astype(np.int64)
    result = result.drop_duplicates("ID", keep="first")
    return result.sort_values(["chr", "pos"], kind="stable").reset_index(drop=True)


def fill_missing(beta, global_fallback=False):
    """Fill probe means first, then optionally use the post-fill global mean."""
    result = beta.T.fillna(beta.T.mean()).T
    if global_fallback and result.isna().any().any():
        values = result.to_numpy()
        observed = values[np.isfinite(values)]
        if not observed.size:
            raise ValueError("Cannot fill a grid without observed beta values")
        result = result.fillna(observed.mean())
    return result


def align_to_grid(beta, probe_ids):
    """Reindex by exact grid ID order before computing coverage or filling."""
    beta = prepare_input(beta)
    grid = pd.Index(probe_ids)
    if grid.empty or not grid.is_unique:
        raise ValueError("Model grid must contain unique probe IDs")
    aligned = beta.reindex(grid)
    measured = aligned.notna().any(axis=1)
    filled_probes = int(aligned.isna().any(axis=1).sum())
    coverage = float(measured.mean())
    filled = fill_missing(aligned, global_fallback=True)
    if coverage < .8:
        warnings.warn(f"Source grid coverage is {coverage:.1%}, below 80%", stacklevel=2)
    return Alignment(filled, measured, coverage, filled_probes)


def split_samples(samples, val_samples=None, val_frac=.1, seed=0):
    """Return disjoint sample names with deterministic validation selection."""
    samples = tuple(samples)
    if len(samples) < 2 or not pd.Index(samples).is_unique:
        raise ValueError("At least two unique samples are required")
    if val_samples is None:
        if not 0 < val_frac < 1:
            raise ValueError("val_frac must be between zero and one")
        count = min(len(samples) - 1, max(1, math.ceil(len(samples) * val_frac)))
        chosen = np.random.default_rng(seed).choice(len(samples), size=count, replace=False)
        selected = {samples[index] for index in chosen}
        val = tuple(sample for sample in samples if sample in selected)
    else:
        val = tuple(val_samples)
        if not val or not pd.Index(val).is_unique or not set(val).issubset(samples):
            raise ValueError("Validation samples must be unique names from the input")
    train = tuple(sample for sample in samples if sample not in set(val))
    if not train:
        raise ValueError("Validation cannot contain every sample")
    return train, val


def prepare_training(source, target, annotation, val_samples=None, val_frac=.1, seed=0):
    """Align paired cohorts and fill partial missingness before splitting."""
    source, target = prepare_input(source), prepare_input(target)
    if set(source.columns) != set(target.columns):
        raise ValueError("Paired source and target sample names must match")
    target = target.loc[:, source.columns]
    annotation = prepare_annotation(annotation)

    def annotated(beta):
        selected = annotation.loc[annotation["ID"].isin(beta.index)].copy()
        if selected.empty:
            raise ValueError("No input probes match autosomal annotation")
        if len(selected) < len(beta):
            warnings.warn("Ignoring probes without autosomal annotation", stacklevel=3)
        arranged = beta.loc[selected["ID"]]
        return fill_missing(arranged), selected.reset_index(drop=True)

    source, src_annotation = annotated(source)
    target, tgt_annotation = annotated(target)
    train, val = split_samples(source.columns, val_samples, val_frac, seed)
    return TrainingData(source, target, src_annotation, tgt_annotation, train, val)
