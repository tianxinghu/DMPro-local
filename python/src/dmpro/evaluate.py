"""Label-aligned chromosome and pooled imputation metrics."""

import warnings

import numpy as np
import pandas as pd

from .annotation import load_annotation
from .prepare import prepare_annotation, prepare_input
from .result import ImputationResult


def _correlations(prediction, truth, mask):
    count = mask.sum(axis=1)
    x = np.where(mask, prediction, 0.)
    y = np.where(mask, truth, 0.)
    xmean = np.divide(x.sum(axis=1), count, out=np.zeros(len(x)), where=count > 0)
    ymean = np.divide(y.sum(axis=1), count, out=np.zeros(len(y)), where=count > 0)
    x = np.where(mask, prediction - xmean[:, None], 0.)
    y = np.where(mask, truth - ymean[:, None], 0.)
    denominator = np.sqrt((x * x).sum(axis=1) * (y * y).sum(axis=1))
    varying_x = (np.where(mask, prediction, -np.inf).max(axis=1)
                 > np.where(mask, prediction, np.inf).min(axis=1))
    varying_y = (np.where(mask, truth, -np.inf).max(axis=1)
                 > np.where(mask, truth, np.inf).min(axis=1))
    return np.divide((x * y).sum(axis=1), denominator, out=np.full(len(x), np.nan),
                     where=(count >= 2) & (denominator > 0) & varying_x & varying_y)


def evaluate(pred, truth, train_mean=None, annotation=None):
    """Mean sample RMSE pools probes first; probe Pearson is across samples."""
    if isinstance(pred, ImputationResult):
        annotation = pred.annotation if annotation is None else annotation
        pred = pred.beta
    pred, truth = prepare_input(pred), prepare_input(truth)
    probes = pred.index.intersection(truth.index, sort=False)
    samples = pred.columns.intersection(truth.columns, sort=False)
    if probes.empty or samples.empty:
        raise ValueError("Prediction and truth have no probe/sample label overlap")
    P = pred.loc[probes, samples].to_numpy()
    T = truth.loc[probes, samples].to_numpy()
    mask = np.isfinite(P) & np.isfinite(T)
    if not mask.any():
        raise ValueError("No finite prediction/truth pairs in the label overlap")
    if (len(probes) != len(pred) or len(probes) != len(truth)
            or len(samples) != pred.shape[1] or len(samples) != truth.shape[1]
            or not mask.all()):
        warnings.warn("Evaluating label overlap and finite pairs only; inspect metric counts",
                      stacklevel=2)
    if annotation is None:
        frames = []
        for platform in ('HM450', 'EPIC', 'EPIC_V2'):
            reference = load_annotation(platform)
            frames.append(reference.loc[reference['ID'].isin(probes)])
        reference = pd.concat(frames, ignore_index=True)
        counts = reference.groupby('ID')['chr'].nunique()
        ambiguous = counts.index[counts > 1]
        if len(ambiguous):
            warnings.warn('Ambiguous native chromosome assignments; supply annotation explicitly', stacklevel=2)
        annotation = reference.loc[~reference['ID'].isin(ambiguous)].drop_duplicates('ID', keep='first')
    elif "ID" not in annotation.columns:
        annotation = annotation.reset_index().rename(columns={annotation.index.name or "index": "ID"})
    annotation = prepare_annotation(annotation)
    chromosomes = annotation.set_index("ID")["chr"].reindex(probes)
    groups = [("all", np.ones(len(probes), dtype=bool))]
    groups += [(int(chromosome), chromosomes.eq(chromosome).to_numpy())
               for chromosome in sorted(chromosomes.dropna().unique())]
    if chromosomes.isna().any():
        warnings.warn("Unknown probe chromosomes are grouped as unknown", stacklevel=2)
        groups.append(("unknown", chromosomes.isna().to_numpy()))
    methods = [("model", P)]
    if train_mean is not None:
        if not isinstance(train_mean, pd.Series) or not train_mean.index.is_unique:
            raise ValueError("train_mean must be a uniquely probe-labeled Series")
        mean = train_mean.reindex(probes).to_numpy(dtype=float)
        if not np.isfinite(mean).all() or ((mean < 0) | (mean > 1)).any():
            raise ValueError("train_mean must cover evaluated probes with valid beta values")
        methods.append(("train_mean", np.broadcast_to(mean[:, None], P.shape)))
    rows = []
    for method, prediction in methods:
        for chromosome, selected in groups:
            valid = mask[selected]
            count = valid.sum(axis=0)
            errors = np.where(valid, prediction[selected] - T[selected], 0.)
            rmse = np.sqrt(np.divide((errors ** 2).sum(axis=0), count,
                           out=np.full(len(samples), np.nan), where=count > 0))
            pearson = _correlations(prediction[selected], T[selected], valid)
            finite = pearson[np.isfinite(pearson)]
            common = {"method": method, "chr": chromosome,
                      "n_probes": int(valid.any(axis=1).sum()),
                      "n_samples": int((count > 0).sum()),
                      "n_input_probes": int(selected.sum()), "n_input_samples": len(samples)}
            rows.append(dict(common, scope="summary", sample=None,
                rmse=float(np.nanmean(rmse)) if np.isfinite(rmse).any() else np.nan,
                pearson_mean=float(finite.mean()) if len(finite) else np.nan,
                pearson_median=float(np.median(finite)) if len(finite) else np.nan,
                n_values=int(valid.sum())))
            for index, sample in enumerate(samples):
                rows.append(dict(common, scope="sample", sample=sample, rmse=rmse[index],
                                 pearson_mean=np.nan, pearson_median=np.nan,
                                 n_probes=int(count[index]), n_samples=int(count[index] > 0),
                                 n_values=int(count[index])))
    return pd.DataFrame(rows)
