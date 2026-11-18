"""Two-stage NMF with a fixed source basis during projection."""

from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from ._latent import GRID_KEYS, validate_grid_metadata
from ._torch import resolve_device
from .binning import _positive_integer


_EPS = 1e-10
_TOL = 1e-10
_MAX_ITER = 5000


@dataclass
class NMFBasis:
    W1: torch.Tensor
    W2: torch.Tensor
    beta: int = 2
    source_columns: tuple = ()
    target_columns: tuple = ()
    source_attrs: dict = field(default_factory=dict)
    target_attrs: dict = field(default_factory=dict)
    n_samples: int = 0
    n_iter: int = 0
    loss: float = float("nan")
    seed: int = 0
    rng_state: torch.Tensor | None = None
    fit_samples: tuple = ()


def _generator(seed, generator):
    if generator is not None:
        if generator.device.type != "cpu":
            raise ValueError("Initialization requires a CPU generator")
        return generator
    return torch.Generator(device="cpu").manual_seed(seed)


def _initialize(shape, rank, generator):
    """Match torchnmf 0.3.5: draw absolute-normal W before H on CPU."""
    samples, features = shape
    W = torch.randn(features, rank, generator=generator).abs()
    H = torch.randn(samples, rank, generator=generator).abs()
    return W, H


def _projection_generator(basis, seed=None, generator=None):
    if generator is not None:
        return _generator(seed, generator)
    if basis.rng_state is not None and (seed is None or seed == basis.seed):
        return torch.Generator(device="cpu").set_state(basis.rng_state.clone())
    result = _generator(basis.seed if seed is None else seed, None)
    if basis.n_samples:
        _initialize((basis.n_samples, basis.W1.shape[0] + basis.W2.shape[0]),
                    basis.W1.shape[1], result)
    return result


def _validate(frame):
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Encodings must be a nonempty sample-by-feature DataFrame")
    if not frame.index.is_unique or not frame.columns.is_unique:
        raise ValueError("Encoding sample names and feature columns must be unique")
    values = np.ascontiguousarray(frame.to_numpy(dtype=np.float32))
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Encodings must contain finite nonnegative values")
    return values


def _loss(V, W, H, beta):
    WH = H @ W.T + _EPS
    divergence = (V * torch.log((V + _EPS) / WH) - V + WH
                  if beta == 1 else .5 * (V - WH) ** 2)
    return divergence.sum().mul(2).sqrt().item()


@torch.no_grad()
def _fit(V, W, H, beta, update_w):
    initial = previous = _loss(V, W, H, beta)
    if initial == 0:
        return 0, initial
    ones = torch.ones_like(V) if beta == 1 else None
    for iteration in range(1, _MAX_ITER + 1):
        if update_w:
            WH = H @ W.T + _EPS
            numerator = V / WH if beta == 1 else V
            denominator = ones if beta == 1 else WH
            W *= (numerator.T @ H) / (denominator.T @ H + _EPS)
        WH = H @ W.T + _EPS
        numerator = V / WH if beta == 1 else V
        denominator = ones if beta == 1 else WH
        H *= (numerator @ W) / (denominator @ W + _EPS)
        if iteration % 10 == 0:
            current = _loss(V, W, H, beta)
            if (previous - current) / initial < _TOL:
                break
            previous = current
    return iteration, _loss(V, W, H, beta)


def fit_basis(enc_src, enc_tgt, rank=400, beta=2, seed=0, test_samples=None,
              device="cpu", generator=None):
    """Fit on paired non-test samples and split W at the true source width."""
    _validate(enc_src)
    _validate(enc_tgt)
    validate_grid_metadata(enc_src)
    validate_grid_metadata(enc_tgt)
    if set(enc_src.index) != set(enc_tgt.index):
        raise ValueError("Source and target encoding sample names must match")
    if beta not in (1, 2):
        raise ValueError("beta must be 1 or 2")
    rank = _positive_integer(rank, "rank")
    source, target = enc_src, enc_tgt.loc[enc_src.index]
    if test_samples is not None:
        if not set(test_samples).issubset(source.index):
            raise ValueError("Unknown test sample names")
        source, target = source.drop(list(test_samples)), target.drop(list(test_samples))
    source_values, target_values = _validate(source), _validate(target)
    values = np.concatenate([source_values, target_values], axis=1)
    device = resolve_device(device)
    V = torch.tensor(values, device=device)
    generator = _generator(seed, generator)
    W, H = _initialize(V.shape, rank, generator)
    W, H = W.to(device), H.to(device)
    iterations, loss = _fit(V, W, H, beta, update_w=True)
    width = source.shape[1]
    return NMFBasis(W[:width].clone(), W[width:].clone(), beta,
                    tuple(source.columns), tuple(target.columns),
                    deepcopy(enc_src.attrs), deepcopy(enc_tgt.attrs),
                    len(source), iterations, loss, generator.initial_seed(),
                    generator.get_state().clone(), tuple(source.index))


def project(enc_src, basis, seed=None, device=None, generator=None):
    """Continue stage-one RNG, update H, and predict with the stored W2."""
    _validate(enc_src)
    source_columns = basis.source_columns or tuple(range(basis.W1.shape[0]))
    target_columns = basis.target_columns or tuple(range(basis.W2.shape[0]))
    if set(enc_src.columns) != set(source_columns):
        raise ValueError("Source latent columns do not match the basis")
    bound_basis = any(key in basis.source_attrs for key in GRID_KEYS)
    if not bound_basis and any(key in enc_src.attrs for key in GRID_KEYS):
        raise ValueError("Basis lacks source grid metadata for this grid-bound input")
    validate_grid_metadata(enc_src, basis.source_attrs if bound_basis else None,
                           required=bound_basis)
    values = _validate(enc_src.loc[:, list(source_columns)])
    if basis.beta not in (1, 2):
        raise ValueError("beta must be 1 or 2")
    if basis.W1.ndim != 2 or basis.W2.ndim != 2 or basis.W1.shape[1] != basis.W2.shape[1]:
        raise ValueError("Basis factors must have the same rank")
    device = basis.W1.device if device is None else resolve_device(device)
    V = torch.tensor(values, device=device)
    W1 = basis.W1.detach().to(device=device, dtype=torch.float32)
    W2 = basis.W2.detach().to(device=device, dtype=torch.float32)
    H = torch.randn(len(enc_src), W1.shape[1],
                    generator=_projection_generator(basis, seed, generator)).abs().to(device)
    _fit(V, W1, H, basis.beta, update_w=False)
    result = pd.DataFrame((H @ W2.T).cpu().numpy(), index=enc_src.index,
                          columns=list(target_columns))
    result.attrs.update(deepcopy(basis.target_attrs))
    return result
