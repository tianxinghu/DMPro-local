"""Labeled training, encoding, and overlapping-bin decoding."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import math
import warnings

import numpy as np
import pandas as pd
import torch
from torch import nn

from ._latent import validate_grid_metadata
from ._torch import resolve_device, seeded_rng
from .binning import BinLayout, _positive_integer, make_bins
from .model import ConvAutoencoder1D
from .prepare import align_to_grid, fill_missing, prepare_input, split_samples


@dataclass
class AEFit:
    model: nn.Module
    layout: BinLayout
    history: pd.DataFrame
    train_samples: tuple
    val_samples: tuple
    best_epoch: int
    selected_epoch: int


def balanced_batches(n_samples, batch_size=None):
    """Balance batches; the requested size is a target, not a strict maximum."""
    n = _positive_integer(n_samples, "n_samples")
    if batch_size is None:
        return (slice(0, n),)
    size = _positive_integer(batch_size, "batch_size")
    count = min(math.ceil(n / size), max(1, n // 3))
    quotient, remainder = divmod(n, count)
    lengths = [quotient + (index < remainder) for index in range(count)]
    edges = np.cumsum([0] + lengths)
    return tuple(slice(int(start), int(stop)) for start, stop in zip(edges[:-1], edges[1:]))


@contextmanager
def _evaluating(model):
    training = model.training
    model.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        model.train(training)


def _device(model):
    return next(model.parameters(), torch.empty(0)).device


def _metadata(model, layout):
    return {"probe_ids": layout.probe_ids, "bin_starts": layout.starts,
            "latent_width": model.encoded_size}


def encode(model, beta, layout, batch_size=None):
    """Reindex to the trained grid and concatenate latent blocks in bin order."""
    beta = align_to_grid(beta, layout.probe_ids).beta
    if beta.shape[1] < 10:
        warnings.warn("Encoding fewer than 10 samples changes batch statistics", stacklevel=2)
    batches = balanced_batches(beta.shape[1], batch_size)
    device = _device(model)
    blocks = []
    with _evaluating(model):
        for start in layout.starts:
            values = beta.iloc[start:start + layout.bin_size].to_numpy().T
            parts = [model.encode(torch.tensor(values[batch], dtype=torch.float32,
                                 device=device).unsqueeze(1)).cpu().numpy()
                     for batch in batches]
            blocks.append(np.concatenate(parts, axis=0))
    latent = pd.DataFrame(np.concatenate(blocks, axis=1), index=beta.columns)
    latent.attrs.update(_metadata(model, layout))
    return latent


def _validate_latent_frame(latent, expected):
    if not isinstance(latent, pd.DataFrame) or latent.empty:
        raise ValueError("latent must be a nonempty sample-by-feature DataFrame")
    if latent.shape[1] != expected:
        raise ValueError("Latent width does not match the model bin layout")
    if list(map(str, latent.columns)) != list(map(str, range(expected))):
        raise ValueError("Latent columns must retain their original block order")
    if not latent.index.is_unique or not np.isfinite(latent.to_numpy()).all():
        raise ValueError("Latent sample names must be unique and values finite")


def bind_latent(latent, layout, encodings_size=128):
    """Explicitly associate metadata-free legacy encodings with their known grid."""
    width = _positive_integer(encodings_size, "encodings_size")
    _validate_latent_frame(latent, layout.n_bins * width)
    metadata = {"probe_ids": layout.probe_ids, "bin_starts": layout.starts,
                "latent_width": width}
    validate_grid_metadata(latent, metadata)
    result = latent.copy()
    result.attrs.update(metadata)
    return result


def decode(model, latent, layout, batch_size=None):
    """Decode matching latent blocks and average by original grid position."""
    width = model.encoded_size
    _validate_latent_frame(latent, layout.n_bins * width)
    validate_grid_metadata(latent, _metadata(model, layout), required=True)
    batches = balanced_batches(len(latent), batch_size)
    sums = np.zeros((len(layout.probe_ids), len(latent)), dtype=np.float64)
    counts = np.zeros(len(layout.probe_ids), dtype=np.int64)
    with _evaluating(model):
        for index, start in enumerate(layout.starts):
            block = latent.iloc[:, index * width:(index + 1) * width].to_numpy()
            parts = [model.decode(torch.tensor(block[batch], dtype=torch.float32,
                                 device=_device(model))).squeeze(1).cpu().numpy()
                     for batch in batches]
            values = np.concatenate(parts, axis=0)
            ids = layout.probe_ids[start:start + layout.bin_size]
            # Preserve the source failure when decoded length differs from the bin.
            labeled = pd.DataFrame(values, index=latent.index, columns=ids)
            sums[start:start + layout.bin_size] += labeled.to_numpy().T
            counts[start:start + layout.bin_size] += 1
    if not counts.all():
        raise ValueError("The bin layout leaves probe grid positions uncovered")
    return pd.DataFrame(sums / counts[:, None], index=layout.probe_ids, columns=latent.index)


def train_ae(beta, *, bin_size, step_size, val_samples=None, val_frac=.1, seed=0,
             epochs=300, lr=1e-3, batch_size=128, encodings_size=128,
             latent_norm="batch", latent_act="sigmoid", early_stopping="best_val",
             patience=None, device="auto"):
    """Train with L1 loss and select copied best or original last weights."""
    if early_stopping not in ("best_val", "last"):
        raise ValueError("early_stopping must be best_val or last")
    epochs = _positive_integer(epochs, "epochs")
    batch_size = _positive_integer(batch_size, "batch_size")
    if patience is not None:
        patience = _positive_integer(patience, "patience")
    beta = fill_missing(prepare_input(beta))
    if beta.isna().any().any():
        raise ValueError("Training contains entirely missing probes; supply observed beta values")
    train, val = split_samples(beta.columns, val_samples, val_frac, seed)
    layout = make_bins(beta.index, bin_size, step_size)
    device = resolve_device(device)

    def tensor(samples):
        values = beta.loc[:, list(samples)].to_numpy().T
        blocks = [values[:, start:start + layout.bin_size]
                  for start in layout.starts]
        return torch.tensor(np.concatenate(blocks), dtype=torch.float32,
                            device=device).unsqueeze(1)

    train_data, val_data = tensor(train), tensor(val)
    history = []
    with seeded_rng(seed, device):
        model = ConvAutoencoder1D(layout.bin_size, encodings_size,
                    latent_act=latent_act, latent_norm=latent_norm).to(device)
        train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True)
        val_loader = torch.utils.data.DataLoader(val_data, batch_size=batch_size, shuffle=False)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=.1, patience=20)
        criterion = nn.L1Loss()
        best_loss, best_epoch, best_state, stale = math.inf, 0, None, 0
        for epoch in range(1, epochs + 1):
            model.train()
            train_losses = []
            for values in train_loader:
                prediction = model(values)
                loss = criterion(prediction, values)
                train_losses.append(loss.item())
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                val_loss = float(np.mean([criterion(model(values), values).item()
                                          for values in val_loader]))
            scheduler.step(val_loss)
            history.append({"epoch": epoch, "train_loss": float(np.mean(train_losses)),
                            "val_loss": val_loss})
            if val_loss < best_loss:
                best_loss, best_epoch, stale = val_loss, epoch, 0
                if early_stopping == "best_val":
                    best_state = deepcopy(model.state_dict())
            else:
                stale += 1
            if early_stopping == "best_val" and patience is not None and stale >= patience:
                break
        if early_stopping == "best_val":
            if best_state is None:
                raise ValueError("Training produced no finite validation loss; check missing probes")
            model.load_state_dict(best_state)
        model.eval()
    selected = best_epoch if early_stopping == "best_val" else len(history)
    return AEFit(model, layout, pd.DataFrame(history), train, val, best_epoch, selected)
