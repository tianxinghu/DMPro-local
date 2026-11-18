import numpy as np
import pandas as pd
import pytest
import torch

from dmpro.autoencoder import decode, encode
from dmpro.binning import make_bins
from dmpro.mapping import fit_basis, project
from dmpro.model import ConvAutoencoder1D
from dmpro.prepare import prepare_training


def test_labeled_pipeline_preserves_probe_positions_and_held_out_samples():
    rng = np.random.default_rng(3)
    ids = [f'cg{i:08d}' for i in range(32)]
    samples = [f's{i}' for i in range(12)]
    source = pd.DataFrame(rng.random((16, 12)), index=ids[:16], columns=samples)
    target = pd.DataFrame(rng.random((24, 12)), index=ids[8:], columns=samples)
    annotation = pd.DataFrame({'ID': ids, 'chr': 22,
                               'pos': np.arange(32) * 10 + 100})
    prepared = prepare_training(source.iloc[::-1], target.iloc[::-1, ::-1],
                                annotation.iloc[::-1], val_samples=['s9'])
    assert prepared.source_annotation['pos'].tolist() == list(range(100, 260, 10))
    assert prepared.target_annotation['pos'].tolist() == list(range(180, 420, 10))
    src_layout = make_bins(prepared.source.index, 8, 4)
    tgt_layout = make_bins(prepared.target.index, 8, 4)
    with torch.random.fork_rng():
        torch.manual_seed(2)
        src_model, tgt_model = ConvAutoencoder1D(8, 4), ConvAutoencoder1D(8, 4)
    src = encode(src_model, prepared.source, src_layout)
    tgt = encode(tgt_model, prepared.target, tgt_layout)
    held_out = ['s10', 's11']
    basis = fit_basis(src, tgt.iloc[::-1], rank=3, test_samples=held_out, device='cpu')
    predicted = project(src.loc[held_out[::-1]], basis)
    beta = decode(tgt_model, predicted, tgt_layout)
    assert beta.index.tolist() == ids[8:]
    assert beta.columns.tolist() == held_out[::-1]
    assert beta.shape == (24, 2)
    assert np.isfinite(beta.to_numpy()).all()
    assert beta.to_numpy().min() >= 0 and beta.to_numpy().max() <= 1
    with pytest.raises(ValueError, match='grid'):
        decode(tgt_model, predicted, make_bins(ids[8:][::-1], 8, 4))
