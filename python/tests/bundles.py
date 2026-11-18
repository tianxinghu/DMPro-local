"""Synthetic saved-model bundle shared by tests."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from dmpro._state import ChromosomeModel
from dmpro.autoencoder import bind_latent
from dmpro.binning import make_bins
from dmpro.mapping import NMFBasis
from dmpro.model import ConvAutoencoder1D


def model_bundle(chromosomes=(22,)):
    states, src_ann, tgt_ann = {}, [], []
    for chromosome in chromosomes:
        prefix = chromosome * 100
        source_ids = [f'cg{i:08d}' for i in range(prefix, prefix + 8)]
        target_ids = [f'cg{i:08d}' for i in range(prefix + 4, prefix + 20)]
        source = make_bins(source_ids, 8, 8)
        target = make_bins(target_ids, 8, 8)
        src_model, tgt_model = ConvAutoencoder1D(8, 4), ConvAutoencoder1D(8, 4)
        source_attrs = bind_latent(pd.DataFrame(np.ones((10, 4))), source, 4).attrs
        target_attrs = bind_latent(pd.DataFrame(np.ones((10, 8))), target, 4).attrs
        basis = NMFBasis(torch.full((4, 2), .2), torch.full((8, 2), .3),
            source_columns=tuple(range(4)), target_columns=tuple(range(8)),
            source_attrs=source_attrs, target_attrs=target_attrs, n_samples=10)
        states[chromosome] = ChromosomeModel(chromosome, src_model, tgt_model,
                                             source, target, {2: basis}, 10)
        src_ann += [{'ID': probe, 'chr': chromosome, 'pos': pos + 100}
                    for pos, probe in enumerate(source_ids)]
        tgt_ann += [{'ID': probe, 'chr': chromosome, 'pos': pos + 200}
                    for pos, probe in enumerate(target_ids)]
    return SimpleNamespace(src_platform='HM450', tgt_platform='EPIC',
        chromosomes=tuple(chromosomes), _get_chromosome=lambda chromosome: states[chromosome],
        source_annotation=pd.DataFrame(src_ann), target_annotation=pd.DataFrame(tgt_ann),
        model_name='synthetic', model_version='1', annotation_scope='custom',
        fit_parameters={}, n_samples=10, train_log=pd.DataFrame(), states=states)
