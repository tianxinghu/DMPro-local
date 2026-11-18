"""Local model fitting and label-preserving methylation imputation."""

import warnings

import numpy as np
import pandas as pd

from ._state import ChromosomeModel
from ._torch import resolve_device
from .annotation import load_annotation, normalize_platform
from .autoencoder import balanced_batches, decode, encode, train_ae
from .binning import bin_parameters
from .io import ModelStore, save_model
from .mapping import fit_basis, project
from .prepare import align_to_grid, fill_missing, prepare_annotation, prepare_input, split_samples
from .result import ImputationResult


def _chromosomes(requested, available):
    if requested is None:
        return tuple(sorted(available))
    if isinstance(requested, (str, int)):
        requested = str(requested).split(',')
    chosen = tuple(sorted({int(value) for value in requested}))
    if not chosen or any(value not in available for value in chosen):
        raise ValueError('Requested chromosome is unavailable')
    return chosen


def _platform_value(value, platform, default):
    if value is None:
        return default
    if isinstance(value, dict):
        return value[platform]
    return value


class Imputer:
    """Fit paired platform models or load a checked local model directory."""

    def __init__(self, src_platform, tgt_platform, device='auto'):
        self.src_platform = normalize_platform(src_platform)
        self.tgt_platform = normalize_platform(tgt_platform)
        self.device = resolve_device(device)
        self._models = {}
        self._store = None
        self._chromosomes = ()
        self.model_name = f'{self.src_platform.lower()}-{self.tgt_platform.lower()}-custom'
        self.model_version = '1'
        self.n_samples = 0
        self.fit_parameters = {}
        self.train_log = pd.DataFrame()
        # Pretrained models serve new cohorts (beta=2); fit() switches to within-cohort beta=1.
        self.default_beta = 2

    @property
    def chromosomes(self):
        return self._chromosomes

    def _require_model(self):
        if not self.chromosomes:
            raise RuntimeError('Call fit or load a model before imputation or saving')

    def _get_chromosome(self, chromosome):
        self._require_model()
        if chromosome in self._models:
            return self._models[chromosome]
        return self._store.load_chromosome(chromosome, device='cpu')

    def _layouts(self, side):
        if self._store is not None:
            return {chromosome: self._store.layouts[chromosome][side] for chromosome in self.chromosomes}
        return {chromosome: getattr(state, side + '_layout') for chromosome, state in self._models.items()}

    def fit(self, source, target, annotation=None, val_samples=None, val_frac=.1,
            seed=0, bin_table=None, bin_size=None, step_size=None, epochs=300,
            lr=1e-3, batch_size=128, encodings_size=128, latent_norm='batch',
            latent_act='sigmoid', early_stopping='best_val', patience=None,
            rank=400, betas=(2, 1), device='auto', chromosomes=None,
            source_probe_ids=None, target_probe_ids=None, value='beta'):
        source = prepare_input(source, source_probe_ids, value)
        target = prepare_input(target, target_probe_ids, value)
        if set(source.columns) != set(target.columns):
            raise ValueError('Paired source and target sample names must match')
        target = target.loc[:, source.columns]
        if annotation is None:
            src_ann, tgt_ann = load_annotation(self.src_platform), load_annotation(self.tgt_platform)
            scope = 'platform_catalogues'
        elif isinstance(annotation, dict):
            src_ann = prepare_annotation(annotation['source'])
            tgt_ann = prepare_annotation(annotation['target'])
            scope = 'custom_platform_catalogues'
        else:
            common = prepare_annotation(annotation)
            src_ann = common.loc[common['ID'].isin(source.index)].copy()
            tgt_ann = common.loc[common['ID'].isin(target.index)].copy()
            scope = 'training_input_probes'

        def arrange(beta, catalogue):
            rows = catalogue.loc[catalogue['ID'].isin(beta.index)]
            if len(rows) < len(beta):
                warnings.warn('Ignoring input probes without autosomal annotation', stacklevel=3)
            if rows.empty:
                raise ValueError('No training probes match autosomal annotation')
            return fill_missing(beta.loc[rows['ID']])

        source, target = arrange(source, src_ann), arrange(target, tgt_ann)
        train, validation = split_samples(source.columns, val_samples, val_frac, seed)
        src_chromosomes = set(src_ann.loc[src_ann['ID'].isin(source.index), 'chr'])
        tgt_chromosomes = set(tgt_ann.loc[tgt_ann['ID'].isin(target.index), 'chr'])
        selected = _chromosomes(chromosomes, src_chromosomes & tgt_chromosomes)
        if not selected:
            raise ValueError('No chromosome has paired platform probes')
        betas = tuple(dict.fromkeys(betas))
        if not betas or any(beta not in (1, 2) for beta in betas):
            raise ValueError('betas must contain 1 or 2')
        device = resolve_device(device)
        models, logs = {}, []
        for chromosome in selected:
            fitted, latent = {}, {}
            for side, platform, matrix, catalogue in (
                ('source', self.src_platform, source, src_ann),
                ('target', self.tgt_platform, target, tgt_ann)):
                ids = catalogue.loc[catalogue['chr'].eq(chromosome)
                                    & catalogue['ID'].isin(matrix.index), 'ID']
                beta_frame = matrix.loc[ids]
                if bin_table is not None:
                    size, step = bin_parameters(bin_table, platform, chromosome)
                else:
                    size = _platform_value(bin_size, platform, 4000)
                    step = _platform_value(step_size, platform, max(1, size // 2))
                fit = train_ae(beta_frame, bin_size=size, step_size=step,
                    val_samples=validation, seed=seed, epochs=epochs, lr=lr,
                    batch_size=batch_size, encodings_size=encodings_size,
                    latent_norm=latent_norm, latent_act=latent_act,
                    early_stopping=early_stopping, patience=patience, device=device)
                latent[side] = encode(fit.model, beta_frame, fit.layout)
                fit.model.cpu()
                fitted[side] = fit
                logs.append(fit.history.assign(platform=platform, chr=int(chromosome)))
            bases = {int(beta): fit_basis(latent['source'], latent['target'], rank=rank,
                         beta=beta, seed=seed, device=device) for beta in betas}
            for basis in bases.values():
                basis.W1, basis.W2 = basis.W1.cpu(), basis.W2.cpu()
            models[int(chromosome)] = ChromosomeModel(int(chromosome),
                fitted['source'].model, fitted['target'].model,
                fitted['source'].layout, fitted['target'].layout, bases, len(source.columns))
        self._models, self._store, self._chromosomes = models, None, selected
        self.source_annotation, self.target_annotation = src_ann, tgt_ann
        self.annotation_scope, self.n_samples, self.device = scope, len(source.columns), device
        self.train_log = pd.concat(logs, ignore_index=True)
        self.fit_parameters = {'seed': seed, 'train_samples': list(train),
            'val_samples': list(validation), 'early_stopping': early_stopping,
            'patience': patience, 'rank': rank, 'betas': list(betas)}
        self.default_beta = 1 if 1 in betas else betas[0]
        return self

    def impute(self, X, chromosomes=None, output='specific', beta=None, batch_size=None,
               seed=None, return_latent=False, probe_ids=None, value='beta', src_platform=None,
               samples=None):
        self._require_model()
        beta = self.default_beta if beta is None else beta
        if output not in ('specific', 'all_target', 'merged'):
            raise ValueError('output must be specific, all_target, or merged')
        declared = src_platform or getattr(X, 'attrs', {}).get('platform')
        if declared is not None:
            declared = normalize_platform(declared)
            family = lambda platform: 'EPIC' if platform == 'EPIC_V1' else platform
            if family(declared) != family(self.src_platform):
                raise ValueError('Declared source platform does not match the model')
        matrix = prepare_input(X, probe_ids, value)
        samples = list(matrix.columns) if samples is None else list(samples)
        if (not samples or len(set(samples)) != len(samples)
                or not set(samples).issubset(matrix.columns)):
            raise ValueError('Prediction samples must be nonempty, unique input sample names')
        selected = _chromosomes(chromosomes, self.chromosomes)
        for chromosome in selected:
            available = (self._models[chromosome].bases if chromosome in self._models
                         else self._store.manifest['chromosomes'][str(chromosome)]['bases'])
            if beta not in available and str(beta) not in available:
                raise ValueError(f'beta={beta} is unavailable for chromosome {chromosome}')
        source_grids, target_grids = self._layouts('source'), self._layouts('target')
        source_ids = {probe for layout in source_grids.values() for probe in layout.probe_ids}
        target_ids = {probe for layout in target_grids.values() for probe in layout.probe_ids}
        annotation = pd.concat([self.source_annotation, self.target_annotation],
                                ignore_index=True).drop_duplicates('ID', keep='first').set_index('ID')
        metadata, frames, latent = {}, [], {} if return_latent else None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            unknown = matrix.index.difference(annotation.index)
            if len(unknown):
                warnings.warn(f'Ignoring {len(unknown)} probes without autosomal annotation')
            for chromosome in selected:
                state = self._get_chromosome(chromosome)
                present = matrix.index.intersection(state.source_layout.probe_ids, sort=False)
                if present.empty or not matrix.loc[present].notna().any().any():
                    raise ValueError(f'No observed source grid values for chromosome {chromosome}')
                aligned = align_to_grid(matrix.loc[present], state.source_layout.probe_ids)
                try:
                    state.source_model.to(self.device)
                    state.target_model.to(self.device)
                    source = encode(state.source_model, aligned.beta, state.source_layout,
                                     batch_size=batch_size)
                    target = project(source.loc[samples], state.bases[beta], seed=seed, device=self.device)
                    prediction = decode(state.target_model, target, state.target_layout,
                                         batch_size=batch_size)
                finally:
                    state.source_model.cpu()
                    state.target_model.cpu()
                frames.append(prediction)
                metadata[str(chromosome)] = {
                    'source_grid_coverage': aligned.coverage,
                    'source_grid_probes': len(state.source_layout.probe_ids),
                    'measured_grid_probes': int(aligned.measured.sum()),
                    'filled_probes': aligned.filled_probes,
                    'seed': state.bases[beta].seed if seed is None else seed}
                if return_latent:
                    latent[chromosome] = {'source': source, 'target': target}
            prediction = pd.concat(frames)
            if output == 'specific':
                result = prediction.loc[~prediction.index.isin(source_ids)].copy()
                imputed = pd.Series(True, index=result.index)
            elif output == 'all_target':
                result = prediction
                imputed = pd.Series(True, index=result.index)
            else:
                observed = matrix.loc[:, samples].reindex(prediction.index)
                result = observed.combine_first(prediction).reindex(prediction.index)
                extra_ids = annotation.index[annotation['chr'].isin(selected)].intersection(matrix.index, sort=False)
                extra_ids = extra_ids.difference(prediction.index, sort=False)
                extra = matrix.loc[extra_ids, samples].dropna(how='all')
                result = pd.concat([result, extra]).loc[:, samples]
                imputed = pd.Series(False, index=result.index)
                imputed.loc[prediction.index] = observed.isna().any(axis=1)
                if result.isna().any().any():
                    warnings.warn('Merged source-only probes retain unpredicted missing cells')
        messages = list(dict.fromkeys(str(item.message) for item in caught))
        for message in messages:
            warnings.warn(message, stacklevel=2)
        rows = annotation.reindex(result.index).copy()
        decoded_ids = prediction.index.intersection(result.index, sort=False)
        rows.loc[decoded_ids, ['chr', 'pos']] = self.target_annotation.set_index('ID').loc[
            decoded_ids, ['chr', 'pos']]
        rows['status'] = np.where(imputed, 'imputed', 'observed')
        for chromosome in selected:
            metadata[str(chromosome)]['imputed_probes'] = int(
                (imputed & rows['chr'].eq(chromosome)).sum())
        missing = self.target_annotation.loc[self.target_annotation['chr'].isin(selected)
                    & ~self.target_annotation['ID'].isin(target_ids), 'ID'].tolist()
        report = {'model_name': self.model_name, 'model_version': self.model_version,
            'package_version': '0.1.0', 'src_platform': self.src_platform,
            'tgt_platform': self.tgt_platform, 'beta': beta, 'seed': seed,
            'n_samples': len(samples), 'n_encoding_samples': matrix.shape[1],
            'samples': samples, 'batch_size': batch_size, 'output': output,
            'actual_batch_sizes': [part.stop - part.start for part in balanced_batches(matrix.shape[1], batch_size)],
            'actual_decode_batch_sizes': [part.stop - part.start for part in balanced_batches(len(samples), batch_size)],
            'chromosomes': metadata, 'warnings': messages,
            'annotation_scope': self.annotation_scope, 'unfilled_values': int(result.isna().sum().sum())}
        return ImputationResult(result, report, missing, latent, rows)

    def save(self, path, dtype='float16', overwrite=False):
        self._require_model()
        save_model(self, path, dtype=dtype, overwrite=overwrite)

    @classmethod
    def load(cls, path, device='auto'):
        return cls._from_store(ModelStore(path), device)

    @classmethod
    def from_pretrained(cls, name, cache_dir=None, device='auto'):
        from .pretrained import _model_store
        return cls._from_store(_model_store(name, cache_dir), device)

    @classmethod
    def _from_store(cls, store, device):
        manifest = store.manifest
        model = cls(manifest['src_platform'], manifest['tgt_platform'], device=device)
        model._store = store
        model._chromosomes = tuple(sorted(store.layouts))
        model.source_annotation, model.target_annotation = store.source_annotation, store.target_annotation
        model.model_name, model.model_version = manifest['name'], manifest['model_version']
        model.annotation_scope, model.n_samples = manifest['annotation_scope'], manifest['n_samples']
        model.fit_parameters = manifest['fit_parameters']
        model.default_beta = manifest.get('default_beta', 2)
        if model.default_beta not in (1, 2):
            raise ValueError('Model manifest default_beta must be 1 or 2')
        if 'train_log.csv' in manifest['files']:
            model.train_log = pd.read_csv(store._checked('train_log.csv'))
        return model
