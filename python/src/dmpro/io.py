"""Checked, portable model directories with lazy chromosome payloads."""

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import warnings

import numpy as np
import pandas as pd
import torch

from ._state import ChromosomeModel
from ._torch import resolve_device
from .binning import make_bins
from .mapping import NMFBasis, _projection_generator
from .model import ConvAutoencoder1D
from .prepare import prepare_annotation
from .result import _json_default


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _identity(layout, width):
    return {'probe_ids': layout.probe_ids, 'bin_starts': layout.starts,
            'latent_width': width}


def _fingerprint(layout, width):
    value = dict(_identity(layout, width), bin_size=layout.bin_size, step_size=layout.step_size)
    return hashlib.sha256(json.dumps(value, sort_keys=True,
        separators=(',', ':')).encode()).hexdigest()


def save_model(imputer, path, dtype='float16', overwrite=False):
    """Write detached AE copies; preserve float32 NMF factors."""
    if dtype not in ('float16', 'float32'):
        raise ValueError('dtype must be float16 or float32')
    path = Path(path)
    if path.exists() and not path.is_dir():
        raise FileExistsError(f'Model destination must be a directory: {path}')
    if path.exists() and any(path.iterdir()) and not overwrite:
        raise FileExistsError(f'Model destination exists: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f'.{path.name}-', dir=path.parent))
    manifest = {'format_version': 2, 'package_version': '0.1.0',
        'name': imputer.model_name, 'model_version': imputer.model_version,
        'src_platform': imputer.src_platform, 'tgt_platform': imputer.tgt_platform,
        'annotation_scope': imputer.annotation_scope, 'n_samples': imputer.n_samples,
        'fit_parameters': imputer.fit_parameters, 'default_beta': getattr(imputer, 'default_beta', 2),
        'storage_dtype': dtype,
        'basis_dtype': 'float32', 'annotations': {}, 'chromosomes': {}, 'files': {}}

    def record(relative):
        manifest['files'][relative] = _sha256(temporary / relative)

    try:
        for directory in ('annotation', 'grid', 'ae', 'basis'):
            (temporary / directory).mkdir()
        for side, annotation in (('source', imputer.source_annotation),
                                  ('target', imputer.target_annotation)):
            relative = f'annotation/{side}.csv.gz'
            annotation.to_csv(temporary / relative, index=False,
                compression={'method': 'gzip', 'mtime': 0})
            manifest['annotations'][side] = relative
            record(relative)
        for chromosome in imputer.chromosomes:
            state = imputer._get_chromosome(chromosome)
            entry = {'n_samples': state.n_samples, 'bases': {}}
            for side, short in (('source', 'src'), ('target', 'tgt')):
                model = getattr(state, side + '_model')
                layout = getattr(state, side + '_layout')
                grid_path = f'grid/chr{chromosome}_{short}.txt'
                ae_path = f'ae/{short}_chr{chromosome}.pt'
                (temporary / grid_path).write_text('\n'.join(layout.probe_ids) + '\n')
                weights = {name: tensor.detach().to(device='cpu', dtype=getattr(torch, dtype))
                           for name, tensor in model.state_dict().items()}
                torch.save(weights, temporary / ae_path)
                entry[side] = {'grid': grid_path, 'ae': ae_path,
                    'bin_size': layout.bin_size, 'step_size': layout.step_size,
                    'bin_starts': list(layout.starts), 'encodings_size': model.encoded_size,
                    'latent_norm': model.latent_norm, 'latent_act': model.latent_act,
                    'grid_fingerprint': _fingerprint(layout, model.encoded_size)}
                record(grid_path)
                record(ae_path)
            for beta, basis in state.bases.items():
                for side, layout, width in (
                    ('source', state.source_layout, state.source_model.encoded_size),
                    ('target', state.target_layout, state.target_model.encoded_size)):
                    for key, wanted in _identity(layout, width).items():
                        actual = getattr(basis, side + '_attrs').get(key)
                        if isinstance(wanted, tuple):
                            actual = tuple(actual) if actual is not None else None
                        if actual != wanted:
                            raise ValueError('Basis grid identity does not match its model')
                relative = f'basis/chr{chromosome}_beta{beta}.npz'
                np.savez_compressed(temporary / relative,
                    W1=basis.W1.detach().cpu().float().numpy(),
                    W2=basis.W2.detach().cpu().float().numpy(),
                    rng_state=_projection_generator(basis).get_state().numpy())
                entry['bases'][str(beta)] = {'file': relative, 'rank': basis.W1.shape[1],
                    'source_grid': entry['source']['grid_fingerprint'],
                    'target_grid': entry['target']['grid_fingerprint'],
                    'n_samples': basis.n_samples, 'n_iter': basis.n_iter,
                    'seed': basis.seed, 'fit_samples': list(basis.fit_samples),
                    'loss': basis.loss if math.isfinite(basis.loss) else None}
                record(relative)
            manifest['chromosomes'][str(chromosome)] = entry
        if not imputer.train_log.empty:
            imputer.train_log.to_csv(temporary / 'train_log.csv', index=False)
            record('train_log.csv')
        (temporary / 'manifest.json').write_text(json.dumps(manifest, indent=2,
            default=_json_default, allow_nan=False) + '\n')
        ModelStore(temporary)
        backup = None
        if path.exists():
            backup = Path(tempfile.mkdtemp(prefix=f'.{path.name}-backup-', dir=path.parent))
            backup.rmdir()
            os.replace(path, backup)
        try:
            os.replace(temporary, path)
        except BaseException:
            if backup is not None:
                os.replace(backup, path)
            raise
        if backup is not None:
            shutil.rmtree(backup)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


class ModelStore:
    """Load checked grids immediately and weights only on chromosome access."""

    def __init__(self, path, fetch=None):
        self.path = Path(path).resolve()
        self._fetch = fetch
        self.manifest = json.loads((self.path / 'manifest.json').read_text())
        if self.manifest.get('format_version') not in (1, 2):
            raise ValueError('Unsupported model format version')
        if self.manifest['format_version'] == 1:
            warnings.warn('Legacy model: reconstructing NMF RNG from seed and dimensions; '
                          'original fitting sample order is unverified. Reconvert for verified order.',
                          stacklevel=2)
        self.source_annotation = self._annotation('source')
        self.target_annotation = self._annotation('target')
        self.layouts = {}
        for chromosome, entry in self.manifest['chromosomes'].items():
            chromosome = int(chromosome)
            if not 1 <= chromosome <= 22:
                raise ValueError('Model chromosomes must be autosomes 1-22')
            self.layouts[chromosome] = {}
            for side in ('source', 'target'):
                info = entry[side]
                ids = self._checked(info['grid']).read_text().splitlines()
                layout = make_bins(ids, info['bin_size'], info['step_size'])
                if (layout.bin_size != info['bin_size'] or list(layout.starts) != info['bin_starts']
                        or _fingerprint(layout, info['encodings_size']) != info['grid_fingerprint']):
                    raise ValueError('Stored bin/grid configuration is inconsistent')
                annotation = getattr(self, side + '_annotation').set_index('ID').reindex(ids)
                if (annotation['chr'].isna().any() or not annotation['chr'].eq(chromosome).all()
                        or annotation['pos'].isna().any() or not annotation['pos'].is_monotonic_increasing):
                    raise ValueError('Stored grid does not match its native annotation positions')
                self.layouts[chromosome][side] = layout
            if not entry['bases']:
                raise ValueError('Chromosome has no NMF basis')

    def _checked(self, relative):
        reference = Path(relative)
        if reference.is_absolute() or '..' in reference.parts:
            raise ValueError('Model payload paths must stay inside the model directory')
        path = (self.path / reference).resolve()
        if not path.is_relative_to(self.path):
            raise ValueError('Model payload path escapes the model directory')
        digest = self.manifest['files'].get(relative)
        if digest is None:
            raise ValueError(f'Model payload has no checksum: {relative}')
        if self._fetch is not None:
            self._fetch(relative, digest)
        if not path.is_file():
            raise FileNotFoundError(path)
        if _sha256(path) != digest:
            raise ValueError(f'Model payload checksum mismatch: {relative}')
        return path

    def _annotation(self, side):
        path = self._checked(self.manifest['annotations'][side])
        return prepare_annotation(pd.read_csv(path, dtype={'ID': str}))

    def load_chromosome(self, chromosome, device='cpu'):
        chromosome = int(chromosome)
        entry = self.manifest['chromosomes'].get(str(chromosome))
        if entry is None:
            raise ValueError('Chromosome is not available in this model')
        device = resolve_device(device)
        models = {}
        for side in ('source', 'target'):
            info = entry[side]
            with torch.random.fork_rng(devices=[]):
                model = ConvAutoencoder1D(info['bin_size'], info['encodings_size'],
                    latent_norm=info['latent_norm'], latent_act=info['latent_act'])
            weights = torch.load(self._checked(info['ae']), map_location='cpu', weights_only=True)
            if not all(torch.isfinite(value).all() for value in weights.values()):
                raise ValueError('Stored AE weights contain nonfinite values')
            model.load_state_dict(weights)
            models[side] = model.float().to(device).eval()
        bases = {}
        for beta, info in entry['bases'].items():
            beta = int(beta)
            if beta not in (1, 2):
                raise ValueError('Stored beta must be 1 or 2')
            if (info['source_grid'] != entry['source']['grid_fingerprint']
                    or info['target_grid'] != entry['target']['grid_fingerprint']):
                raise ValueError('Basis grid fingerprints do not match')
            with np.load(self._checked(info['file']), allow_pickle=False) as arrays:
                W1, W2 = arrays['W1'].copy(), arrays['W2'].copy()
                rng_state = None
                if self.manifest['format_version'] == 2:
                    if 'rng_state' not in arrays or arrays['rng_state'].dtype != np.uint8:
                        raise ValueError('Stored NMF RNG state is missing or invalid')
                    rng_state = torch.from_numpy(arrays['rng_state'].copy())
                    try:
                        torch.Generator().set_state(rng_state)
                    except (RuntimeError, TypeError) as error:
                        raise ValueError('Stored NMF RNG state is invalid') from error
            fit_samples = tuple(info.get('fit_samples', ()))
            if fit_samples and (len(fit_samples) != info['n_samples']
                                or len(set(fit_samples)) != len(fit_samples)):
                raise ValueError('Stored fitting sample order is invalid')
            source_layout, target_layout = self.layouts[chromosome]['source'], self.layouts[chromosome]['target']
            expected_source = (source_layout.n_bins * models['source'].encoded_size, info['rank'])
            expected_target = (target_layout.n_bins * models['target'].encoded_size, info['rank'])
            if (W1.shape != expected_source or W2.shape != expected_target
                    or not np.isfinite(W1).all() or not np.isfinite(W2).all()
                    or (W1 < 0).any() or (W2 < 0).any()):
                raise ValueError('Stored NMF factor dimensions or values are invalid')
            bases[beta] = NMFBasis(torch.tensor(W1, dtype=torch.float32, device=device),
                torch.tensor(W2, dtype=torch.float32, device=device), beta,
                tuple(range(expected_source[0])), tuple(range(expected_target[0])),
                _identity(source_layout, models['source'].encoded_size),
                _identity(target_layout, models['target'].encoded_size), info['n_samples'],
                info['n_iter'], info['loss'] if info['loss'] is not None else float('nan'),
                info.get('seed', self.manifest['fit_parameters'].get('seed', 0)),
                rng_state, fit_samples)
        return ChromosomeModel(chromosome, models['source'], models['target'],
            self.layouts[chromosome]['source'], self.layouts[chromosome]['target'],
            bases, entry['n_samples'])
