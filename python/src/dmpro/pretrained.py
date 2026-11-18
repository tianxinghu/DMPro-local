"""Checked pretrained models from explicit local or remote sources."""

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import urlopen
import warnings

import pandas as pd

from .io import ModelStore, _sha256


_MODELS = (
    ('evo-hm450-epic', 'HM450', 'EPIC'),
    ('gtp-hm450-epic', 'HM450', 'EPIC'),
    ('vhas-epicv1-epicv2', 'EPIC_V1', 'EPIC_V2'),
)


def list_models():
    """List known model families; availability depends on the configured source."""
    return pd.DataFrame(_MODELS, columns=['name', 'src_platform', 'tgt_platform'])


def _relative(value):
    if not isinstance(value, str) or not value or any(c in value for c in '\\%?#:\x00'):
        raise ValueError('Unsafe model payload path')
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in ('', '.', '..') for part in value.split('/')):
        raise ValueError('Unsafe model payload path')
    return value


def _manifest(data, name):
    manifest = json.loads(data)
    try:
        return _validate_manifest(manifest, name)
    except (KeyError, TypeError) as error:
        raise ValueError('Invalid pretrained model manifest') from error


def _validate_manifest(manifest, name):
    if manifest.get('name') != name:
        raise ValueError('Model name does not match the selected model')
    expected = next(row[1:] for row in _MODELS if row[0] == name)
    if (manifest['src_platform'], manifest['tgt_platform']) != expected:
        raise ValueError('Model platforms do not match the selected model family')
    if not manifest['chromosomes']:
        raise ValueError('Model manifest has no chromosomes')
    if manifest.get('format_version') != 2:
        raise ValueError('Pretrained models require format 2 with verified sample order; reconvert this model')
    for relative, digest in manifest['files'].items():
        _relative(relative)
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Invalid model payload checksum')
    references = list(manifest['annotations'].values())
    for entry in manifest['chromosomes'].values():
        for side in ('source', 'target'):
            references.extend((entry[side]['grid'], entry[side]['ae']))
        for basis in entry['bases'].values():
            order = basis.get('fit_samples', [])
            if not order or len(order) != basis['n_samples'] or len(set(order)) != len(order):
                raise ValueError('Pretrained fitting sample order is unverified; reconvert this model')
            references.append(basis['file'])
    for relative in references:
        _relative(relative)
        if relative not in manifest['files']:
            raise ValueError('Model payload path has no checksum')
    return manifest


def _atomic_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _remote_store(name, base_url, cache_dir):
    if urlsplit(base_url).scheme not in ('https', 'http', 'file'):
        raise ValueError('Model URL scheme must be https, http, or file')
    base_url = base_url.rstrip('/') + '/' + name + '/'
    if cache_dir is None:
        cache_dir = Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache')) / 'dmpro'
    source_id = hashlib.sha256(base_url.encode()).hexdigest()
    source = Path(cache_dir).expanduser().resolve() / name / source_id
    cached_manifest = source / 'manifest.json'
    try:
        with urlopen(base_url + 'manifest.json', timeout=30) as response:
            data = response.read()
    except (OSError, URLError):
        if not cached_manifest.is_file():
            raise
        warnings.warn('Using cached manifest because the model source is unavailable', stacklevel=3)
        data = cached_manifest.read_bytes()
    _manifest(data, name)
    digest = hashlib.sha256(data).hexdigest()
    destination = source / digest
    _atomic_bytes(destination / 'manifest.json', data)
    _atomic_bytes(cached_manifest, data)

    def fetch(relative, expected):
        relative = _relative(relative)
        path = destination / relative
        if not path.resolve().is_relative_to(destination.resolve()):
            raise ValueError('Model payload path escapes the cache directory')
        if path.is_file() and _sha256(path) == expected:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                with urlopen(base_url + relative, timeout=30) as response:
                    shutil.copyfileobj(response, stream)
            if _sha256(temporary) != expected:
                raise ValueError(f'Downloaded model payload checksum mismatch: {relative}')
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    return ModelStore(destination, fetch=fetch)


def _model_store(name, cache_dir=None):
    if name not in {row[0] for row in _MODELS}:
        raise ValueError(f'Unknown model: {name}')
    local = os.environ.get('DMPRO_MODEL_DIR')
    if local:
        root = Path(local).expanduser().resolve()
        path = root if (root / 'manifest.json').is_file() else root / name
        if not (path / 'manifest.json').is_file():
            raise FileNotFoundError(f'DMPRO_MODEL_DIR has no model {name}: {root}')
        _manifest((path / 'manifest.json').read_bytes(), name)
        return ModelStore(path)
    remote = os.environ.get('DMPRO_MODEL_URL')
    if not remote:
        raise ValueError('Set DMPRO_MODEL_DIR to a verified local model root or '
                         'DMPRO_MODEL_URL to a published model base URL')
    return _remote_store(name, remote, cache_dir)


def download(name, chromosomes=None, cache_dir=None):
    """Ensure selected chromosome payloads are present and checked; return their root."""
    from .imputer import _chromosomes
    store = _model_store(name, cache_dir)
    for chromosome in _chromosomes(chromosomes, store.layouts):
        entry = store.manifest['chromosomes'][str(chromosome)]
        for side in ('source', 'target'):
            store._checked(entry[side]['ae'])
        for basis in entry['bases'].values():
            store._checked(basis['file'])
    return store.path
