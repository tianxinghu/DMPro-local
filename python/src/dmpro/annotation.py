"""Read existing platform annotation files in their native coordinates."""

import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from .prepare import prepare_annotation


_FILES = {"HM450": "hm450.csv.gz", "EPIC": "epic.csv.gz",
          "EPIC_V1": "epic.csv.gz", "EPIC_V2": "epic_v2.csv.gz"}
_GEO_FILES = {"HM450": "GPL13534(450K)-11288.txt", "EPIC": "GPL21145(EPIC)-48548.txt",
              "EPIC_V1": "GPL21145(EPIC)-48548.txt", "EPIC_V2": "GPL33022(EPICv2)-233683.txt"}


def normalize_platform(name):
    compact = str(name).upper().replace("_", "").replace("-", "")
    aliases = {"HM450": "HM450", "450K": "HM450", "EPIC": "EPIC",
               "EPICV1": "EPIC_V1", "EPICV2": "EPIC_V2"}
    if compact not in aliases:
        raise ValueError("Unknown platform; choose HM450, EPIC, EPIC_V1, or EPIC_V2")
    return aliases[compact]


def load_annotation(platform):
    """Read platform-native ID/chr/pos without borrowing another platform's grid."""
    platform = normalize_platform(platform)
    directory = Path(os.environ.get("DMPRO_ANNOTATION_DIR",
                     Path(__file__).parent / "resources" / "annotations"))
    candidates = [directory / (_GEO_FILES[platform] + '.gz'),
                  directory / _GEO_FILES[platform], directory / _FILES[platform]]
    for path in candidates:
        if path.is_file():
            catalogue_path = directory / 'catalogue.json'
            if catalogue_path.is_file():
                key = 'epic' if platform == 'EPIC_V1' else platform.lower()
                entry = json.loads(catalogue_path.read_text()).get(key)
                if entry is not None:
                    digest = hashlib.sha256()
                    with path.open('rb') as stream:
                        for block in iter(lambda: stream.read(1024 * 1024), b''):
                            digest.update(block)
                    if path.name != entry['file'] or digest.hexdigest() != entry['sha256']:
                        raise ValueError('Bundled annotation checksum mismatch')
            if '.txt' in path.name:
                return read_geo_annotation(path)
            return prepare_annotation(pd.read_csv(path, dtype={"ID": str}))
    raise FileNotFoundError(f"Annotation unavailable in {directory}; supply annotation explicitly")


def read_geo_annotation(path, chunksize=100_000):
    """Read required columns while retaining first native annotation records."""
    chunks = []
    reader = pd.read_csv(path, sep="\t", comment="#", usecols=["ID", "CHR", "MAPINFO"],
                         dtype=str, chunksize=chunksize)
    for chunk in reader:
        chunks.append(prepare_annotation(chunk))
    if not chunks:
        raise ValueError("Annotation contains no probe records")
    result = pd.concat(chunks, ignore_index=True).drop_duplicates("ID", keep="first")
    return result.sort_values(["chr", "pos"], kind="stable").reset_index(drop=True)
