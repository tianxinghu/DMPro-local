"""One chromosome's trained models, layouts, and mappings."""

from dataclasses import dataclass

from .binning import BinLayout
from .mapping import NMFBasis
from .model import ConvAutoencoder1D


@dataclass
class ChromosomeModel:
    chromosome: int
    source_model: ConvAutoencoder1D
    target_model: ConvAutoencoder1D
    source_layout: BinLayout
    target_layout: BinLayout
    bases: dict[int, NMFBasis]
    n_samples: int
