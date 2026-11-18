"""DMPro core functions for cross-platform methylation imputation."""

from .model import ConvAutoencoder1D
from .imputer import Imputer
from .result import ImputationResult
from .evaluate import evaluate
from .pretrained import list_models, download

__version__ = "0.1.0"
__all__ = ["ConvAutoencoder1D", "Imputer", "ImputationResult", "evaluate", "list_models", "download"]
