"""Labeled imputation values, provenance, and exports."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (np.ndarray, pd.Index)):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value).__name__} to JSON")


@dataclass
class ImputationResult:
    beta: pd.DataFrame
    report: dict
    not_predicted: list
    latent: dict | None = None
    annotation: pd.DataFrame | None = None

    def __post_init__(self):
        if not self.beta.index.is_unique or not self.beta.columns.is_unique:
            raise ValueError("Result probe and sample labels must be unique")
        values = self.beta.to_numpy(dtype=float)
        if np.isinf(values).any() or ((values < 0) | (values > 1)).any():
            raise ValueError("Result beta values must be in the range [0, 1]")
        if self.annotation is not None:
            self.annotation = self.annotation.reindex(self.beta.index)

    def to_json(self, path):
        report = dict(self.report, not_predicted=list(self.not_predicted))
        Path(path).write_text(json.dumps(report, indent=2, default=_json_default,
                                       allow_nan=False) + "\n")

    def to_csv(self, path):
        self.beta.to_csv(path)
        self.to_json(str(path) + ".report.json")

    def to_parquet(self, path):
        try:
            self.beta.to_parquet(path)
        except ImportError as error:
            raise ImportError("Parquet export requires DMPro[parquet]") from error
        self.to_json(str(path) + ".report.json")
