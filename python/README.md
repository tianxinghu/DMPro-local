# DMPro for Python

DMPro is a Python package for cross-platform DNA methylation imputation. It also
provides the `dmpro` command-line tool.

## Install

Requires Python 3.10 or later. From this directory:

```sh
python -m pip install .
```

This also installs Torch, NumPy and pandas. Optional extras: `plot`, `parquet`, `dev`.

## Quick start

Download the pretrained models into `models/` as described in the main README.

```python
import pandas as pd
from dmpro import Imputer

beta = pd.read_csv("source.csv", index_col=0)
model = Imputer.load("models/evo-hm450-epic", device="cpu")
result = model.impute(beta, chromosomes=[21, 22])
result.to_csv("prediction.csv")
```

`source.csv` holds beta values: one row per probe (IDs in the first column) and
one column per sample (names in the header), with no duplicates.
Pass all samples at once in a fixed order, and use `samples=` to pick which ones to return.

The same workflow runs from the command line; `dmpro --help` lists the commands
(train, impute, download, evaluate). Training, the R package and model details
are covered in the main README and `docs/models/`.
