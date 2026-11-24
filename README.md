# DMPro

`DMPro` is a local tool for cross-platform DNA methylation imputation, available as Python `dmpro`, CLI `dmpro`, and R `DMPro`.

## Install

**Python** (3.10 or later):

```sh
python -m pip install ./python
```

This installs the `dmpro` package and command with Torch, NumPy and pandas.
Optional extras: `plot`, `parquet`, `dev`.

**R** (4.3 or later) is built on the Python package, which does all computation.
Install the R dependencies in the [R guide](r/DMPro/README.md), then install the
R package file `DMPro_0.1.0.tar.gz` from this repository's GitHub Releases page:

```r
install.packages("DMPro_0.1.0.tar.gz", repos = NULL, type = "source")
```

To build that file from source instead, run
`python tools/build_r_package.py --output dist` from the repository root.

On first use, R sets up its own Python environment, which needs network access.
To use the Python installed above instead, set `DMPRO_PYTHON` to its executable
before loading DMPro.

## Choose a model

| Model | Direction | Paired samples |
| --- | --- | ---: |
| [evo-hm450-epic](docs/models/evo-hm450-epic.md) | HM450 → EPIC | 171 |
| [gtp-hm450-epic](docs/models/gtp-hm450-epic.md) | HM450 → EPIC | 123 |
| [vhas-epicv1-epicv2](docs/models/vhas-epicv1-epicv2.md) | EPIC v1 → EPIC v2 | 44 |

All cover chromosomes 1–22. Model cards describe training data, accuracy and probe
coverage.

Pretrained models are hosted on [Hugging Face](https://huggingface.co/tianxinghu/DMPro-models). Load a model by name, as
in the examples below, and DMPro downloads and caches the files it needs.

## Impute

`source.csv` contains beta values in [0, 1], with probe IDs in the first column
only and sample names in the header; NA is allowed. Keep labels unique. Supply the
whole cohort in its original column order. `test_samples.txt` lists desired
outputs in order; omit `samples` / `--samples` to predict every input sample.

**Python**

```python
from pathlib import Path
import pandas as pd
from dmpro import Imputer

beta = pd.read_csv("source.csv", index_col=0)
samples = Path("test_samples.txt").read_text().splitlines()
model = Imputer.from_pretrained("evo-hm450-epic", device="cpu")
result = model.impute(beta, chromosomes=[21, 22], samples=samples)
result.to_csv("prediction.csv")
```

**CLI**

```sh
dmpro impute --model evo-hm450-epic --input source.csv --out prediction.csv \
  --chromosomes 21,22 --samples test_samples.txt --device cpu
```

**R**

```r
library(DMPro)
beta <- as.matrix(read.csv("source.csv", row.names = 1, check.names = FALSE))
samples <- readLines("test_samples.txt")
model <- load_imputer("evo-hm450-epic", device = "cpu")
result <- impute_methylation(beta, model, chromosomes = c(21, 22), samples = samples)
close_imputer(model)
```
