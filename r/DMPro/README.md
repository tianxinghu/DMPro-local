# DMPro for R

DMPro for R imputes DNA methylation across array platforms. It is built on the
DMPro Python package, which does all computation.

## Install

Requires R 4.3 or later.

```r
install.packages(c("BiocManager", "reticulate", "ggplot2", "knitr", "rmarkdown"))
BiocManager::install(c("basilisk", "SummarizedExperiment", "S4Vectors"))
```

shiny and minfi are optional. Then install the R package file `DMPro_0.1.0.tar.gz`
from the repository's GitHub Releases page:

```r
install.packages("DMPro_0.1.0.tar.gz", repos = NULL, type = "source")
```

To build that file from source, run `python tools/build_r_package.py --output dist`
from the repository root (add `--no-vignettes` without Pandoc).

On first use, DMPro sets up its own Python environment, which needs network access.

## Quick start

Load a pretrained model by name; DMPro downloads it on first use.

```r
library(DMPro)
beta <- as.matrix(read.csv("source.csv", row.names = 1, check.names = FALSE))
model <- load_imputer("evo-hm450-epic", device = "cpu")
result <- impute_methylation(beta, model, chromosomes = c(21, 22))
close_imputer(model)
```

Input can be a matrix, data.frame, SummarizedExperiment or minfi object with unique
probe and sample names. The result is a SummarizedExperiment with probe coordinates
in `rowData` and a run report in `metadata`.

- Supply the whole cohort in its original order; use `samples =` to choose outputs.
- Save models with `save_imputer()`, not `saveRDS()`.

`vignette("DMPro")` walks through training, saving, loading and evaluation on a
small example. `run_app()` opens a point-and-click interface. Model details are in
the [model cards](../../docs/models/README.md).


