# evo-hm450-epic

Imputes EPIC probes from HM450 data, chromosomes 1–22. Trained on paired HM450
and EPIC purified primary monocyte samples from the EVO cohort.

## Intended use

HM450 data from purified monocytes.
Accuracy is lower for other cohorts; see the GTP result under Performance.

## Training data

- **Cohort:** EVO, 171 samples measured on both arrays (McEwen et al. 2018).
- **Data:** beta values of autosomal probes without missing values.
- **Split:** 136 training, 17 validation and 18 test samples.

## Performance

See [how performance is measured](README.md#how-performance-is-measured).

**EVO test samples** (18 held out):

| Method | RMSE | Mean Pearson |
| --- | ---: | ---: |
| **DMPro** | **0.0382** | **0.087** |
| XGBoost | 0.0395 | 0.068 |
| CUE | 0.0414 | 0.057 |
| RF | 0.0439 | 0.031 |
| PFR | 0.0463 | 0.003 |
| KNN | 0.0506 | 0.020 |
| Shared (reference) | 0.0384 | 0.265 |

**GTP test samples** (13, a different cohort):

| Method | RMSE | Mean Pearson |
| --- | ---: | ---: |
| **DMPro** | **0.0912** | **0.062** |
| KNN | 0.0975 | 0.010 |
| RF | 0.0986 | 0.014 |
| CUE | 0.1059 | 0.034 |
| XGBoost | 0.1063 | 0.027 |
| PFR | 0.1324 | 0.049 |
| Shared (reference) | 0.0477 | 0.310 |


## Coverage

Source 444,463 probes, target 738,736, target-specific 373,090. Per-chromosome
counts are in [coverage.csv](coverage.csv).

## References

- McEwen LM, et al. Systematic evaluation of DNA methylation age estimation with common preprocessing methods and the Infinium MethylationEPIC BeadChip array. Clinical Epigenetics. 2018;10(1):123.
