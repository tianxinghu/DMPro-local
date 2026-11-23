# vhas-epicv1-epicv2

Imputes EPIC v2 probes from EPIC v1 data, chromosomes 1–22. Trained on paired
EPIC v1 and EPIC v2 venous and capillary blood samples from the Vietnam Health
and Aging Study (VHAS).

## Intended use

EPIC v1 blood data. Accuracy is lower for other cohorts or tissues.

## Training data

- **Cohort:** VHAS, 44 samples measured on both arrays after excluding four
  technical replicates (Korinek et al. 2019; Zhuang et al. 2025).
- **Data:** beta values. EPIC v2 probe IDs drop the suffix after the first
  underscore to match EPIC v1.
- **Split:** 35 training, 4 validation and 5 test samples.

## Performance

5 held-out VHAS test samples. See
[how performance is measured](README.md#how-performance-is-measured).

| Method | RMSE | Mean Pearson |
| --- | ---: | ---: |
| **DMPro** | **0.0378** | **0.208** |
| XGBoost | 0.0398 | 0.187 |
| RF | 0.0423 | 0.101 |
| CUE | 0.0429 | 0.117 |
| KNN | 0.0525 | -0.002 |
| Shared (reference) | 0.0348 | 0.359 |


## Coverage

Source 846,232 probes, target 899,272, target-specific 194,149. Per-chromosome
counts are in [coverage.csv](coverage.csv).

## References

- Korinek K, et al. Design and measurement in a study of war exposure, health, and aging: protocol for the Vietnam Health and Aging Study. BMC Public Health. 2019;19:1351.
- Zhuang BC, et al. Accounting for differences between Infinium MethylationEPIC v2 and v1 in DNA methylation-based tools. Life Science Alliance. 2025;8:e202403155.
