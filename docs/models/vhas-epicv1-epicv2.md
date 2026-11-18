# vhas-epicv1-epicv2

Imputes EPIC v2 probes from EPIC v1 data, chromosomes 1–22. Trained on paired
EPIC v1 and EPIC v2 venous and capillary blood samples from the VHAS cohort.
COHORT_DESCRIPTION_TO_BE_ADDED

## Intended use

EPIC v1 blood data, ideally preprocessed like the training data below. Accuracy
is lower for other cohorts, tissues or preprocessing.

## Training data

- **Cohort:** VHAS, 44 samples measured on both arrays after excluding four
  technical replicates. CITATION_TO_BE_ADDED
- **Preprocessing:** functional normalization and ComBat batch correction, as
  indicated by the input file names; details PREPROCESSING_TO_BE_CONFIRMED.
  EPIC v2 probe IDs drop the suffix after the first underscore to match EPIC v1.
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
