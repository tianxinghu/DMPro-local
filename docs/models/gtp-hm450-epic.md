# gtp-hm450-epic

Imputes EPIC probes from HM450 data, chromosomes 1–22. Trained on paired HM450
and EPIC whole-blood samples from the Grady Trauma Project (GTP).

## Intended use

HM450 whole-blood data. Accuracy is lower for other cohorts or tissues.

## Training data

- **Cohort:** Grady Trauma Project. EPIC data are in GEO
  [GSE132203](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE132203); the
  model uses 123 samples measured on both arrays (Zannas et al. 2019; Katrinli
  et al. 2021).
- **Data:** beta values of autosomal probes without missing values.
- **Split:** 98 training, 12 validation and 13 test samples.

## Performance

13 held-out GTP test samples. See
[how performance is measured](README.md#how-performance-is-measured).

| Method | RMSE | Mean Pearson |
| --- | ---: | ---: |
| **DMPro** | **0.0456** | **0.218** |
| XGBoost | 0.0489 | 0.184 |
| CUE | 0.0519 | 0.158 |
| RF | 0.0538 | 0.113 |
| KNN | 0.0659 | 0.045 |
| PFR | 0.0701 | -0.007 |
| Shared (reference) | 0.0477 | 0.310 |


## Coverage

Source 472,388 probes, target 844,319, target-specific 404,591. Per-chromosome
counts are in [coverage.csv](coverage.csv).

## References

- Zannas AS, et al. Epigenetic upregulation of FKBP5 by aging and stress contributes to NF-κB-driven inflammation and cardiovascular risk. Proceedings of the National Academy of Sciences of the United States of America. 2019;116(23):11370–11379.
- Katrinli S, et al. PTSD is associated with increased DNA methylation across regions of HLA-DPB1 and SPATC1L. Brain, Behavior, and Immunity. 2021;91:429–436.
