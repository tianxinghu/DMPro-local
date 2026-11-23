# Pretrained models

DMPro provides three pretrained models. Each imputes probes of one Illumina
methylation array (target) from data measured on another (source), for
chromosomes 1–22.

| Model | Conversion | Training cohort | Tissue | Paired samples |
| --- | --- | --- | --- | ---: |
| [evo-hm450-epic](evo-hm450-epic.md) | HM450 → EPIC | EVO | Purified primary monocytes | 171 |
| [gtp-hm450-epic](gtp-hm450-epic.md) | HM450 → EPIC | Grady Trauma Project (GTP) | Whole blood | 123 |
| [vhas-epicv1-epicv2](vhas-epicv1-epicv2.md) | EPIC v1 → EPIC v2 | Vietnam Health and Aging Study (VHAS) | Venous and capillary blood | 44 |

## Choosing a model

Pick the model whose source and target arrays match your data. For HM450 → EPIC,
choose the cohort whose tissue and preprocessing are closest to yours. 

## Download and load

Models are hosted on [Hugging Face](https://huggingface.co/tianxinghu/DMPro-models). Load one by name; DMPro downloads only
the files for the chromosomes you request and caches them:

```python
model = Imputer.from_pretrained("gtp-hm450-epic", device="cpu")
```

Each model folder contains `manifest.json`, which lists a SHA-256 hash for every
file; files are checked as they load. To work offline, download the folders and
pass a folder path instead, for example `Imputer.load("models/gtp-hm450-epic")`.

## Output probes

By default DMPro returns target-specific probes: target-array probes that the
source array does not measure. `output="all_target"` returns every target probe
the model covers, and `output="merged"` keeps measured values and fills only
missing ones.

| Model | Source probes | Target probes | Target-specific probes |
| --- | ---: | ---: | ---: |
| evo-hm450-epic | 444,463 | 738,736 | 373,090 |
| gtp-hm450-epic | 472,388 | 844,319 | 404,591 |
| vhas-epicv1-epicv2 | 846,232 | 899,272 | 194,149 |

Counts cover chromosomes 1–22; [coverage.csv](coverage.csv) lists them per
chromosome.

## How performance is measured

Each model card reports results on held-out test samples that were not used in
training, for target-specific probes only.

- **RMSE:** root-mean-square error between imputed and measured beta values,
  computed per test sample and chromosome, then averaged. Lower is better.
- **Mean Pearson:** correlation between imputed and measured values across test
  samples, computed per probe, then averaged over probes. Higher is better.
- **Shared:** not an imputation method. For probes on both arrays, it compares
  the source-array measurement with the target-array measurement of the same
  samples, showing how closely the two arrays agree.

Results come from the research pipeline these models were converted from. On
chromosomes 21 and 22, the package reproduces its cross-cohort predictions to
within 0.0005 on the beta-value scale.
