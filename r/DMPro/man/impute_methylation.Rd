\name{impute_methylation}
\alias{impute_methylation}
\title{Impute methylation with a DMPro model}
\usage{
impute_methylation(x, model, output = c("specific", "all_target", "merged"),
  beta = NULL, batch_size = NULL, chromosomes = NULL,
  as = c("SummarizedExperiment", "matrix"), samples = NULL,
  seed = NULL, return_latent = FALSE, value = "beta", src_platform = NULL)
}
\arguments{
\item{x}{Numeric matrix or data.frame with probe rownames and sample colnames;
or a SummarizedExperiment (Beta assay, otherwise first assay), minfi
GenomicRatioSet or MethylSet. minfi is required only for its input classes.}
\item{model}{Handle from \code{load_imputer()} or \code{fit_imputer()}, or a model directory/name.}
\item{output}{Target-specific probes, all target probes, or merged observed and imputed values.}
\item{beta}{Advanced setting; NULL uses the model's default.}
\item{batch_size}{NULL encodes the entire cohort together. Explicit sizes select balanced batches and may change predictions.}
\item{chromosomes}{Integer autosomes to process; NULL uses all model chromosomes.}
\item{as}{Return a SummarizedExperiment or matrix.}
\item{samples}{Optional ordered sample names to predict after encoding the full supplied cohort.}
\item{seed}{NULL resumes the saved post-fit RNG state. Explicit seeds follow the Python API.}
\item{return_latent}{Include source and target latent matrices.}
\item{value}{Input scale, \code{"beta"} or \code{"M"}.}
\item{src_platform}{Optional source platform declaration, checked against the model.}
}
\description{Delegates to the Python imputer without changing its numeric operations.
Probe names, sample names and native model coordinates are preserved.}
\value{By default, a SummarizedExperiment with Beta assay, aligned chr/pos/status
rowData and selected input colData. Metadata contains report, not_predicted and
optional latent matrices. Matrix output carries the same information as attributes,
including annotation. Source latent rows cover the full cohort; target rows cover
the selected output samples.}
\details{Default execution uses a persistent basilisk worker. Set DMPRO_PYTHON to
an existing Python executable before the first Python call for development mode.
No imputation occurs on package load. Model directories are resolved by the Python
package; DMPRO_MODEL_DIR can select the verified local model root.
On Linux, development mode must initialize DMPro before importing Torch directly;
restart R if Torch is already loaded. Default basilisk workers initialize it automatically.}
\seealso{\code{load_imputer}, \code{evaluate_imputation}}
