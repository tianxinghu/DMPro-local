\name{evaluate_imputation}
\alias{evaluate_imputation}
\title{Evaluate label-aligned methylation predictions}
\usage{
evaluate_imputation(pred, truth, train_mean = NULL, annotation = .annotation(pred))
}
\arguments{
\item{pred,truth}{Labeled methylation inputs accepted by impute_methylation.}
\item{train_mean}{Optional numeric probe means with unique probe names.}
\item{annotation}{Native ID/chr/pos annotation; defaults to the prediction's rowData or annotation attribute.}
}
\description{Delegates evaluation to Python. Labels are intersected and only finite
pairs are scored. Probe Pearson correlation is computed across samples; pooled
RMSE is the mean of sample RMSEs across pooled probes.}
\value{A data.frame with method, chromosome, summary/sample scope, sample, RMSE,
Pearson summaries and effective observation counts.}
