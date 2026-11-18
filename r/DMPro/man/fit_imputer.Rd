\name{fit_imputer}
\alias{fit_imputer}
\title{Fit paired-platform methylation models}
\usage{
fit_imputer(source, target, src_platform, tgt_platform,
  annotation = NULL, val_samples = NULL, val_frac = .1, seed = 0L,
  bin_table = NULL, bin_size = NULL, step_size = NULL, epochs = 300L,
  lr = 1e-3, batch_size = 128L, encodings_size = 128L,
  latent_norm = "batch", latent_act = "sigmoid", early_stopping = "best_val",
  patience = NULL, rank = 400L, betas = c(2L, 1L), device = "auto",
  chromosomes = NULL, value = "beta")
}
\arguments{
\item{source,target}{Labeled probe-by-sample inputs accepted by \code{impute_methylation}. Sample sets must match; source order is preserved. Exclude test samples before fitting.}
\item{src_platform,tgt_platform}{Platforms: HM450, EPIC, EPIC_V1, EPIC_V2, or supported Python aliases.}
\item{annotation}{NULL uses bundled annotation. A data.frame with ID/chr/pos, or a named source/target list of such frames, supplies custom native coordinates.}
\item{val_samples}{Explicit validation sample names.}
\item{val_frac}{Validation fraction when val_samples is NULL.}
\item{seed}{Fitting seed, default 0.}
\item{bin_table}{Optional bin parameter data.frame accepted by Python.}
\item{bin_size,step_size}{Optional integer sizes, or named integer vectors by platform.}
\item{epochs}{Training epochs.}
\item{lr}{Learning rate.}
\item{batch_size}{Training batch size.}
\item{encodings_size}{Autoencoder latent size per bin.}
\item{latent_norm,latent_act}{Latent normalization and activation accepted by Python.}
\item{early_stopping}{\code{"best_val"} by default, or \code{"last"}. Training uses L1 loss.}
\item{patience}{Optional number of non-improving validation epochs.}
\item{rank}{NMF basis rank.}
\item{betas}{Advanced setting; keep the default.}
\item{device}{Python compute device, usually \code{"auto"}, \code{"cpu"}, or \code{"cuda"}.}
\item{chromosomes}{Optional integer autosomes.}
\item{value}{Input scale: beta or M.}
}
\description{Calls the existing Python fit workflow, including partial missing-value
filling before the shared validation split and source sample order preservation.}
\value{A dmpro_imputer handle. Its info entry contains platform names,
chromosomes and the training log. Call \code{close_imputer()} when finished.}
\details{The original decoder behavior is preserved: incompatible bin lengths
that are not multiples of eight can fail. R performs no padding, cropping,
probe averaging or additional preprocessing. Use \code{save_imputer()} for persistence;
handles must not be serialized with saveRDS or transferred between R processes.}
