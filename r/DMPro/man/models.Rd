\name{load_imputer}
\alias{load_imputer}
\alias{save_imputer}
\alias{close_imputer}
\alias{list_models}
\alias{download_model}
\title{Load, save and retrieve DMPro models}
\usage{
load_imputer(model, device = "auto", cache_dir = NULL)
save_imputer(model, path, dtype = c("float16", "float32"), overwrite = FALSE)
close_imputer(model)
list_models()
download_model(name, chromosomes = NULL, cache_dir = NULL)
}
\arguments{
\item{model}{For loading, a model directory or pretrained name. Otherwise an imputer handle.}
\item{device}{Python compute device.}
\item{cache_dir}{Optional Python model cache directory.}
\item{path}{Destination model directory.}
\item{dtype}{Autoencoder storage type; NMF factors remain float32.}
\item{overwrite}{Whether to replace an existing model destination.}
\item{name}{Pretrained model name returned by list_models.}
\item{chromosomes}{Optional integer chromosomes to download.}
}
\description{Uses the Python manifest and hash validation, lazy chromosome loading,
and saved probe grids and RNG states. Closing a handle releases its worker or stored
Python references and is safe to call repeatedly.}
\value{load_imputer returns a handle; save_imputer and download_model return paths;
list_models returns a data.frame; close_imputer returns invisible NULL.}
\details{Set DMPRO_MODEL_DIR to a local model root or model directory. Model downloads
require a configured DMPRO_MODEL_URL mirror; no public model service is assumed.
Original model files are never overwritten unless an explicit save destination and
overwrite=TRUE are supplied.}
