\name{plot_rmse_by_chr}
\alias{plot_rmse_by_chr}
\alias{plot_probe_corr}
\alias{plot_pred_vs_truth}
\alias{plot_beta_density}
\title{Plot methylation diagnostics}
\usage{
plot_rmse_by_chr(metrics)
plot_probe_corr(pred, truth, annotation = .annotation(pred))
plot_pred_vs_truth(pred, truth, max_points = 100000L)
plot_beta_density(pred, truth = NULL, max_points = 100000L)
}
\arguments{
\item{metrics}{Table from evaluate_imputation.}
\item{pred,truth}{Labeled methylation inputs. Density truth is optional.}
\item{annotation}{Native annotation with chr and probe rownames or ID.}
\item{max_points}{Maximum displayed values/pairs, selected deterministically; Inf uses all.}
}
\description{Returns ggplot diagnostics with label alignment. Missing pairs are
excluded; constant probes have undefined Pearson correlation. The RMSE plot uses
per-sample chromosome metrics. Point limits are displayed in plot captions.}
\value{A ggplot object that can be customized or exported with ggplot2.}
