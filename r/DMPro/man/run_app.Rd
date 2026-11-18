\name{run_app}
\alias{run_app}
\title{Launch the DMPro Shiny interface}
\usage{run_app(model = NULL, host = "127.0.0.1", port = NULL, launch.browser = interactive())}
\arguments{
\item{model}{Optional open imputer handle. NULL offers registered pretrained models.}
\item{host,port}{Shiny host and port. The default host is local only.}
\item{launch.browser}{Whether to open a browser.}
}
\description{Upload a probe-by-sample CSV, choose output probes and chromosomes,
then click Start imputation. Uses the real DMPro API and exports beta results as CSV.
Changing inputs clears previous results. Shiny is an optional dependency.}
\value{The result of shiny::runApp.}
