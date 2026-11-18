.minfi_beta <- function(x) {
    if (!requireNamespace("minfi", quietly = TRUE)) stop("Install minfi to read this input.")
    minfi::getBeta(x)
}

.beta_matrix <- function(x) {
    if (methods::is(x, "GenomicRatioSet") || methods::is(x, "MethylSet")) {
        x <- .minfi_beta(x)
    } else if (methods::is(x, "SummarizedExperiment")) {
        assays <- SummarizedExperiment::assayNames(x)
        x <- SummarizedExperiment::assay(x, if ("Beta" %in% assays) "Beta" else 1L)
    }
    if (is.data.frame(x)) x <- as.matrix(x)
    if (!is.matrix(x) || !is.numeric(x)) stop("x must contain a numeric beta matrix.")
    if (is.null(rownames(x)) || is.null(colnames(x))) {
        stop("Supply probe rownames and sample colnames.")
    }
    for (ids in dimnames(x)) {
        if (anyNA(ids) || any(!nzchar(ids)) || anyDuplicated(ids)) {
            stop("Probe and sample labels must be nonempty and unique.")
        }
    }
    x
}

.result_output <- function(result, x, as) {
    beta <- result$beta
    annotation <- result$annotation
    if (!identical(as.character(rownames(beta)), rownames(annotation))) {
        stop("Backend annotation does not match output probe order.")
    }
    if (as == "matrix") {
        attr(beta, "annotation") <- annotation
        attr(beta, "report") <- result$report
        attr(beta, "not_predicted") <- result$not_predicted
        attr(beta, "latent") <- result$latent
        return(beta)
    }
    cd <- S4Vectors::DataFrame(row.names = colnames(beta))
    if (methods::is(x, "SummarizedExperiment")) {
        cd <- SummarizedExperiment::colData(x)[colnames(beta), , drop = FALSE]
    }
    SummarizedExperiment::SummarizedExperiment(
        assays = list(Beta = beta), rowData = S4Vectors::DataFrame(annotation),
        colData = cd, metadata = result[c("report", "not_predicted", "latent")])
}

.annotation <- function(x) {
    if (methods::is(x, "SummarizedExperiment")) {
        annotation <- as.data.frame(SummarizedExperiment::rowData(x))
        if (!"chr" %in% names(annotation) || !any(c("pos", "MAPINFO") %in% names(annotation))) return(NULL)
        return(annotation)
    }
    attr(x, "annotation", exact = TRUE)
}

.integer_arg <- function(x, name, nullable = TRUE) {
    if (is.null(x) && nullable) return(NULL)
    if (!is.numeric(x) || anyNA(x) || any(!is.finite(x)) ||
        any(x != trunc(x)) || any(abs(x) > .Machine$integer.max)) {
        stop(name, " must contain integers.")
    }
    stats::setNames(as.integer(x), names(x))
}
