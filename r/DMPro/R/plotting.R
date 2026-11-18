utils::globalVariables(c("chr", "rmse", "method", "correlation",
                         "truth", "prediction", "beta", "dataset"))

.aligned_pair <- function(pred, truth) {
    pred <- .beta_matrix(pred)
    truth <- .beta_matrix(truth)
    probes <- intersect(rownames(pred), rownames(truth))
    samples <- intersect(colnames(pred), colnames(truth))
    if (!length(probes) || !length(samples)) stop("No shared probe and sample labels.")
    list(prediction = pred[probes, samples, drop = FALSE],
         truth = truth[probes, samples, drop = FALSE])
}

.paired_values <- function(pred, truth) {
    pair <- .aligned_pair(pred, truth)
    keep <- is.finite(pair$prediction) & is.finite(pair$truth)
    data.frame(prediction = pair$prediction[keep], truth = pair$truth[keep])
}

.point_limit <- function(n, max_points) {
    if (length(max_points) != 1L || !is.numeric(max_points) || is.na(max_points) || max_points < 1) {
        stop("max_points must be positive.")
    }
    if (is.infinite(max_points) || n <= max_points) return(seq_len(n))
    unique(as.integer(seq(1, n, length.out = floor(max_points))))
}

plot_rmse_by_chr <- function(metrics) {
    needed <- c("chr", "scope", "rmse", "method")
    if (!is.data.frame(metrics) || !all(needed %in% names(metrics))) {
        stop("Supply the table returned by evaluate_imputation().")
    }
    data <- metrics[metrics$scope == "sample" & metrics$chr != "all", , drop = FALSE]
    data$chr <- factor(data$chr, levels = unique(data$chr))
    ggplot2::ggplot(data, ggplot2::aes(x = chr, y = rmse, fill = method)) +
        ggplot2::geom_boxplot(alpha = .25, linewidth = .6, na.rm = TRUE) +
        ggplot2::scale_fill_manual(values = c(model = "#D06733", train_mean = "#3E6E9F")) +
        ggplot2::theme_classic() + ggplot2::labs(x = "Chromosome", y = "Sample RMSE", fill = "Method")
}

plot_probe_corr <- function(pred, truth, annotation = .annotation(pred)) {
    pair <- .aligned_pair(pred, truth)
    probes <- rownames(pair$prediction)
    correlation <- vapply(seq_along(probes), function(i) {
        x <- pair$prediction[i, ]
        y <- pair$truth[i, ]
        keep <- is.finite(x) & is.finite(y)
        x <- x[keep]
        y <- y[keep]
        if (length(x) < 2L || length(unique(x)) < 2L || length(unique(y)) < 2L) return(NA_real_)
        stats::cor(x, y)
    }, numeric(1))
    chr <- rep("unknown", length(probes))
    if (!is.null(annotation) && "chr" %in% names(annotation)) {
        ids <- if ("ID" %in% names(annotation)) annotation$ID else rownames(annotation)
        if (anyDuplicated(ids)) stop("Annotation probe IDs must be unique.")
        chr <- as.character(annotation$chr[match(probes, ids)])
        chr[is.na(chr)] <- "unknown"
    }
    data <- data.frame(probe = probes, chr = chr, correlation = correlation)
    data$chr <- factor(data$chr, levels = unique(data$chr))
    ggplot2::ggplot(data, ggplot2::aes(x = chr, y = correlation)) +
        ggplot2::geom_boxplot(fill = "#D06733", alpha = .25, linewidth = .6, na.rm = TRUE) +
        ggplot2::theme_classic() + ggplot2::labs(x = "Chromosome", y = "Probe Pearson correlation",
            caption = "Correlations use finite paired samples; constant probes are undefined.")
}

plot_pred_vs_truth <- function(pred, truth, max_points = 100000L) {
    data <- .paired_values(pred, truth)
    n <- nrow(data)
    data <- data[.point_limit(n, max_points), , drop = FALSE]
    ggplot2::ggplot(data, ggplot2::aes(x = truth, y = prediction)) +
        ggplot2::geom_point(alpha = .15, size = .5, color = "#D06733") +
        ggplot2::geom_abline(slope = 1, intercept = 0, linetype = 2) +
        ggplot2::coord_equal() + ggplot2::theme_classic() +
        ggplot2::labs(x = "True beta", y = "Predicted beta",
            caption = sprintf("Showing %s of %s finite label-aligned pairs (deterministic selection).", nrow(data), n))
}

plot_beta_density <- function(pred, truth = NULL, max_points = 100000L) {
    frames <- list(Predicted = .beta_matrix(pred))
    if (!is.null(truth)) {
        pair <- .aligned_pair(pred, truth)
        keep <- is.finite(pair$prediction) & is.finite(pair$truth)
        frames <- list(Predicted = pair$prediction[keep], Truth = pair$truth[keep])
    }
    data <- do.call(rbind, lapply(names(frames), function(name) {
        values <- frames[[name]]
        values <- values[is.finite(values)]
        values <- values[.point_limit(length(values), max_points)]
        data.frame(beta = values, dataset = rep(name, length(values)))
    }))
    ggplot2::ggplot(data, ggplot2::aes(x = beta, color = dataset, fill = dataset)) +
        ggplot2::geom_density(alpha = .15, na.rm = TRUE) +
        ggplot2::scale_color_manual(values = c(Predicted = "#D06733", Truth = "#3E6E9F")) +
        ggplot2::scale_fill_manual(values = c(Predicted = "#D06733", Truth = "#3E6E9F")) +
        ggplot2::theme_classic() + ggplot2::labs(x = "Beta", y = "Density", color = NULL, fill = NULL,
            caption = paste("At most", max_points, "finite values per dataset; deterministic selection."))
}
