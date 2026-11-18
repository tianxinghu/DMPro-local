fit_imputer <- function(source, target, src_platform, tgt_platform,
                        annotation = NULL, val_samples = NULL, val_frac = .1,
                        seed = 0L, bin_table = NULL, bin_size = NULL, step_size = NULL,
                        epochs = 300L, lr = 1e-3, batch_size = 128L,
                        encodings_size = 128L, latent_norm = "batch", latent_act = "sigmoid",
                        early_stopping = "best_val", patience = NULL, rank = 400L,
                        betas = c(2L, 1L), device = "auto", chromosomes = NULL, value = "beta") {
    args <- as.list(environment())
    args$source <- .beta_matrix(source)
    args$target <- .beta_matrix(target)
    for (key in c("seed", "epochs", "batch_size", "encodings_size", "patience", "rank")) {
        args[[key]] <- .integer_arg(args[[key]], key)
    }
    for (key in c("bin_size", "step_size")) {
        number <- .integer_arg(args[[key]], key)
        args[[key]] <- if (!is.null(names(number))) as.list(number) else number
    }
    args$betas <- as.list(.integer_arg(betas, "betas", nullable = FALSE))
    args$chromosomes <- if (is.null(chromosomes)) NULL else as.list(.integer_arg(chromosomes, "chromosomes"))
    args$val_samples <- if (is.null(val_samples)) NULL else as.list(as.character(val_samples))
    model <- .new_backend()
    ok <- FALSE
    on.exit(if (!ok) close_imputer(model))
    model$info <- .dispatch(model, "fit", args)
    ok <- TRUE
    model
}

load_imputer <- function(model, device = "auto", cache_dir = NULL) {
    if (!is.character(model) || length(model) != 1L || is.na(model)) {
        stop("model must be a directory or pretrained model name.")
    }
    pretrained <- !dir.exists(path.expand(model))
    if (!pretrained) model <- normalizePath(path.expand(model), mustWork = TRUE)
    handle <- .new_backend()
    ok <- FALSE
    on.exit(if (!ok) close_imputer(handle))
    handle$info <- .dispatch(handle, "load", list(model = model, pretrained = pretrained,
                                                device = device, cache_dir = cache_dir))
    ok <- TRUE
    handle
}

save_imputer <- function(model, path, dtype = c("float16", "float32"), overwrite = FALSE) {
    path <- normalizePath(path.expand(path), mustWork = FALSE)
    .dispatch(model, "save", list(path = path, dtype = match.arg(dtype), overwrite = overwrite))
    invisible(path)
}

impute_methylation <- function(x, model, output = c("specific", "all_target", "merged"),
                               beta = NULL, batch_size = NULL, chromosomes = NULL,
                               as = c("SummarizedExperiment", "matrix"), samples = NULL,
                               seed = NULL, return_latent = FALSE, value = "beta", src_platform = NULL) {
    matrix <- .beta_matrix(x)
    if (is.character(model)) {
        model <- load_imputer(model)
        on.exit(close_imputer(model))
    }
    result <- .dispatch(model, "impute", list(X = matrix, output = match.arg(output),
        beta = .integer_arg(beta, "beta"),
        batch_size = .integer_arg(batch_size, "batch_size"),
        chromosomes = if (is.null(chromosomes)) NULL else as.list(.integer_arg(chromosomes, "chromosomes")),
        samples = if (is.null(samples)) NULL else as.list(as.character(samples)),
        seed = .integer_arg(seed, "seed"), return_latent = return_latent,
        value = value, src_platform = src_platform))
    .result_output(result, x, match.arg(as))
}

evaluate_imputation <- function(pred, truth, train_mean = NULL, annotation = .annotation(pred)) {
    if (!is.null(train_mean) && (!is.numeric(train_mean) || is.null(names(train_mean)) ||
        anyNA(names(train_mean)) || any(!nzchar(names(train_mean))) || anyDuplicated(names(train_mean)))) {
        stop("train_mean must be numeric with unique probe names.")
    }
    backend <- .new_backend()
    on.exit(close_imputer(backend))
    .dispatch(backend, "evaluate", list(pred = .beta_matrix(pred), truth = .beta_matrix(truth),
                                        train_mean = train_mean, annotation = annotation))
}

list_models <- function() {
    backend <- .new_backend()
    on.exit(close_imputer(backend))
    .dispatch(backend, "list")
}

download_model <- function(name, chromosomes = NULL, cache_dir = NULL) {
    backend <- .new_backend()
    on.exit(close_imputer(backend))
    .dispatch(backend, "download", list(name = name,
        chromosomes = if (is.null(chromosomes)) NULL else as.list(.integer_arg(chromosomes, "chromosomes")),
        cache_dir = cache_dir))
}
