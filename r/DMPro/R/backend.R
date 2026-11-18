.new_backend <- function(python = Sys.getenv("DMPRO_PYTHON", ""), basilisk_env = NULL) {
    handle <- new.env(parent = emptyenv())
    class(handle) <- "dmpro_imputer"
    handle$closed <- FALSE
    if (nzchar(python)) {
        python <- normalizePath(path.expand(python), mustWork = TRUE)
        reticulate::use_python(python, required = TRUE)
        actual <- normalizePath(reticulate::py_config()$python, mustWork = TRUE)
        if (!identical(actual, python)) stop("Restart R to use DMPRO_PYTHON with this interpreter.")
        handle$backend <- "reticulate"
        handle$store <- new.env(parent = emptyenv())
    } else {
        handle$backend <- "basilisk"
        if (is.null(basilisk_env)) basilisk_env <- .python_environment()
        handle$process <- basilisk::basiliskStart(basilisk_env, shared = FALSE, fork = FALSE)
    }
    reg.finalizer(handle, function(x) try(close_imputer(x), silent = TRUE), onexit = TRUE)
    handle
}

.dispatch <- function(model, operation, args = list()) {
    if (!inherits(model, "dmpro_imputer")) stop("model must be a DMPro imputer handle.")
    if (isTRUE(model$closed)) stop("This imputer is closed; load it again.")
    if (model$backend == "reticulate") {
        return(.python_worker(operation, args, store = model$store))
    }
    basilisk::basiliskRun(model$process, fun = .python_worker,
                         operation = operation, args = args, persist = TRUE)
}

close_imputer <- function(model) {
    if (!inherits(model, "dmpro_imputer")) stop("model must be a DMPro imputer handle.")
    if (!isTRUE(model$closed)) {
        if (model$backend == "basilisk") basilisk::basiliskStop(model$process)
        if (model$backend == "reticulate") rm(list = ls(model$store), envir = model$store)
        model$closed <- TRUE
    }
    invisible(NULL)
}

.python_worker <- function(operation, args, store) {
    # Only pure R values cross the worker boundary.
    if (is.null(store$api)) {
        # Keep R's BLAS from replacing Torch's linked BLAS.
        reticulate::py_run_string(paste(c(
            "import os, sys",
            "if sys.platform.startswith('linux') and hasattr(os, 'RTLD_DEEPBIND'):",
            "    loaded = sys.modules.get('torch')",
            "    if loaded is not None and not getattr(loaded, '_dmpro_r_blas_isolated', False):",
            "        raise RuntimeError('Restart R and initialize DMPro before importing torch; existing BLAS bindings cannot be isolated.')",
            "    flags = sys.getdlopenflags()",
            "    try:",
            "        sys.setdlopenflags(flags | os.RTLD_DEEPBIND)",
            "        import torch",
            "    finally:",
            "        sys.setdlopenflags(flags)",
            "    torch._dmpro_r_blas_isolated = True",
            "else:",
            "    import torch"), collapse = "\n"), local = TRUE)
        store$api <- reticulate::import("dmpro", convert = FALSE)
    }
    pd <- reticulate::import("pandas", convert = FALSE)
    convert <- reticulate::py_to_r
    frame <- function(x) {
        storage.mode(x) <- "double"
        pd$DataFrame(reticulate::r_to_py(unname(x)),
                     index = as.list(rownames(x)), columns = as.list(colnames(x)))
    }
    matrix_out <- function(x) {
        out <- convert(x$to_numpy(copy = TRUE))
        dimnames(out) <- list(as.character(unlist(convert(x$index$tolist()))),
                             as.character(unlist(convert(x$columns$tolist()))))
        out
    }
    frame_out <- function(x) {
        out <- convert(x)
        attr(out, "pandas.index") <- NULL
        rownames(out) <- as.character(unlist(convert(x$index$tolist())))
        out
    }
    if (operation == "fit") {
        store$model <- store$api$Imputer(args$src_platform, args$tgt_platform, device = args$device)
        args$src_platform <- args$tgt_platform <- NULL
        args$source <- frame(args$source)
        args$target <- frame(args$target)
        if (!is.null(args$annotation)) args$annotation <- reticulate::r_to_py(args$annotation)
        if (!is.null(args$bin_table)) args$bin_table <- reticulate::r_to_py(args$bin_table)
        do.call(store$model$fit, args)
    } else if (operation == "load") {
        store$model <- if (args$pretrained) {
            store$api$Imputer$from_pretrained(args$model, cache_dir = args$cache_dir, device = args$device)
        } else store$api$Imputer$load(args$model, device = args$device)
    } else if (operation == "impute") {
        args$X <- frame(args$X)
        result <- do.call(store$model$impute, args)
        latent <- NULL
        if (reticulate::py_has_attr(result$latent, "keys")) {
            keys <- convert(reticulate::import_builtins(convert = FALSE)$list(result$latent$keys()))
            latent <- lapply(keys, function(key) {
                entry <- result$latent$`__getitem__`(as.integer(key))
                list(source = matrix_out(entry$`__getitem__`("source")),
                     target = matrix_out(entry$`__getitem__`("target")))
            })
            names(latent) <- as.character(unlist(keys))
        }
        return(list(beta = matrix_out(result$beta), annotation = frame_out(result$annotation),
                    report = convert(result$report), not_predicted = convert(result$not_predicted),
                    latent = latent))
    } else if (operation == "save") {
        do.call(store$model$save, args)
        return(invisible(NULL))
    } else if (operation == "evaluate") {
        args$pred <- frame(args$pred)
        args$truth <- frame(args$truth)
        if (!is.null(args$train_mean)) {
            values <- args$train_mean
            args$train_mean <- pd$Series(as.list(as.double(values)), index = as.list(names(values)))
        }
        if (!is.null(args$annotation)) args$annotation <- reticulate::r_to_py(args$annotation)
        return(frame_out(do.call(store$api$evaluate, args)))
    } else if (operation == "list") {
        return(frame_out(store$api$list_models()))
    } else if (operation == "download") {
        return(convert(reticulate::import_builtins(convert = FALSE)$str(do.call(store$api$download, args))))
    } else stop("Unknown DMPro backend operation.")
    list(src_platform = convert(store$model$src_platform),
         tgt_platform = convert(store$model$tgt_platform),
         chromosomes = convert(store$model$chromosomes), train_log = frame_out(store$model$train_log))
}
