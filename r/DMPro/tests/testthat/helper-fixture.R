tiny_inputs <- function() {
    source_ids <- sprintf("cg%08d", 0:7)
    target_ids <- sprintf("cg%08d", 4:19)
    samples <- paste0("s", 0:11)
    source <- matrix(.1 + ((seq_len(96) * 13) %% 79) / 100, 8,
                     dimnames = list(source_ids, samples))
    target <- matrix(.1 + ((seq_len(192) * 17) %% 79) / 100, 16,
                     dimnames = list(target_ids, samples))
    annotation <- list(
        source = data.frame(ID = source_ids, chr = 22L, pos = 100:107),
        target = data.frame(ID = c(rev(target_ids), "cg00000099"),
                            chr = 22L, pos = c(200:215, 999L)))
    list(source = source, target = target, annotation = annotation)
}

tiny_fit <- function() {
    if (!nzchar(Sys.getenv("DMPRO_PYTHON"))) {
        testthat::skip("Set DMPRO_PYTHON to run the Python integration tests.")
    }
    x <- tiny_inputs()
    fit_imputer(x$source, x$target[16:1, 12:1], "HM450", "EPIC",
                annotation = x$annotation, val_samples = "s11", epochs = 1,
                bin_size = 8, step_size = 8, encodings_size = 4, rank = 2,
                betas = 2, device = "cpu")
}

has_python_pointer <- function(x) {
    if (typeof(x) == "externalptr" || inherits(x, "python.builtin.object")) return(TRUE)
    if (is.list(x) && any(vapply(x, has_python_pointer, logical(1)))) return(TRUE)
    attributes <- attributes(x)
    !is.null(attributes) && any(vapply(attributes, has_python_pointer, logical(1)))
}
