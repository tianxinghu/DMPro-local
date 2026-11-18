test_that("native coordinates, selected sample order and saved RNG survive R", {
    x <- tiny_inputs()
    model <- tiny_fit()
    on.exit(close_imputer(model))
    selected <- c("s9", "s1", "s5")
    x$source[1, 1] <- NA_real_
    result <- impute_methylation(x$source[8:1, ], model, output = "all_target",
                                 samples = selected, return_latent = TRUE, as = "matrix")
    expect_identical(colnames(result), selected)
    expect_identical(rownames(result), rev(rownames(x$target)))
    ann <- attr(result, "annotation")
    expect_equal(ann["cg00000019", "pos"], 200)
    expect_equal(ann["cg00000004", "pos"], 215)
    expect_identical(rownames(ann), rownames(result))
    expect_false(has_python_pointer(result))
    expect_false(has_python_pointer(model$info))
    expect_equal(attr(result, "report")$n_encoding_samples, 12)
    expect_equal(attr(result, "report")$n_samples, 3)
    expect_identical(unlist(attr(result, "not_predicted")), "cg00000099")
    latent <- attr(result, "latent")[["22"]]
    expect_identical(rownames(latent$source), colnames(x$source))
    expect_identical(rownames(latent$target), selected)
    again <- impute_methylation(x$source, model, output = "all_target",
                                samples = selected, return_latent = TRUE, as = "matrix")
    expect_identical(result, again)
    path <- tempfile("model-")
    save_imputer(model, path, dtype = "float32")
    loaded <- load_imputer(path, device = "cpu")
    on.exit(close_imputer(loaded), add = TRUE)
    after <- impute_methylation(x$source, loaded, output = "all_target",
                                samples = selected, as = "matrix")
    expect_equal(as.vector(after), as.vector(result), tolerance = 0)
    expect_identical(attr(after, "annotation"), ann)
    expect_error(impute_methylation(x$source, loaded, samples = "missing"), "sample")
    close_imputer(loaded)
    close_imputer(loaded)
    expect_error(impute_methylation(x$source, loaded), "closed")
})

test_that("SE preserves sample metadata and measured values", {
    x <- tiny_inputs()
    model <- tiny_fit()
    on.exit(close_imputer(model))
    se <- SummarizedExperiment::SummarizedExperiment(
        assays = list(Beta = x$source),
        colData = S4Vectors::DataFrame(group = letters[1:12], row.names = colnames(x$source)))
    out <- impute_methylation(se, model, output = "merged", samples = c("s8", "s2"))
    expect_s4_class(out, "SummarizedExperiment")
    expect_identical(as.character(SummarizedExperiment::colData(out)$group), c("i", "c"))
    observed <- SummarizedExperiment::assay(out)[rownames(x$source), ]
    expect_equal(observed, x$source[, c("s8", "s2")], ignore_attr = TRUE)
    expect_true(all(c("chr", "pos", "status") %in% colnames(SummarizedExperiment::rowData(out))))
    expect_equal(S4Vectors::metadata(out)$report$n_encoding_samples, 12)
    one <- impute_methylation(se, model, samples = "s2", as = "matrix")
    expect_identical(dim(one), c(12L, 1L))
    metrics <- evaluate_imputation(out, x$target[, c("s2", "s8")])
    expect_true(all(c("chr", "rmse", "pearson_mean", "n_values") %in% names(metrics)))
    expect_true(all(is.finite(metrics$rmse)))
})

test_that("integer options reject truncation", {
    expect_error(.integer_arg(1.5, "rank"), "integers")
    expect_identical(.integer_arg(2, "beta"), 2L)
})
