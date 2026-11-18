.app_server <- function(model = NULL) {
    function(input, output, session) {
        result <- shiny::reactiveVal(NULL)
        status <- shiny::reactiveVal("Upload a probe-by-sample beta CSV to begin.")
        current <- model
        current_name <- NULL
        owned <- is.null(model)
        session$onSessionEnded(function() {
            if (owned && !is.null(current)) close_imputer(current)
        })
        source <- shiny::reactive({
            shiny::req(input$file1)
            .beta_matrix(utils::read.csv(input$file1$datapath, row.names = 1L, check.names = FALSE))
        })
        shiny::observeEvent(list(input$file1, input$model_name, input$chromosomes, input$output_mode), {
            result(NULL)
            status(if (is.null(input$file1)) "Upload a beta CSV to begin." else "Ready. Click Start imputation.")
        }, ignoreNULL = FALSE)
        shiny::observeEvent(input$start, {
            shiny::req(input$file1)
            result(NULL)
            status("Imputation is running.")
            tryCatch({
                x <- source()
                if (owned && !identical(current_name, input$model_name)) {
                    if (!is.null(current)) close_imputer(current)
                    current <- NULL
                    current <- load_imputer(input$model_name)
                    current_name <- input$model_name
                }
                chromosomes <- input$chromosomes
                if (is.null(chromosomes) || !length(chromosomes) || "all" %in% chromosomes) {
                    chromosomes <- NULL
                } else chromosomes <- as.integer(chromosomes)
                result(shiny::withProgress(message = "Imputing methylation", {
                    impute_methylation(x, current, output = input$output_mode,
                                       chromosomes = chromosomes, as = "matrix")
                }))
                status(sprintf("Complete: %s probes and %s samples.", nrow(result()), ncol(result())))
            }, error = function(e) status(paste("Imputation failed:", conditionMessage(e))))
        })
        output$status <- shiny::renderText(status())
        output$dataPreview <- shiny::renderTable({
            x <- source()
            x[seq_len(min(10L, nrow(x))), seq_len(min(6L, ncol(x))), drop = FALSE]
        }, rownames = TRUE)
        output$resultPreview <- shiny::renderTable({
            x <- result()
            shiny::req(x)
            x[seq_len(min(10L, nrow(x))), seq_len(min(6L, ncol(x))), drop = FALSE]
        }, rownames = TRUE)
        write_result <- function(file) {
            shiny::req(result())
            utils::write.csv(result(), file)
        }
        output$downloadData <- shiny::downloadHandler(
            filename = function() paste0("DMPro-imputed-", Sys.Date(), ".csv"), content = write_result)
    }
}

.dmpro_app <- function(model = NULL) {
    if (!requireNamespace("shiny", quietly = TRUE)) stop("Install shiny to launch the app.")
    if (!is.null(model) && !inherits(model, "dmpro_imputer")) {
        stop("Supply an imputer handle from load_imputer() or fit_imputer().")
    }
    choices <- if (is.null(model)) list_models()$name else "Provided model"
    ui <- shiny::fluidPage(
        shiny::titlePanel("DMPro methylation imputation"),
        shiny::sidebarLayout(
            shiny::sidebarPanel(
                shiny::fileInput("file1", "Beta CSV (probe IDs in the first column)", accept = ".csv"),
                shiny::selectInput("model_name", "Model", choices = choices),
                shiny::selectizeInput("chromosomes", "Chromosomes", choices = c("all", as.character(1:22)),
                                      selected = "all", multiple = TRUE),
                shiny::selectInput("output_mode", "Output probes", choices = c(
                    "Target-specific" = "specific", "All target" = "all_target", "Merged" = "merged")),
                shiny::actionButton("start", "Start imputation"),
                shiny::hr(), shiny::downloadButton("downloadData", "Download results")),
            shiny::mainPanel(shiny::tabsetPanel(
                shiny::tabPanel("Status", shiny::textOutput("status")),
                shiny::tabPanel("Uploaded data", shiny::tableOutput("dataPreview")),
                shiny::tabPanel("Results preview", shiny::tableOutput("resultPreview"))))))
    shiny::shinyApp(ui, .app_server(model))
}

run_app <- function(model = NULL, host = "127.0.0.1", port = NULL, launch.browser = interactive()) {
    shiny::runApp(.dmpro_app(model), host = host, port = port, launch.browser = launch.browser)
}
