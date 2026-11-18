.python_environment <- function() {
    dependencies <- c("numpy==2.2.5", "pandas==2.3.3", "torch==2.5.1")
    if (utils::packageVersion("basilisk") >= "1.24.0") {
        return(basilisk::BasiliskEnvironment(envname = "dmpro-python-0.1.0",
            pkgname = "DMPro", packages = dependencies, paths = "python"))
    }
    basilisk::BasiliskEnvironment(
        envname = "dmpro-python-0.1.0", pkgname = "DMPro",
        packages = c("python=3.10.20", "pip=25.0.1"), pip = dependencies, paths = "python")
}
