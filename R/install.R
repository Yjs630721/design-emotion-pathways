# Install the R packages used by R/run_analysis.R.
pkgs <- c("lme4")
missing <- setdiff(pkgs, rownames(utils::installed.packages()))
if (length(missing)) utils::install.packages(missing, repos = "https://cloud.r-project.org")
invisible(lapply(pkgs, library, character.only = TRUE))
message("R packages ready: ", paste(pkgs, collapse = ", "))
