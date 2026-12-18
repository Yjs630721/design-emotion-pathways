#!/usr/bin/env Rscript
# Model estimation and bootstrap in R (lme4), mirroring scripts/run.py and scripts/robustness.py.
#
# Run from the repository root after the Python steps up to score_dictionary.py:
#   Rscript R/run_analysis.R                                   # synthetic demo data
#   Rscript R/run_analysis.R --data-dir data/processed --n-boot 5000 --cores 8
#
# Options:
#   --data-dir  folder with entries_annotated.csv, visual_entry.csv, emotion_dictionary.csv
#               (default data/synthetic/processed)
#   --out       output folder (default outputs/R)
#   --n-boot    bootstrap resamples (default 99; the full analysis uses 5000)
#   --seed      random seed (default 2026)
#   --cores     parallel workers for the bootstrap on Unix (default 1)
#   --length    length control: ln (default), logz, z, raw
#   --nagq      quadrature points for glmer (default 1 = Laplace)
#   --skip-robustness  skip the five robustness checks

args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(name, default) {
  i <- match(paste0("--", name), args)
  if (is.na(i)) default else args[i + 1]
}
has_flag <- function(name) paste0("--", name) %in% args

file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
script_dir <- if (length(file_arg)) dirname(normalizePath(sub("^--file=", "", file_arg))) else "R"
source(file.path(script_dir, "functions.R"))

data_dir <- get_arg("data-dir", "data/synthetic/processed")
out_dir <- get_arg("out", "outputs/R")
n_boot <- as.integer(get_arg("n-boot", "99"))
seed <- as.integer(get_arg("seed", "2026"))
cores <- as.integer(get_arg("cores", "1"))
spec <- default_spec(length = get_arg("length", "ln"), nagq = as.integer(get_arg("nagq", "1")))
alpha <- 0.05

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
if (grepl("synthetic", data_dir)) message("Synthetic demo data; numbers are illustrative only.")

read_table <- function(name, required = TRUE) {
  path <- file.path(data_dir, name)
  if (!file.exists(path)) {
    if (required) stop("Required file not found: ", path, ". See data/README.md.")
    return(NULL)
  }
  utils::read.csv(path, colClasses = c(entry_id = "character"), stringsAsFactors = FALSE)
}
write_out <- function(df, name) utils::write.csv(df, file.path(out_dir, paste0(name, ".csv")), row.names = FALSE)

df <- read_table("entries_annotated.csv")
df$destination_id <- as.character(df$destination_id)
vis <- read_table("visual_entry.csv", required = FALSE)
dic <- read_table("emotion_dictionary.csv", required = FALSE)
if (!is.null(vis)) df <- merge(df, vis, by = "entry_id", all.x = TRUE, sort = FALSE)
if (!is.null(dic)) df <- merge(df, dic, by = "entry_id", all.x = TRUE, sort = FALSE)

message("Fitting main model on ", nrow(df), " entries")
fit <- fit_mediation(df, spec)
write_out(fit$path_a, "path_a")
write_out(fit$path_b, "path_b")
write_out(fit$effects, "effects")
write_out(group_means(fit), "group_means")
info <- model_info(fit)
writeLines(info, file.path(out_dir, "model_info.txt"))
cat(info, sep = "\n")

write_out(icc_table(df, spec), "icc")
write_out(lrt_full_vs_partial(df, spec), "lrt")

message("Bootstrap: ", n_boot, " resamples of destinations on ", cores, " core(s)")
bt <- cluster_bootstrap(df, spec, n_boot, seed, cores)
diffs <- group_difference_table(fit, bt$boot, spec$level)
write_out(diffs, "group_differences")
write_out(data.frame(n_boot = n_boot, failed = bt$failed), "bootstrap_info")
write_out(hypothesis_summary(fit, diffs, alpha), "hypotheses")

if (!has_flag("skip-robustness")) {
  if (is.null(vis) || is.null(dic)) {
    message("visual_entry.csv or emotion_dictionary.csv missing: robustness checks skipped")
  } else {
    rb <- run_checks(df, spec, fit$effects, alpha)
    write_out(rb$summary, "robustness_summary")
    write_out(rb$per_dim, "robustness_significance_changes")
    write_out(rb$effects, "robustness_effects")
  }
}

writeLines(utils::capture.output(utils::sessionInfo()), file.path(out_dir, "session_info.txt"))
message("Done. Results in ", out_dir)
