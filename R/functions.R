# Two-level mediation with lme4: path a (glmer, binomial), path b and direct paths (lmer),
# indirect a*b with delta-method intervals, Holm, VIF, ICC, full-vs-partial LRT,
# destination-cluster bootstrap with bias-corrected intervals, and robustness checks.
#
# Control coding (see configs and design_emotion/estimation/design.py for the Python twin):
#   year      factor, levels sorted, first year is the reference
#   platform  factor, levels ctrip < dianping < mafengwo, ctrip is the reference
#   has_photo 0/1
#   length    "ln" = ln(characters) (default), "logz" = standardized ln(1 + characters),
#             "z" = standardized characters, "raw" = characters
# Controls that are constant in a (sub)sample are dropped, so one-platform and
# photograph-only subsamples keep a full-rank design.

suppressPackageStartupMessages(library(lme4))

DIMENSIONS <- paste0("D", 1:6)
OUTCOMES <- c("nostalgia", "immersion", "restoration", "pleasure")
GROUPS <- c(D1 = "sensory", D2 = "sensory", D3 = "sensory",
            D4 = "narrative", D5 = "narrative", D6 = "narrative")
MEDIATOR <- "EPI"
CLUSTER <- "destination_id"
PLATFORM_LEVELS <- c("ctrip", "dianping", "mafengwo")
STAT_NAMES <- c("diff_a", paste0("diff_direct_", OUTCOMES), paste0("diff_indirect_", OUTCOMES))

default_spec <- function(length = "ln", nagq = 1L, reml = TRUE, level = 0.95) {
  list(
    dim_cols = setNames(DIMENSIONS, DIMENSIONS),
    out_cols = setNames(OUTCOMES, OUTCOMES),
    length = length,
    nagq = as.integer(nagq),
    reml = reml,
    level = level
  )
}

# ------------------------------------------------------------------ data preparation

prepare_frame <- function(df, spec) {
  # Drop rows with missing model variables and z-standardize continuous predictors.
  preds <- unname(spec$dim_cols)
  cols <- c(preds, MEDIATOR, unname(spec$out_cols), CLUSTER, "n_chars", "has_photo", "year", "platform")
  out <- df[stats::complete.cases(df[, cols]), , drop = FALSE]
  for (p in preds) {
    if (length(setdiff(unique(out[[p]]), c(0, 1))) > 0) {
      out[[p]] <- (out[[p]] - mean(out[[p]])) / stats::sd(out[[p]])
    }
  }
  out
}

add_controls <- function(df, length = "ln") {
  x <- as.numeric(df$n_chars)
  df$len_ctrl <- switch(
    length,
    ln = log(x),
    logz = { l <- log1p(x); (l - mean(l)) / stats::sd(l) },
    z = (x - mean(x)) / stats::sd(x),
    raw = x,
    stop("length must be one of ln, logz, z, raw")
  )
  df$has_photo <- as.numeric(df$has_photo)
  df$year_f <- factor(df$year, levels = sort(unique(df$year)))
  df$platform_f <- factor(df$platform, levels = intersect(PLATFORM_LEVELS, unique(df$platform)))
  df[[CLUSTER]] <- factor(df[[CLUSTER]])
  df
}

control_terms <- function(df) {
  terms <- c("len_ctrl", "has_photo", "year_f", "platform_f")
  terms[vapply(terms, function(t) length(unique(df[[t]])) > 1, logical(1))]
}

model_formula <- function(lhs, preds, df) {
  stats::as.formula(paste(lhs, "~", paste(c(preds, control_terms(df)), collapse = " + "),
                          "+ (1 |", CLUSTER, ")"))
}

wald <- function(model, names) {
  est <- lme4::fixef(model)[names]
  se <- sqrt(diag(as.matrix(stats::vcov(model))))[names]
  data.frame(coef = unname(est), se = unname(se), p = unname(2 * stats::pnorm(-abs(est / se))))
}

# ------------------------------------------------------------------ model fits

fit_path_a <- function(df, spec) {
  df <- add_controls(df, spec$length)
  lme4::glmer(
    model_formula(MEDIATOR, unname(spec$dim_cols), df),
    data = df, family = stats::binomial, nAGQ = spec$nagq,
    control = lme4::glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
  )
}

fit_outcome <- function(df, outcome_col, spec, with_dims = TRUE, reml = spec$reml) {
  df <- add_controls(df, spec$length)
  preds <- c(if (with_dims) unname(spec$dim_cols), MEDIATOR)
  lme4::lmer(model_formula(outcome_col, preds, df), data = df, REML = reml,
             control = lme4::lmerControl(calc.derivs = FALSE))
}

indirect_delta <- function(a, se_a, b, se_b, level = 0.95) {
  ab <- a * b
  se <- sqrt(b^2 * se_a^2 + a^2 * se_b^2)  # cov(a, b) = 0: separate models
  z <- stats::qnorm(0.5 + level / 2)
  c(indirect = ab, indirect_se = se, ci_low = ab - z * se, ci_high = ab + z * se)
}

vif_from_model <- function(model, targets) {
  X <- lme4::getME(model, "X")
  X <- X[, colnames(X) != "(Intercept)", drop = FALSE]
  inv <- solve(stats::cor(X))
  diag(inv)[targets]
}

fit_mediation <- function(df, spec) {
  df <- prepare_frame(df, spec)
  a_model <- fit_path_a(df, spec)
  path_a <- cbind(dimension = DIMENSIONS, wald(a_model, unname(spec$dim_cols)))

  b_rows <- list(); eff_rows <- list(); models <- list()
  for (o in OUTCOMES) {
    m <- fit_outcome(df, spec$out_cols[[o]], spec)
    models[[o]] <- m
    bw <- wald(m, MEDIATOR)
    b_rows[[o]] <- data.frame(outcome = o, bw)
    dw <- wald(m, unname(spec$dim_cols))
    p_adj <- stats::p.adjust(dw$p, method = "holm")
    vifs <- vif_from_model(m, unname(spec$dim_cols))
    for (k in seq_along(DIMENSIONS)) {
      ind <- indirect_delta(path_a$coef[k], path_a$se[k], bw$coef, bw$se, spec$level)
      eff_rows[[length(eff_rows) + 1]] <- data.frame(
        outcome = o, dimension = DIMENSIONS[k], group = GROUPS[[DIMENSIONS[k]]],
        direct = dw$coef[k], direct_se = dw$se[k], p = dw$p[k], p_adj = p_adj[k],
        indirect = ind[["indirect"]], indirect_se = ind[["indirect_se"]],
        ci_low = ind[["ci_low"]], ci_high = ind[["ci_high"]], vif = unname(vifs[k])
      )
    }
  }
  list(path_a = path_a, path_b = do.call(rbind, b_rows), effects = do.call(rbind, eff_rows),
       a_model = a_model, outcome_models = models, n = nrow(df),
       n_groups = length(unique(df[[CLUSTER]])))
}

model_info <- function(fit) {
  # length(fixef(.)) and VarCorr(.) for every model, as plain text.
  out <- c("== path a (glmer, binomial) ==",
           paste("length(fixef):", length(lme4::fixef(fit$a_model))),
           paste("fixef names:", paste(names(lme4::fixef(fit$a_model)), collapse = ", ")),
           utils::capture.output(print(lme4::VarCorr(fit$a_model))), "")
  for (o in OUTCOMES) {
    m <- fit$outcome_models[[o]]
    out <- c(out, sprintf("== outcome: %s (lmer, REML = %s) ==", o, lme4::isREML(m)),
             paste("length(fixef):", length(lme4::fixef(m))),
             paste("fixef names:", paste(names(lme4::fixef(m)), collapse = ", ")),
             utils::capture.output(print(lme4::VarCorr(m), comp = "Variance")), "")
  }
  out
}

# ------------------------------------------------------------------ ICC and LRT

icc_table <- function(df, spec) {
  df <- add_controls(prepare_frame(df, spec), spec$length)
  rows <- list()
  for (o in OUTCOMES) {
    f <- stats::as.formula(paste(spec$out_cols[[o]], "~ 1 + (1 |", CLUSTER, ")"))
    m <- lme4::lmer(f, data = df, REML = FALSE)
    vc <- as.data.frame(lme4::VarCorr(m))
    tau2 <- vc$vcov[vc$grp == CLUSTER]; s2 <- vc$vcov[vc$grp == "Residual"]
    rows[[o]] <- data.frame(variable = o, between_var = tau2, within_var = s2,
                            icc = tau2 / (tau2 + s2), scale = "observed")
  }
  f <- stats::as.formula(paste(MEDIATOR, "~ 1 + (1 |", CLUSTER, ")"))
  m <- lme4::glmer(f, data = df, family = stats::binomial, nAGQ = spec$nagq)
  tau2 <- as.data.frame(lme4::VarCorr(m))$vcov[1]
  rows[[MEDIATOR]] <- data.frame(variable = MEDIATOR, between_var = tau2, within_var = pi^2 / 3,
                                 icc = tau2 / (tau2 + pi^2 / 3), scale = "latent")
  do.call(rbind, rows)
}

lrt_full_vs_partial <- function(df, spec) {
  # Partial (direct paths free) vs full mediation (direct paths fixed at zero), both by ML.
  df <- prepare_frame(df, spec)
  rows <- list()
  for (o in OUTCOMES) {
    partial <- fit_outcome(df, spec$out_cols[[o]], spec, with_dims = TRUE, reml = FALSE)
    full <- fit_outcome(df, spec$out_cols[[o]], spec, with_dims = FALSE, reml = FALSE)
    ll_p <- as.numeric(stats::logLik(partial)); ll_f <- as.numeric(stats::logLik(full))
    stat <- 2 * (ll_p - ll_f)
    rows[[o]] <- data.frame(outcome = o, loglik_partial = ll_p, loglik_full = ll_f, chi2 = stat,
                            df = length(DIMENSIONS), p = stats::pchisq(stat, length(DIMENSIONS), lower.tail = FALSE),
                            n_params = attr(stats::logLik(partial), "df"), n_obs = stats::nobs(partial))
  }
  out <- do.call(rbind, rows)
  pooled <- data.frame(outcome = "pooled", loglik_partial = sum(out$loglik_partial),
                       loglik_full = sum(out$loglik_full), chi2 = sum(out$chi2), df = sum(out$df))
  pooled$p <- stats::pchisq(pooled$chi2, pooled$df, lower.tail = FALSE)
  pooled$n_params <- NA; pooled$n_obs <- NA
  rbind(out, pooled)
}

# ------------------------------------------------------------------ group comparisons

group_means <- function(fit) {
  e <- fit$effects
  rows <- lapply(OUTCOMES, function(o) {
    s <- e[e$outcome == o, ]
    ind <- tapply(s$indirect, s$group, mean); dir <- tapply(s$direct, s$group, mean)
    data.frame(outcome = o,
               indirect_narrative = ind[["narrative"]], indirect_sensory = ind[["sensory"]],
               indirect_ratio = ind[["narrative"]] / ind[["sensory"]],
               direct_sensory = dir[["sensory"]], direct_narrative = dir[["narrative"]],
               direct_ratio = dir[["sensory"]] / dir[["narrative"]])
  })
  do.call(rbind, rows)
}

group_statistics <- function(a, b, direct) {
  # a: 6 path-a coefficients; b: named 4 path-b coefficients; direct: list of 6-vectors by outcome.
  narr <- GROUPS[DIMENSIONS] == "narrative"
  diff_a <- mean(a[narr]) - mean(a[!narr])
  diff_dir <- vapply(OUTCOMES, function(o) mean(direct[[o]][!narr]) - mean(direct[[o]][narr]), numeric(1))
  diff_ind <- diff_a * b[OUTCOMES]
  stats::setNames(c(diff_a, diff_dir, diff_ind), STAT_NAMES)
}

statistics_from_fit <- function(fit) {
  b <- stats::setNames(fit$path_b$coef, fit$path_b$outcome)
  direct <- lapply(stats::setNames(OUTCOMES, OUTCOMES), function(o) fit$effects$direct[fit$effects$outcome == o])
  group_statistics(fit$path_a$coef, b, direct)
}

refit_statistics <- function(df, spec) {
  a_model <- fit_path_a(df, spec)
  a <- unname(lme4::fixef(a_model)[unname(spec$dim_cols)])
  b <- numeric(0); direct <- list()
  for (o in OUTCOMES) {
    m <- fit_outcome(df, spec$out_cols[[o]], spec)
    b[[o]] <- lme4::fixef(m)[[MEDIATOR]]
    direct[[o]] <- unname(lme4::fixef(m)[unname(spec$dim_cols)])
  }
  group_statistics(a, b, direct)
}

cluster_bootstrap <- function(df, spec, n_boot, seed, cores = 1L) {
  # Resample destinations with replacement; duplicated destinations get distinct labels.
  df <- prepare_frame(df, spec)
  clusters <- unique(as.character(df[[CLUSTER]]))
  by_cluster <- split(df, as.character(df[[CLUSTER]]))
  one <- function(r) {
    draw <- sample(clusters, length(clusters), replace = TRUE)
    parts <- lapply(seq_along(draw), function(k) {
      p <- by_cluster[[draw[k]]]; p[[CLUSTER]] <- paste0(draw[k], "#", k); p
    })
    s <- do.call(rbind, parts)
    tryCatch(suppressMessages(suppressWarnings(refit_statistics(s, spec))),
             error = function(e) rep(NA_real_, length(STAT_NAMES)))
  }
  RNGkind("L'Ecuyer-CMRG")
  set.seed(seed)
  res <- if (cores > 1L && .Platform$OS.type == "unix") {
    parallel::mclapply(seq_len(n_boot), one, mc.cores = cores, mc.set.seed = TRUE)
  } else {
    lapply(seq_len(n_boot), one)
  }
  boot <- do.call(rbind, res)
  colnames(boot) <- STAT_NAMES
  failed <- sum(!stats::complete.cases(boot))
  list(boot = boot[stats::complete.cases(boot), , drop = FALSE], failed = failed)
}

bc_interval <- function(estimate, boot, level = 0.95) {
  B <- length(boot)
  prop <- min(max(mean(boot < estimate), 1 / (B + 1)), B / (B + 1))
  z0 <- stats::qnorm(prop); z <- stats::qnorm(0.5 + level / 2)
  unname(stats::quantile(boot, stats::pnorm(c(2 * z0 - z, 2 * z0 + z)), type = 7))
}

group_difference_table <- function(fit, boot, level = 0.95) {
  est <- statistics_from_fit(fit)
  rows <- lapply(STAT_NAMES, function(s) {
    ci <- bc_interval(est[[s]], boot[, s], level)
    data.frame(statistic = s, estimate = est[[s]], ci_low = ci[1], ci_high = ci[2],
               excludes_zero = ci[1] > 0 || ci[2] < 0)
  })
  do.call(rbind, rows)
}

hypothesis_summary <- function(fit, diffs, alpha = 0.05) {
  h1 <- all(fit$path_a$coef > 0 & fit$path_a$p < alpha) && all(fit$path_b$coef > 0 & fit$path_b$p < alpha)
  d <- diffs; rownames(d) <- d$statistic
  ok <- function(prefix) Filter(function(o) d[paste0(prefix, o), "estimate"] > 0 && d[paste0(prefix, o), "excludes_zero"], OUTCOMES)
  h2 <- ok("diff_direct_"); h3 <- ok("diff_indirect_")
  gm <- group_means(fit)
  h4 <- gm$outcome[which.max(gm$indirect_narrative)] == OUTCOMES[1] &&
    gm$outcome[which.min(gm$direct_sensory)] == OUTCOMES[1]
  n_sig <- sum(fit$effects$p_adj < alpha)
  data.frame(
    hypothesis = c("H1", "H2", "H3", "H4", "direct effects"),
    supported = c(h1, length(h2) == 4, length(h3) == 4, h4, NA),
    detail = c(
      if (h1) "all a and b positive and significant" else "not all a and b positive and significant",
      sprintf("supported on %d/4: %s", length(h2), if (length(h2)) paste(h2, collapse = ", ") else "none"),
      sprintf("supported on %d/4: %s", length(h3), if (length(h3)) paste(h3, collapse = ", ") else "none"),
      paste("read from group means; ordering anchored on", OUTCOMES[1]),
      sprintf("%d/%d significant after Holm within outcome", n_sig, nrow(fit$effects))
    )
  )
}

# ------------------------------------------------------------------ robustness

ROBUSTNESS_CHECKS <- list(
  list(name = "platform_ctrip", label = "Ctrip only", platform = "ctrip"),
  list(name = "platform_mafengwo", label = "Mafengwo only", platform = "mafengwo"),
  list(name = "platform_dianping", label = "Dianping only", platform = "dianping"),
  list(name = "photo_visual", label = "Photograph subsample, continuous visual D1-D3",
       require = c("D1_vis", "D2_vis", "D3_vis"),
       dimension_columns = c(D1 = "D1_vis", D2 = "D2_vis", D3 = "D3_vis")),
  list(name = "dictionary_emotion", label = "Dictionary-based emotion scores",
       outcome_columns = c(nostalgia = "nostalgia_dict", immersion = "immersion_dict",
                           restoration = "restoration_dict", pleasure = "pleasure_dict"))
)

apply_check <- function(df, spec, check) {
  if (!is.null(check$platform)) df <- df[df$platform == check$platform, , drop = FALSE]
  for (col in check$require) df <- df[!is.na(df[[col]]), , drop = FALSE]
  if (!is.null(check$dimension_columns)) spec$dim_cols[names(check$dimension_columns)] <- check$dimension_columns
  if (!is.null(check$outcome_columns)) spec$out_cols[names(check$outcome_columns)] <- check$outcome_columns
  list(df = df, spec = spec)
}

run_checks <- function(df, spec, main_effects, alpha = 0.05) {
  rows <- list(); effects <- list()
  changes <- stats::setNames(integer(length(DIMENSIONS)), DIMENSIONS)
  for (check in ROBUSTNESS_CHECKS) {
    cs <- apply_check(df, spec, check)
    fit <- fit_mediation(cs$df, cs$spec)
    effects[[check$name]] <- cbind(check = check$name, fit$effects)
    m <- merge(main_effects[, c("outcome", "dimension", "direct", "p")],
               fit$effects[, c("outcome", "dimension", "direct", "p")],
               by = c("outcome", "dimension"), suffixes = c("_main", "_check"))
    agree <- sum(sign(m$direct_main) == sign(m$direct_check))
    m$sig_change <- (m$p_main < alpha) != (m$p_check < alpha)
    changed <- DIMENSIONS[vapply(DIMENSIONS, function(d) any(m$sig_change[m$dimension == d]), logical(1))]
    changes[changed] <- changes[changed] + 1L
    rows[[check$name]] <- data.frame(
      Check = check$label, n = fit$n, Destinations = fit$n_groups,
      `Sign agreement` = sprintf("%d/%d", agree, nrow(m)),
      `Significance changes` = if (length(changed)) paste(changed, collapse = ", ") else "none",
      check.names = FALSE
    )
  }
  list(summary = do.call(rbind, rows),
       per_dim = data.frame(dimension = DIMENSIONS, checks_with_change = unname(changes),
                            of = length(ROBUSTNESS_CHECKS)),
       effects = do.call(rbind, effects))
}
