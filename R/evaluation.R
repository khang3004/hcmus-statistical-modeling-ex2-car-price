# Holdout evaluation, statistical diagnostics and inference sensitivity.

metric_interval <- function(actual, predicted, groups, draws = 2000L, seed = 2030L) {
  set.seed(seed)
  members <- split(seq_along(groups), groups)
  boot <- replicate(draws, {
    rows <- unlist(members[sample.int(length(members), length(members), replace = TRUE)], use.names = FALSE)
    measured <- metrics(actual[rows], predicted[rows])
    c(RMSE = measured$rmse, MAE = measured$mae, R2 = measured$r2)
  })
  limits <- t(apply(boot, 1L, quantile, probs = c(.025, .975), na.rm = TRUE))
  data.frame(metric = rownames(limits), lower = limits[, 1L], upper = limits[, 2L], row.names = NULL)
}

paired_rmse_interval <- function(actual, reference, challenger, groups, draws = 2000L, seed = 2031L) {
  set.seed(seed)
  members <- split(seq_along(groups), groups)
  delta <- function(i) sqrt(mean((actual[i] - challenger[i])^2)) - sqrt(mean((actual[i] - reference[i])^2))
  draws_delta <- replicate(draws, {
    rows <- unlist(members[sample.int(length(members), length(members), replace = TRUE)], use.names = FALSE)
    delta(rows)
  })
  data.frame(delta_rmse_challenger_minus_primary = delta(seq_along(actual)),
             lower = unname(quantile(draws_delta, .025)), upper = unname(quantile(draws_delta, .975)))
}

# Log-determinants make group-wise VIFs numerically stable. For a one-df term
# GVIF is ordinary VIF; GVIF^(1/(2*df)) is comparable across factor sizes.
term_gvif <- function(model) {
  assignments <- attr(model.matrix(model), "assign")[-1L]
  if (!length(assignments)) return(data.frame(term = character(), df = integer(), GVIF = numeric(), adjusted_GVIF = numeric()))
  correlation <- cov2cor(vcov(model)[-1L, -1L, drop = FALSE])
  logdet <- function(m) if (nrow(m) == 0L) 0 else as.numeric(determinant(m, logarithm = TRUE)$modulus)
  total <- logdet(correlation)
  labels <- attr(terms(model), "term.labels")
  do.call(rbind, lapply(seq_along(labels), function(i) {
    included <- which(assignments == i)
    excluded <- which(assignments != i)
    log_vif <- logdet(correlation[included, included, drop = FALSE]) +
      logdet(correlation[excluded, excluded, drop = FALSE]) - total
    data.frame(term = labels[i], df = length(included), GVIF = exp(log_vif),
               adjusted_GVIF = exp(log_vif / (2 * length(included))))
  }))
}

coefficient_evidence <- function(primary, brands) {
  model <- primary$model
  classical <- summary(model)$coefficients
  robust <- sandwich::vcovHC(model, type = "HC3")
  hc3 <- lmtest::coeftest(model, vcov. = robust)
  critical <- qt(.975, df.residual(model))
  result <- data.frame(term = rownames(classical), estimate = classical[, 1L],
                       classical_se = classical[, 2L], classical_p = classical[, 4L],
                       hc3_se = hc3[, 2L], hc3_p = hc3[, 4L],
                       hc3_lower = classical[, 1L] - critical * hc3[, 2L],
                       hc3_upper = classical[, 1L] + critical * hc3[, 2L], row.names = NULL)
  if (primary$spec$response == "log") {
    result$effect_percent <- ifelse(result$term == "(Intercept)", NA_real_, 100 * expm1(result$estimate))
    result$effect_pct_lower <- ifelse(result$term == "(Intercept)", NA_real_, 100 * expm1(result$hc3_lower))
    result$effect_pct_upper <- ifelse(result$term == "(Intercept)", NA_real_, 100 * expm1(result$hc3_upper))
  }
  # Manufacturer-clustered SE are a sensitivity check with limited clusters.
  cluster_se <- tryCatch(sqrt(diag(sandwich::vcovCL(model, cluster = brands, type = "HC1", fix = TRUE))),
                         error = function(e) rep(NA_real_, nrow(result)))
  result$brand_cluster_se <- unname(cluster_se)
  result
}

term_evidence <- function(primary) {
  model <- primary$model
  classical <- drop1(model, test = "F")
  labels <- attr(terms(model), "term.labels")
  assignments <- attr(model.matrix(model), "assign")
  robust_cov <- sandwich::vcovHC(model, type = "HC3")
  estimates <- coef(model)
  do.call(rbind, lapply(seq_along(labels), function(i) {
    j <- which(assignments == i)
    b <- estimates[j]
    v <- robust_cov[j, j, drop = FALSE]
    statistic <- tryCatch(as.numeric(crossprod(b, solve(v, b))) / length(j), error = function(e) NA_real_)
    data.frame(term = labels[i], df = length(j), partial_F = classical[labels[i], "F value"],
               partial_F_p = classical[labels[i], "Pr(>F)"], robust_Wald_F = statistic,
               robust_Wald_p = pf(statistic, length(j), df.residual(model), lower.tail = FALSE))
  }))
}

diagnostic_tests <- function(model) {
  evaluate <- function(name, test, null) {
    tryCatch({
      result <- test()
      data.frame(test = name, statistic = unname(result$statistic[1L]), p_value = result$p.value,
                 null = null, note = "")
    }, error = function(e) data.frame(test = name, statistic = NA_real_, p_value = NA_real_,
                                     null = null, note = conditionMessage(e)))
  }
  rbind(evaluate("Shapiro-Wilk", function() shapiro.test(residuals(model)), "Normal residual distribution"),
        evaluate("Breusch-Pagan (studentized)", function() lmtest::bptest(model), "Constant error variance"),
        evaluate("Ramsey RESET", function() lmtest::resettest(model, power = 2:3, type = "fitted"),
                 "No detected omitted nonlinear fitted-value terms"))
}

influence_evidence <- function(model, ids, groups) {
  n <- nobs(model)
  p <- model$rank
  cook <- cooks.distance(model)
  hat <- hatvalues(model)
  student <- rstudent(model)
  data.frame(car_ID = ids, predictor_group = groups, fitted_model_scale = fitted(model),
             residual_model_scale = residuals(model), studentized = student, leverage = hat,
             cooks_distance = cook, large_residual = abs(student) > 3,
             high_leverage = hat > 2 * p / n, high_cook = cook > 4 / n)
}

robust_sensitivity <- function(primary, training, influence) {
  model <- primary$model
  training_frame <- cbind(primary$train_x, price = training$price)
  robust_model <- tryCatch(MASS::rlm(formula(model), data = training_frame, maxit = 100), error = function(e) NULL)
  # Remove only the three highest Cook groups as a sensitivity analysis, retaining
  # all records in the actual primary model and in the frozen holdout evaluation.
  top <- unique(influence$predictor_group[order(influence$cooks_distance, decreasing = TRUE)])[1:3]
  keep <- !influence$predictor_group %in% top
  reduced <- tryCatch(lm(formula(model), data = training_frame[keep, , drop = FALSE], singular.ok = FALSE),
                      error = function(e) NULL)
  original <- coef(model)
  align <- function(m) if (is.null(m)) rep(NA_real_, length(original)) else unname(coef(m)[names(original)])
  data.frame(term = names(original), OLS = unname(original), robust_M = align(robust_model),
             without_top_three_groups = align(reduced), removed_training_rows = sum(!keep),
             row.names = NULL)
}

# Out-of-company stress test uses only original training observations.
brand_stress_test <- function(selected, training, configs) {
  folds <- make_brand_folds(training)
  rows <- list()
  for (i in seq_len(nrow(selected))) {
    spec <- selected[i, , drop = FALSE]
    for (f in folds) {
      analysis <- training[f$analysis, , drop = FALSE]
      assessment <- training[f$assessment, , drop = FALSE]
      stopifnot(!any(analysis$carCompany %in% assessment$carCompany))
      fitted <- fit_frozen_candidate(spec, analysis, assessment, configs, seed = 9000L + f$fold)
      rows[[length(rows) + 1L]] <- cbind(role = spec$role, candidate_id = spec$candidate_id,
                                        fold = f$fold,
                                        held_out_brands = paste(sort(unique(assessment$carCompany)), collapse = ", "),
                                        metrics(assessment$price, fitted$prediction))
    }
  }
  fold_table <- do.call(rbind, rows)
  summary <- do.call(rbind, lapply(split(fold_table, fold_table$role), function(s) {
    n <- sum(s$n)
    data.frame(role = s$role[1L], candidate_id = s$candidate_id[1L], n = n,
               rmse = sqrt(sum(s$sse) / n), mae = sum(s$sae) / n,
               r2 = 1 - sum(s$sse) / (sum(s$sum_y2) - sum(s$sum_y)^2 / n))
  }))
  rownames(summary) <- NULL
  list(folds = fold_table, summary = summary)
}

holdout_price_segments <- function(training, validation, predictions) {
  cuts <- unique(as.numeric(quantile(training$price, c(0, 1/3, 2/3, 1))))
  cuts[c(1L, length(cuts))] <- c(-Inf, Inf)
  segment <- cut(validation$price, cuts, labels = c("Budget price", "Middle price", "High price"), include.lowest = TRUE)
  do.call(rbind, lapply(names(predictions), function(label) {
    pred <- predictions[[label]]
    do.call(rbind, lapply(levels(segment), function(level) {
      idx <- which(segment == level)
      data.frame(model = label, segment = level, n = length(idx),
                 MAE = if (length(idx)) mean(abs(validation$price[idx] - pred[idx])) else NA_real_,
                 bias_predicted_minus_actual = if (length(idx)) mean(pred[idx] - validation$price[idx]) else NA_real_)
    }))
  }))
}

# Unified holdout scoring with cluster-bootstrap 95% CIs and RMSLE.
evaluate_holdout_table <- function(actual, predictions, groups, draws = 2000L, seed = 2030L) {
  do.call(rbind, lapply(seq_along(predictions), function(i) {
    label <- names(predictions)[i]
    pred <- predictions[[i]]
    m <- metrics(actual, pred)
    ci <- metric_interval(actual, pred, groups, draws = draws, seed = seed + i)
    rmsle <- sqrt(mean((log(actual) - log(pmax(pred, 1)))^2))
    data.frame(
      model = label,
      n = m$n,
      rmse = m$rmse,
      rmse_ci_low = ci$lower[ci$metric == "RMSE"],
      rmse_ci_high = ci$upper[ci$metric == "RMSE"],
      mae = m$mae,
      mae_ci_low = ci$lower[ci$metric == "MAE"],
      mae_ci_high = ci$upper[ci$metric == "MAE"],
      r2 = m$r2,
      rmsle = rmsle,
      stringsAsFactors = FALSE
    )
  }))
}

evaluate_interval_coverage <- function(actual, interval_list) {
  do.call(rbind, lapply(names(interval_list), function(nm) {
    iv <- interval_list[[nm]]
    covered <- actual >= iv[, 1L] & actual <= iv[, 2L]
    widths <- iv[, 2L] - iv[, 1L]
    data.frame(
      method = nm,
      n = length(actual),
      covered = sum(covered),
      coverage_pct = 100 * mean(covered),
      median_width = median(widths),
      mean_width = mean(widths),
      stringsAsFactors = FALSE
    )
  }))
}
