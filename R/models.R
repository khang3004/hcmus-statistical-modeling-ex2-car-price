# Candidate fitting functions. The same estimators serve CV and final refits.

response_values <- function(y, response) if (response == "log") log(y) else y

back_transform <- function(prediction, y, fitted, response) {
  if (response == "raw") return(prediction)
  # Duan's smearing factor is computed solely from the fitting rows.
  smearing <- if (is.matrix(fitted)) colMeans(exp(y - fitted)) else mean(exp(y - fitted))
  if (is.matrix(prediction)) sweep(exp(prediction), 2L, smearing, `*`) else exp(prediction) * smearing
}

metrics <- function(observed, predicted) {
  stopifnot(length(observed) == length(predicted), all(is.finite(predicted)))
  errors <- observed - predicted
  sse <- sum(errors^2)
  data.frame(n = length(observed), sse = sse, sae = sum(abs(errors)),
             sum_y = sum(observed), sum_y2 = sum(observed^2),
             rmse = sqrt(mean(errors^2)), mae = mean(abs(errors)),
             r2 = 1 - sse / sum((observed - mean(observed))^2))
}

# Forward group search: a categorical variable enters as one term, with all its
# contrasts. Singular designs are rejected explicitly instead of trusting aliases.
select_ols_terms <- function(design, y, criterion) {
  penalty <- if (criterion == "BIC") log(length(y)) else 2
  score <- function(columns) {
    fit <- lm.fit(design$train[, columns, drop = FALSE], y)
    if (fit$rank < length(columns) || length(y) - fit$rank < 5L) return(Inf)
    # A leverage of one (e.g., singleton factor levels) makes error diagnostics
    # and HC3 uncertainty unidentifiable for that observation.
    if (any(rowSums(qr.Q(fit$qr)^2) >= 1 - 1e-8)) return(Inf)
    length(y) * log(max(sum(fit$residuals^2) / length(y), .Machine$double.eps)) + penalty * fit$rank
  }
  selected <- integer()
  remaining <- seq_along(design$terms)
  columns <- which(design$groups == 0L)
  current <- score(columns)
  while (length(remaining)) {
    scores <- vapply(remaining, function(term) {
      score(which(design$groups %in% c(0L, selected, term)))
    }, numeric(1))
    best <- which.min(scores)
    if (scores[best] >= current - 1e-8) break
    selected <- c(selected, remaining[best])
    remaining <- remaining[-best]
    current <- scores[best]
  }
  columns <- which(design$groups %in% c(0L, selected))
  fit <- lm.fit(design$train[, columns, drop = FALSE], y)
  stopifnot(fit$rank == length(columns), all(is.finite(fit$coefficients)))
  list(terms = design$terms[selected], columns = columns, fit = fit, criterion = current)
}

fit_selected_ols <- function(design, observed, response, criterion) {
  y <- response_values(observed, response)
  selected <- select_ols_terms(design, y, criterion)
  prediction <- as.vector(design$assessment[, selected$columns, drop = FALSE] %*% selected$fit$coefficients)
  list(prediction = back_transform(prediction, y, selected$fit$fitted.values, response),
       complexity = length(selected$fit$coefficients), selected = selected)
}

# Ratios are scaled to response SD per analysis fold, so raw and log outcomes
# both get a comparable, reproducible penalty grid without looking at assessment y.
penalty_ratios <- function() 10^seq(0.65, -3.5, length.out = 16L)

fit_elastic_path <- function(design, observed, response, alpha, ratios) {
  train <- design$train[, -1L, drop = FALSE]
  assessment <- design$assessment[, -1L, drop = FALSE]
  y <- response_values(observed, response)
  lambda <- sd(y) * ratios
  fit <- glmnet::glmnet(train, y, alpha = alpha, lambda = lambda,
                        standardize = TRUE, intercept = TRUE, family = "gaussian")
  fitted <- as.matrix(predict(fit, newx = train, s = lambda))
  prediction <- as.matrix(predict(fit, newx = assessment, s = lambda))
  coefficients <- as.matrix(coef(fit, s = lambda))
  list(prediction = back_transform(prediction, y, fitted, response),
       complexity = colSums(abs(coefficients) > 1e-9), fit = fit, lambda = lambda)
}

fit_forest <- function(design, y, mtry_fraction, nodesize, seed, ntree = 300L) {
  train <- design$train[, -1L, drop = FALSE]
  assessment <- design$assessment[, -1L, drop = FALSE]
  set.seed(seed)
  fit <- randomForest::randomForest(x = train, y = y,
                                    mtry = max(1L, floor(ncol(train) * mtry_fraction)),
                                    nodesize = nodesize, ntree = ntree, importance = TRUE)
  list(prediction = as.numeric(predict(fit, newdata = assessment)),
       complexity = ncol(train), fit = fit)
}

candidate_spec <- function(family, config_id = "baseline", response = "raw",
                           criterion = "", alpha = NA_real_, ratio = NA_real_,
                           mtry_fraction = NA_real_, nodesize = NA_integer_) {
  id <- paste(family, config_id, response, criterion,
              ifelse(is.na(alpha), "", format(alpha, trim = TRUE)),
              ifelse(is.na(ratio), "", format(ratio, digits = 12, trim = TRUE)),
              ifelse(is.na(mtry_fraction), "", format(mtry_fraction, trim = TRUE)),
              ifelse(is.na(nodesize), "", nodesize), sep = "|")
  data.frame(candidate_id = id, family = family, config_id = config_id, response = response,
             criterion = criterion, alpha = alpha, ratio = ratio,
             mtry_fraction = mtry_fraction, nodesize = nodesize, stringsAsFactors = FALSE)
}

score_candidate <- function(spec, observed, prediction, complexity, fold) {
  cbind(spec, repeat_id = fold$repeat_id, fold = fold$fold,
        complexity = complexity, metrics(observed, prediction))
}

# Every candidate sees identical group-aware assessment folds. No holdout data
# enters preprocessing, feature selection, tuning or these model comparisons.
run_cross_validation <- function(training, folds, configs) {
  output <- vector("list", length(folds) * (nrow(configs) + 1L))
  index <- 0L
  for (fold_index in seq_along(folds)) {
    fold <- folds[[fold_index]]
    analysis <- training[fold$analysis, , drop = FALSE]
    assessment <- training[fold$assessment, , drop = FALSE]
    y <- analysis$price
    actual <- assessment$price
    baseline <- score_candidate(candidate_spec("Mean"), actual, rep(mean(y), length(actual)), 1L, fold)
    simple <- lm(price ~ enginesize, data = analysis)
    index <- index + 1L
    output[[index]] <- rbind(baseline, score_candidate(candidate_spec("Engine-size OLS"), actual,
                                                       predict(simple, newdata = assessment), 2L, fold))
    for (config_index in seq_len(nrow(configs))) {
      config <- configs[config_index, ]
      prep <- fit_preprocessor(analysis, config)
      x <- apply_preprocessor(prep, analysis)$data
      x_assessment <- apply_preprocessor(prep, assessment)$data
      design <- make_design(x, x_assessment)
      scores <- list()
      for (response in c("raw", "log")) {
        for (criterion in c("BIC", "AIC")) {
          result <- fit_selected_ols(design, y, response, criterion)
          spec <- candidate_spec("Selected OLS", config$config_id, response, criterion)
          scores[[length(scores) + 1L]] <- score_candidate(spec, actual, result$prediction,
                                                           result$complexity, fold)
        }
        for (alpha in c(0, .5, 1)) {
          ratios <- penalty_ratios()
          result <- fit_elastic_path(design, y, response, alpha, ratios)
          path_scores <- lapply(seq_along(ratios), function(j) {
            spec <- candidate_spec("Elastic net", config$config_id, response, alpha = alpha,
                                   ratio = ratios[j])
            score_candidate(spec, actual, result$prediction[, j], result$complexity[j], fold)
          })
          scores[[length(scores) + 1L]] <- do.call(rbind, path_scores)
        }
      }
      # Forests are compared for all three brand policies and both cylinder
      # representations, with a fixed moderate rare-level pooling threshold.
      if (config$min_count == 5L) {
        for (mtry_fraction in c(.25, .5, .85)) {
          for (nodesize in c(3L, 8L)) {
            result <- fit_forest(design, y, mtry_fraction, nodesize,
                                 seed = 5000L + 100L * fold_index + config_index)
            spec <- candidate_spec("Random forest", config$config_id, mtry_fraction = mtry_fraction,
                                   nodesize = nodesize)
            scores[[length(scores) + 1L]] <- score_candidate(spec, actual, result$prediction,
                                                             result$complexity, fold)
          }
        }
      }
      index <- index + 1L
      output[[index]] <- do.call(rbind, scores)
    }
    cat(sprintf("CV repeat %d/%d, fold %d/%d complete\n", fold$repeat_id,
                max(vapply(folds, `[[`, integer(1), "repeat_id")), fold$fold,
                max(vapply(folds, `[[`, integer(1), "fold"))))
  }
  folds_table <- do.call(rbind, output)
  rownames(folds_table) <- NULL
  folds_table
}

summarize_cv <- function(scores, expected_folds) {
  by_candidate <- split(scores, scores$candidate_id)
  result <- do.call(rbind, lapply(by_candidate, function(rows) {
    stopifnot(nrow(rows) == expected_folds, all(is.finite(rows$rmse)))
    first <- rows[1L, names(candidate_spec("sample")), drop = FALSE]
    repeat_rmse <- vapply(split(rows, rows$repeat_id), function(r) sqrt(sum(r$sse) / sum(r$n)), numeric(1))
    n <- sum(rows$n)
    cbind(first, cv_rmse = sqrt(sum(rows$sse) / n), cv_mae = sum(rows$sae) / n,
          cv_r2 = 1 - sum(rows$sse) / (sum(rows$sum_y2) - sum(rows$sum_y)^2 / n),
          repeat_rmse_sd = sd(repeat_rmse), median_complexity = median(rows$complexity),
          assessment_count = n, folds = nrow(rows))
  }))
  rownames(result) <- NULL
  result[order(result$cv_rmse, result$cv_mae), ]
}

choose_ols <- function(cv) {
  ols <- cv[cv$family == "Selected OLS", ]
  # A prespecified 2% practical RMSE tolerance favours a smaller explanatory OLS.
  eligible <- ols[ols$cv_rmse <= 1.02 * min(ols$cv_rmse), ]
  eligible[order(eligible$median_complexity, eligible$cv_rmse, eligible$cv_mae), ][1L, ]
}

# Final refit is driven exclusively by a frozen specification selected in CV.
fit_frozen_candidate <- function(spec, training, assessment, configs, seed = 2029L) {
  if (spec$family == "Mean") return(list(prediction = rep(mean(training$price), nrow(assessment))))
  if (spec$family == "Engine-size OLS") {
    model <- lm(price ~ enginesize, data = training)
    return(list(prediction = as.numeric(predict(model, newdata = assessment)), model = model))
  }
  config <- configs[match(spec$config_id, configs$config_id), , drop = FALSE]
  prep <- fit_preprocessor(training, config)
  x_train <- apply_preprocessor(prep, training)$data
  new <- apply_preprocessor(prep, assessment)
  design <- make_design(x_train, new$data)
  y <- training$price
  if (spec$family == "Selected OLS") {
    result <- fit_selected_ols(design, y, spec$response, spec$criterion)
    selected <- result$selected$terms
    response_formula <- if (spec$response == "log") "log(price)" else "price"
    formula <- if (length(selected)) reformulate(selected, response = response_formula) else
      as.formula(paste(response_formula, "~ 1"))
    model <- lm(formula, data = cbind(x_train, price = y), x = TRUE, y = TRUE, singular.ok = FALSE)
    smear <- if (spec$response == "log") mean(exp(residuals(model))) else 1
    fitted_scale <- as.numeric(predict(model, newdata = new$data))
    pred <- if (spec$response == "log") exp(fitted_scale) * smear else fitted_scale
    stopifnot(isTRUE(all.equal(pred, result$prediction, tolerance = 1e-7, check.attributes = FALSE)))
    interval <- predict(model, newdata = new$data, interval = "prediction", level = .95)
    if (spec$response == "log") interval <- exp(interval)
    return(list(prediction = pred, model = model, preprocessor = prep, novel = new$novel,
                train_x = x_train, assessment_x = new$data, selected = selected, smearing = smear,
                interval = interval[, c("lwr", "upr"), drop = FALSE], spec = spec))
  }
  if (spec$family == "Elastic net") {
    # Fit the same entire path as in CV, then predict at the frozen grid point.
    ratios <- penalty_ratios()
    result <- fit_elastic_path(design, y, spec$response, spec$alpha, ratios)
    j <- which.min(abs(log(ratios) - log(spec$ratio)))
    stopifnot(abs(log(ratios[j]) - log(spec$ratio)) < 1e-7)
    return(list(prediction = result$prediction[, j], model = result$fit, preprocessor = prep,
                novel = new$novel, lambda = result$lambda[j], spec = spec))
  }
  if (spec$family == "Random forest") {
    result <- fit_forest(design, y, spec$mtry_fraction, spec$nodesize, seed)
    return(list(prediction = result$prediction, model = result$fit, preprocessor = prep,
                novel = new$novel, spec = spec))
  }
  stop("Unknown model family: ", spec$family)
}
