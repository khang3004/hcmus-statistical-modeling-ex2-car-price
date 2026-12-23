# Stage 2: Baseline holdout evaluation, OLS diagnostics, and sensitivity analysis (Reqs 1-6).
# Run from the project root after 01_model_selection.R.
source("R/data.R")
source("R/preprocessing.R")
source("R/models.R")
source("R/evaluation.R")
source("R/plots.R")

dir.create("results", showWarnings = FALSE)
dir.create("figures", showWarnings = FALSE)

ms <- readRDS("results/model_selection.rds")
data <- read_car_data()
training <- data[ms$partition$training, , drop = FALSE]
validation <- data[ms$partition$validation, , drop = FALSE]
train_ids <- ms$source_rows[ms$partition$training]
val_ids <- ms$source_rows[ms$partition$validation]
train_groups <- ms$groups[ms$partition$training]
val_groups <- ms$groups[ms$partition$validation]

stopifnot(length(ms$partition$training) == 164L,
          length(ms$partition$validation) == 41L,
          !any(train_groups %in% val_groups))

# 1. Training-only EDA plots (Requirement 1)
plot_training_eda(training)

# 2. Fit frozen baseline models on full training and score ONCE on locked holdout
primary_fit <- fit_frozen_candidate(ms$primary, training, validation, ms$configs)
predictive_fit <- fit_frozen_candidate(ms$predictive, training, validation, ms$configs)
brand_free_fit <- fit_frozen_candidate(ms$brand_free, training, validation, ms$configs)
mean_fit <- fit_frozen_candidate(candidate_spec("Mean"), training, validation, ms$configs)
engine_fit <- fit_frozen_candidate(candidate_spec("Engine-size OLS"), training, validation, ms$configs)

# Also fit best baseline RF (tier_factor_5) for complete family holdout record
rf_champ_spec <- ms$champions[ms$champions$family == "Random forest", , drop = FALSE][1L, ]
rf_champ_fit <- fit_frozen_candidate(rf_champ_spec, training, validation, ms$configs)

predictions <- list(
  "Baseline Primary OLS (tier_factor_8, raw, AIC)" = primary_fit$prediction,
  "Baseline CV Champion (Ridge, tier_factor_8, log)" = predictive_fit$prediction,
  "Baseline RF Champion (tier_factor_5, raw)" = rf_champ_fit$prediction,
  "Baseline Brand-Free RF (none_factor_5, raw)" = brand_free_fit$prediction,
  "Engine-size OLS (simple baseline)" = engine_fit$prediction,
  "Training Mean (null baseline)" = mean_fit$prediction
)

holdout_tbl <- evaluate_holdout_table(validation$price, predictions, val_groups)
paired_tbl <- paired_rmse_interval(validation$price, primary_fit$prediction,
                                   predictive_fit$prediction, val_groups)
segments_tbl <- holdout_price_segments(training, validation, predictions[1:4])

# 3. OLS assumption diagnostics, multicollinearity, inference & influence (Requirement 4 & 6)
diag_tbl <- diagnostic_tests(primary_fit$model)
gvif_tbl <- term_gvif(primary_fit$model)
coef_tbl <- coefficient_evidence(primary_fit, training$carCompany)
term_tbl <- term_evidence(primary_fit)
infl_tbl <- influence_evidence(primary_fit$model, train_ids, train_groups)
infl_tbl$carCompany <- training$carCompany
infl_tbl$price <- training$price
sens_tbl <- robust_sensitivity(primary_fit, training, infl_tbl)
prep_rules_tbl <- preprocessing_rules(primary_fit$preprocessor)

# 4. Out-of-company stress test on training folds (Geely-Auto cold-start baseline check)
stress_specs <- unique(rbind(
  cbind(role = "Baseline Primary OLS", ms$primary),
  cbind(role = "Baseline CV Champion (Ridge)", ms$predictive),
  cbind(role = "Baseline Brand-Free RF", ms$brand_free)
))
brand_stress <- brand_stress_test(stress_specs, training, ms$configs)

# 5. Export auditable tables & baseline diagnostic plots
write_table(holdout_tbl, "baseline_holdout_metrics.csv")
write_table(paired_tbl, "baseline_paired_comparison.csv")
write_table(segments_tbl, "baseline_holdout_segments.csv")
write_table(diag_tbl, "baseline_diagnostics.csv")
write_table(gvif_tbl, "baseline_gvif.csv")
write_table(coef_tbl, "baseline_coefficients.csv")
write_table(term_tbl, "baseline_term_evidence.csv")
write_table(infl_tbl, "baseline_influence.csv")
write_table(sens_tbl, "baseline_robust_sensitivity.csv")
write_table(prep_rules_tbl, "baseline_preprocessing_rules.csv")
write_table(brand_stress$summary, "baseline_brand_stress.csv")
write_table(brand_stress$folds, "baseline_brand_stress_folds.csv")

plot_diagnostics(primary_fit, infl_tbl)

saveRDS(list(
  primary_fit = primary_fit,
  predictive_fit = predictive_fit,
  rf_champ_fit = rf_champ_fit,
  brand_free_fit = brand_free_fit,
  predictions = predictions,
  holdout = holdout_tbl,
  paired = paired_tbl,
  segments = segments_tbl,
  diagnostics = diag_tbl,
  gvif = gvif_tbl,
  coefficients = coef_tbl,
  terms = term_tbl,
  influence = infl_tbl,
  sensitivity = sens_tbl,
  brand_stress = brand_stress
), "results/baseline_evaluation.rds")

cat("\n=== STAGE 2: BASELINE HOLDOUT SUMMARY (n = 41) ===\n")
print(holdout_tbl[, c("model", "rmse", "mae", "r2", "rmsle")], row.names = FALSE)
cat("\n=== BASELINE OLS DIAGNOSTICS (TRAINING, n = 164) ===\n")
print(diag_tbl[, c("test", "statistic", "p_value")], row.names = FALSE)
