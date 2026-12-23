# Stage 3: Requirement 7 Senior DS improvements, rigorous verification & Geely-Auto simulator.
# Run from the project root after 02_evaluate_baseline.R.
source("R/data.R")
source("R/preprocessing.R")
source("R/models.R")
source("R/evaluation.R")
source("R/advanced_models.R")
source("R/plots.R")

dir.create("results", showWarnings = FALSE)
dir.create("figures", showWarnings = FALSE)

ms <- readRDS("results/model_selection.rds")
base_eval <- readRDS("results/baseline_evaluation.rds")
data <- read_car_data()
training <- data[ms$partition$training, , drop = FALSE]
validation <- data[ms$partition$validation, , drop = FALSE]
train_groups <- ms$groups[ms$partition$training]
val_groups <- ms$groups[ms$partition$validation]

# 1. Prove empirical irreducible aleatoric noise floor from identical-X pairs
floor_all <- aleatoric_noise_floor(data, ms$groups)
floor_train <- aleatoric_noise_floor(training, train_groups)
write_table(floor_all$pairs, "req7_noise_floor_pairs.csv")
cat(sprintf("Irreducible duplicate-X noise floor (training %d pairs): RMSE = $%.1f, log-SD = %.4f (~%.1f%%)\n",
            floor_train$n_groups, floor_train$within_rmse, floor_train$within_log_sd, floor_train$within_rel_pct))

# 2. Strictly training-only 5x3 Group-Aware CV + OOF Conformal Calibration
cat("Running Requirement 7 5x3 group-aware CV (15 folds)...\n")
cv_req7 <- evaluate_req7_cv(training, ms$folds, ms$primary, ms$configs)
write_table(cv_req7$summary, "req7_cv_summary.csv")
write_table(cv_req7$interval_cv, "req7_interval_cv.csv")

# 3. Leave-One-Brand-Out CV (Geely-Auto cold-start benchmark)
cat("Running Requirement 7 Leave-One-Brand-Out CV (5 brand folds)...\n")
brand_folds <- make_brand_folds(training)
lobo_req7 <- evaluate_req7_lobo(training, brand_folds)
write_table(lobo_req7, "req7_lobo_summary.csv")

# 4. Cluster-Bootstrap Stability Selection (200 resamples on training)
cat("Running 200-draw cluster-bootstrap stability selection on Hierarchical LME...\n")
stab <- run_bootstrap_stability(training, train_groups, draws = 200L, seed = 2035L)
write_table(stab$table, "req7_bootstrap_stability.csv")

# 5. Fit final Req 7 bundle on full training & inspect training diagnostics
final_bundle <- fit_req7_final(training, q95_log = cv_req7$q95_log, weights = cv_req7$weights)
lme_diag <- lme_diagnostics(final_bundle$lme, training)
loglog_diag <- diagnostic_tests(final_bundle$loglog_ols$fit)
loglog_gvif <- term_gvif(final_bundle$loglog_ols$fit)

write_table(lme_diag$summary, "req7_lme_variance.csv")
write_table(lme_diag$tests, "req7_lme_diagnostics.csv")
write_table(lme_diag$brand_equity, "req7_brand_equity.csv")
write_table(loglog_diag, "req7_loglog_ols_diagnostics.csv")
write_table(loglog_gvif, "req7_loglog_ols_gvif.csv")

# 6. Open locked 41-car validation holdout ONCE for all Req 7 frozen models
val_out <- predict_req7_final(final_bundle, validation)

all_val_preds <- c(
  val_out$predictions,
  base_eval$predictions[1:4]
)
holdout_all <- evaluate_holdout_table(validation$price, all_val_preds, val_groups)
holdout_all <- holdout_all[order(holdout_all$rmse), ]
rownames(holdout_all) <- NULL
write_table(holdout_all, "req7_holdout_metrics.csv")

paired_vs_ols <- paired_rmse_interval(
  validation$price,
  base_eval$primary_fit$prediction,
  val_out$predictions[["Leak-Free Ensemble (40/30/30)"]],
  val_groups, seed = 2041L
)
paired_vs_ridge <- paired_rmse_interval(
  validation$price,
  base_eval$predictive_fit$prediction,
  val_out$predictions[["Leak-Free Ensemble (40/30/30)"]],
  val_groups, seed = 2042L
)
paired_all <- rbind(
  cbind(comparison = "Req7 Leak-Free Ensemble minus Baseline Primary OLS", paired_vs_ols),
  cbind(comparison = "Req7 Leak-Free Ensemble minus Baseline Ridge Champion", paired_vs_ridge)
)
write_table(paired_all, "req7_paired_comparison.csv")

# Holdout 95% Prediction Interval coverage comparison (OLS vs Conformal)
iv_holdout <- evaluate_interval_coverage(validation$price, list(
  "Baseline Raw OLS 95% PI (parametric)" = base_eval$primary_fit$interval,
  "Req 7 Ensemble 95% Log-Conformal PI (OOF)" = val_out$conformal_interval
))
write_table(iv_holdout, "req7_interval_holdout.csv")

# Segment error breakdown on holdout (Baseline vs Req 7 Ensemble vs LME)
seg_req7 <- holdout_price_segments(training, validation, list(
  "Baseline Primary OLS" = base_eval$primary_fit$prediction,
  "Baseline Ridge Champion" = base_eval$predictive_fit$prediction,
  "Req 7 Hierarchical LME" = val_out$predictions[["Hierarchical LME (1|brand)"]],
  "Req 7 Leak-Free Ensemble" = val_out$predictions[["Leak-Free Ensemble (40/30/30)"]]
))
write_table(seg_req7, "req7_holdout_segments.csv")

# Detailed per-car validation error table for audit & case inspection
val_cases <- data.frame(
  car_ID = ms$source_rows[ms$partition$validation],
  carCompany = validation$carCompany,
  carbody = validation$carbody,
  curbweight = validation$curbweight,
  enginesize = validation$enginesize,
  actual_price = validation$price,
  pred_baseline_ols = round(base_eval$primary_fit$prediction, 1),
  pred_baseline_ridge = round(base_eval$predictive_fit$prediction, 1),
  pred_req7_lme = round(val_out$predictions[["Hierarchical LME (1|brand)"]], 1),
  pred_req7_ensemble = round(val_out$predictions[["Leak-Free Ensemble (40/30/30)"]], 1),
  conf_lwr = round(val_out$conformal_interval[, 1L], 1),
  conf_upr = round(val_out$conformal_interval[, 2L], 1),
  covered_conf = validation$price >= val_out$conformal_interval[, 1L] &
    validation$price <= val_out$conformal_interval[, 2L],
  abs_err_ols = round(abs(validation$price - base_eval$primary_fit$prediction), 1),
  abs_err_ens = round(abs(validation$price - val_out$predictions[["Leak-Free Ensemble (40/30/30)"]]), 1),
  stringsAsFactors = FALSE
)
write_table(val_cases, "req7_validation_cases.csv")

# 7. Geely-Auto US entry counterfactual pricing simulator
geely <- simulate_geely_scenarios(final_bundle, training)
write_table(geely$scenarios, "req7_geely_scenarios.csv")

# 8. Generate all remaining editorial figures
cv_plot_df <- rbind(
  data.frame(model = "Req 7: Leak-Free Ensemble (40/30/30)",
             cv_rmse = cv_req7$summary$cv_rmse[cv_req7$summary$model == "Leak-Free Ensemble (40/30/30)"],
             highlight = TRUE),
  data.frame(model = "Baseline: Ridge + brand_tier (CV champ)",
             cv_rmse = ms$predictive$cv_rmse, highlight = FALSE),
  data.frame(model = "Req 7: Hierarchical LME (1|brand)",
             cv_rmse = cv_req7$summary$cv_rmse[cv_req7$summary$model == "Hierarchical LME (1|brand)"],
             highlight = TRUE),
  data.frame(model = "Baseline: RF + brand_tier",
             cv_rmse = ms$champions$cv_rmse[ms$champions$family == "Random forest"][1L], highlight = FALSE),
  data.frame(model = "Req 7: Hierarchical GAM-Gamma (re)",
             cv_rmse = cv_req7$summary$cv_rmse[cv_req7$summary$model == "Hierarchical GAM-Gamma (re)"],
             highlight = TRUE),
  data.frame(model = "Baseline: Brand-Free RF",
             cv_rmse = ms$brand_free$cv_rmse, highlight = FALSE),
  data.frame(model = "Baseline: Primary OLS (AIC, raw)",
             cv_rmse = ms$primary$cv_rmse, highlight = FALSE),
  data.frame(model = "Baseline: Engine-size OLS",
             cv_rmse = ms$champions$cv_rmse[ms$champions$family == "Engine-size OLS"][1L], highlight = FALSE)
)
plot_model_comparison(cv_plot_df, noise_floor = floor_train$within_rmse)

plot_holdout(
  validation$price,
  list(
    "Baseline Primary OLS" = base_eval$primary_fit$prediction,
    "Baseline Ridge Champion" = base_eval$predictive_fit$prediction,
    "Req 7 Leak-Free Ensemble" = val_out$predictions[["Leak-Free Ensemble (40/30/30)"]]
  ),
  c("Baseline Primary OLS", "Baseline Ridge Champion", "Req 7 Leak-Free Ensemble")
)
plot_intervals_comparison(
  validation$price,
  base_eval$primary_fit$prediction, base_eval$primary_fit$interval,
  val_out$predictions[["Leak-Free Ensemble (40/30/30)"]], val_out$conformal_interval
)
plot_brand_equity(lme_diag$brand_equity)
plot_diagnostics_repair(base_eval$primary_fit$model, final_bundle$lme,
                        base_eval$diagnostics, lme_diag)
plot_bootstrap_stability(stab$table)
plot_geely_scenarios(geely$scenarios)

saveRDS(list(
  floor_all = floor_all,
  floor_train = floor_train,
  cv_req7 = cv_req7,
  lobo_req7 = lobo_req7,
  stability = stab,
  lme_diag = lme_diag,
  loglog_diag = loglog_diag,
  loglog_gvif = loglog_gvif,
  holdout_all = holdout_all,
  paired = paired_all,
  interval_holdout = iv_holdout,
  segments = seg_req7,
  val_cases = val_cases,
  geely = geely
), "results/req7_evaluation.rds")

cat("\n=== STAGE 3: REQ 7 vs BASELINE ON 5x3 CV (164 training, 492 OOF) ===\n")
print(cv_req7$summary[, c("model", "cv_rmse", "cv_mae", "cv_r2", "cv_rmsle")], row.names = FALSE)
cat("\n=== STAGE 3: LOCKED VALIDATION HOLDOUT (n = 41) ===\n")
print(holdout_all[, c("model", "rmse", "mae", "r2", "rmsle")], row.names = FALSE)
cat("\n=== STAGE 3: 95% PREDICTION INTERVALS (HOLDOUT, n = 41) ===\n")
print(iv_holdout, row.names = FALSE)
cat("\n=== STAGE 3: GEELY-AUTO COUNTERFACTUAL PRICING MATRIX ===\n")
print(geely$scenarios[, c("archetype", "price_value_brand", "price_neutral_brand", "price_premium_brand", "rf_brand_free_check")], row.names = FALSE)
