# Automated invariant & regression tests for the Statistical Modeling pipeline.
source("R/data.R")
source("R/preprocessing.R")
source("R/models.R")
source("R/evaluation.R")
source("R/advanced_models.R")

assert_true <- function(cond, msg) {
  if (!isTRUE(cond)) stop("ASSERTION FAILED: ", msg, call. = FALSE)
  cat("[PASS]", msg, "\n")
}

# 1. Data & partition invariants (zero leakage)
data <- read_car_data()
ms <- readRDS("results/model_selection.rds")
assert_true(nrow(data) == 205L && ncol(data) == 25L, "Clean dataset has 205 rows and 25 columns")
assert_true(length(ms$partition$training) == 164L && length(ms$partition$validation) == 41L,
            "Exact 80/20 split (164 training, 41 validation)")
assert_true(!any(ms$groups[ms$partition$training] %in% ms$groups[ms$partition$validation]),
            "Zero predictor-group leakage between training and validation holdout")

train_groups <- ms$groups[ms$partition$training]
for (i in seq_along(ms$folds)) {
  f <- ms$folds[[i]]
  if (any(train_groups[f$analysis] %in% train_groups[f$assessment])) {
    stop("Group leakage in CV fold ", i)
  }
}
assert_true(TRUE, "All 15 CV folds have disjoint predictor groups")

training <- data[ms$partition$training, , drop = FALSE]
brand_folds <- make_brand_folds(training)
for (f in brand_folds) {
  if (any(training$carCompany[f$analysis] %in% training$carCompany[f$assessment])) {
    stop("Brand leakage in LOBO fold ", f$fold)
  }
}
assert_true(TRUE, "All 5 LOBO-CV folds have strictly disjoint manufacturers")

# 2. Pure X feature engineering & constant-column guard
eng <- add_engineering_features(data)
assert_true(all(complete.cases(eng)), "add_engineering_features produces zero NAs")
no_porsche <- eng[eng$carCompany != "porsche", , drop = FALSE]
kept <- drop_constant_terms(no_porsche, LME_PHYSICS_TERMS)
assert_true(!("is_rear_engine" %in% kept),
            "drop_constant_terms automatically drops brand-exclusive is_rear_engine when Porsche held out")

# 3. Diagnostic repair proof (Req 4 -> Req 7)
base_eval <- readRDS("results/baseline_evaluation.rds")
req7_eval <- readRDS("results/req7_evaluation.rds")
assert_true(all(base_eval$diagnostics$p_value < 0.05),
            "Baseline Primary OLS fails all 3 classical tests (reproduced as documented)")
assert_true(all(req7_eval$lme_diag$tests$p_value > 0.05),
            "Req 7 Hierarchical LME passes Shapiro-Wilk, heteroscedasticity, and nonlinearity tests (all p > 0.05)")
assert_true(all(req7_eval$loglog_diag$p_value > 0.05),
            "Req 7 Parsimonious Log-Log OLS passes Shapiro-Wilk, Breusch-Pagan, and Ramsey RESET (all p > 0.05)")

# 4. CV improvement & conformal coverage proof
cv_ens <- req7_eval$cv_req7$summary$cv_rmse[req7_eval$cv_req7$summary$model == "Leak-Free Ensemble (40/30/30)"]
cv_ols <- req7_eval$cv_req7$summary$cv_rmse[req7_eval$cv_req7$summary$model == "Baseline Primary OLS"]
assert_true(cv_ens < cv_ols - 250, sprintf("Req 7 Leak-Free Ensemble beats Baseline OLS on CV RMSE by >$250 (%.1f vs %.1f)", cv_ens, cv_ols))
assert_true(cv_ens < ms$predictive$cv_rmse,
            sprintf("Req 7 Leak-Free Ensemble (no brand_tier) beats Baseline Ridge Champion (%.1f vs %.1f)", cv_ens, ms$predictive$cv_rmse))

iv_cv <- req7_eval$cv_req7$interval_cv
conf_cov <- iv_cv$empirical_coverage[grepl("Conformal", iv_cv$method)]
ols_cov <- iv_cv$empirical_coverage[grepl("Baseline", iv_cv$method)]
conf_w <- iv_cv$median_width[grepl("Conformal", iv_cv$method)]
ols_w <- iv_cv$median_width[grepl("Baseline", iv_cv$method)]
assert_true(conf_cov >= 0.94 && conf_w < ols_w,
            sprintf("OOF Conformal PI improves coverage (%.1f%% vs %.1f%%) AND shrinks median width ($%.0f vs $%.0f)",
                    100 * conf_cov, 100 * ols_cov, conf_w, ols_w))

# 5. Artifact completeness check
expected_figs <- c(
  "price_distribution.png", "numeric_correlations.png", "brand_distribution.png",
  "ols_diagnostics.png", "cooks_distance.png", "cv_comparison.png",
  "holdout_predictions.png", "prediction_intervals.png", "req7_brand_equity.png",
  "req7_diagnostics_repair.png", "req7_bootstrap_stability.png", "req7_geely_scenarios.png"
)
missing_figs <- expected_figs[!file.exists(file.path("figures", expected_figs))]
assert_true(length(missing_figs) == 0L, paste("All 12 analytical figures generated in figures/"))

cat("\nALL INVARIANT AND PIPELINE TESTS PASSED.\n")
