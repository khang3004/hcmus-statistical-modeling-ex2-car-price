# Run from the project root after 00_preprocess.py.
# Only this stage sees all candidate CV results; the holdout is reserved for 02.
source("R/data.R")
source("R/preprocessing.R")
source("R/models.R")

dir.create("results", showWarnings = FALSE)
dir.create("figures", showWarnings = FALSE)

data <- read_car_data()
groups <- predictor_groups(data)
partition <- split_holdout(data, groups)
training <- data[partition$training, , drop = FALSE]
training_groups <- groups[partition$training]
folds <- make_group_folds(training$price, training_groups)
configs <- preprocessing_grid()

# The assignment data is ordered by the original numeric car_ID. Retain an
# auditable source-row index, never a feature, to identify cases in the report.
source_rows <- read.csv("data/Car_Price.xls", check.names = FALSE)$car_ID
stopifnot(length(source_rows) == nrow(data), !anyDuplicated(source_rows))
write_table(data.frame(car_ID = source_rows, predictor_group = groups,
                       partition = ifelse(seq_len(nrow(data)) %in% partition$training,
                                          "training", "validation")), "split_manifest.csv")
write_table(numeric_summary(training), "eda_numeric.csv")
write_table(category_summary(training), "eda_categories.csv")
write_table(data.frame(variable = names(data), missing = colSums(is.na(data))), "data_quality.csv")
write_table(configs, "preprocessing_grid.csv")
write_table(do.call(rbind, lapply(folds, function(fold) {
  data.frame(repeat_id = fold$repeat_id, fold = fold$fold,
             car_ID = source_rows[partition$training[fold$assessment]],
             predictor_group = training_groups[fold$assessment])
})), "cv_fold_manifest.csv")
cat(sprintf("Group-aware partition: %d training, %d validation. %d distinct predictor groups.\n",
            length(partition$training), length(partition$validation), length(unique(groups))))

scores <- run_cross_validation(training, folds, configs)
cv <- summarize_cv(scores, length(folds))
write_table(scores, "cv_fold_scores.csv")
write_table(cv, "cv_candidates.csv")

# Freeze an interpretable model and the best predictive candidate before opening holdout.
primary <- choose_ols(cv)
champions <- do.call(rbind, lapply(unique(cv$family), function(family) cv[cv$family == family, ][1L, ]))
challenger <- cv[cv$family %in% c("Elastic net", "Random forest"), ][1L, ]
predictive <- cv[1L, ]
brand_free <- cv[cv$family %in% c("Selected OLS", "Elastic net", "Random forest") &
                   grepl("^none_", cv$config_id), ][1L, ]
selected <- rbind(cbind(role = "Primary explanatory OLS", primary),
                  cbind(role = "Predictive CV champion", predictive),
                  cbind(role = "Best regularized/nonlinear challenger", challenger),
                  cbind(role = "Brand-free transfer challenger", brand_free))
write_table(champions, "cv_family_champions.csv")
write_table(selected, "frozen_models.csv")

# Record the evidence and source fingerprints needed by the evaluation stage.
inputs <- c("data/Car_Price.xls", "data/data_clean.csv", "00_preprocess.py", "R/data.R",
            "R/preprocessing.R", "R/models.R", "01_model_selection.R")
saveRDS(list(partition = partition, groups = groups, source_rows = source_rows,
             folds = folds, configs = configs, cv = cv, primary = primary,
             predictive = predictive, challenger = challenger, brand_free = brand_free,
             champions = champions, fingerprints = tools::md5sum(inputs)),
        "results/model_selection.rds")
print(selected[, c("role", "family", "config_id", "response", "criterion", "cv_rmse", "cv_mae")],
      row.names = FALSE)
