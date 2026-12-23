# Data contracts, predictor-only grouping and reproducible splits.

read_car_data <- function(path = "data/data_clean.csv") {
  data <- read.csv(path, stringsAsFactors = FALSE, check.names = FALSE)
  expected <- c("symboling", "fueltype", "aspiration", "doornumber", "carbody",
                "drivewheel", "enginelocation", "wheelbase", "carlength", "carwidth",
                "carheight", "curbweight", "enginetype", "cylindernumber", "enginesize",
                "fuelsystem", "boreratio", "stroke", "compressionratio", "horsepower",
                "peakrpm", "citympg", "highwaympg", "price", "carCompany")
  stopifnot(identical(names(data), expected), all(complete.cases(data)),
            all(is.finite(data$price)), all(data$price > 0))
  data
}

# Identical retained predictors are grouped even if their prices differ.
predictor_groups <- function(data) {
  x <- data[setdiff(names(data), "price")]
  keys <- do.call(paste, c(lapply(x, as.character), sep = "\r"))
  match(keys, unique(keys))
}

# Outcome strata are used only to construct balanced resampling partitions.
# Group membership itself depends exclusively on X.
group_summary <- function(y, groups, strata = 5L) {
  members <- split(seq_along(groups), groups)
  center <- vapply(members, function(i) median(y[i]), numeric(1))
  data.frame(group = as.integer(names(members)),
             size = lengths(members),
             stratum = pmin(strata, ceiling(strata * rank(center, ties.method = "first") / length(center))))
}

split_holdout <- function(data, groups, seed = 2026L, fraction = 0.2) {
  set.seed(seed)
  summary <- group_summary(data$price, groups)
  strata <- split(summary, summary$stratum)
  desired <- round(nrow(data) * fraction)
  quotas <- vapply(strata, function(s) sum(s$size) * fraction, numeric(1))
  counts <- floor(quotas)
  remainder <- desired - sum(counts)
  if (remainder > 0L) {
    largest <- order(quotas - counts, decreasing = TRUE)[seq_len(remainder)]
    counts[largest] <- counts[largest] + 1L
  }
  validation_groups <- integer()
  for (i in seq_along(strata)) {
    candidates <- strata[[i]][sample.int(nrow(strata[[i]])), ]
    remaining <- counts[i]
    for (j in seq_len(nrow(candidates))) {
      if (remaining == 0L) break
      if (candidates$size[j] <= remaining) {
        validation_groups <- c(validation_groups, candidates$group[j])
        remaining <- remaining - candidates$size[j]
      }
    }
    stopifnot(remaining == 0L)
  }
  validation <- which(groups %in% validation_groups)
  training <- setdiff(seq_len(nrow(data)), validation)
  stopifnot(length(validation) == desired, !any(groups[training] %in% groups[validation]))
  list(training = training, validation = validation)
}

# Five folds repeated three times. Every assessment row occurs once per repeat.
make_group_folds <- function(y, groups, folds = 5L, repeats = 3L, seed = 2027L) {
  summary <- group_summary(y, groups)
  result <- vector("list", folds * repeats)
  set.seed(seed)
  for (r in seq_len(repeats)) {
    assignment <- integer(nrow(summary))
    total_load <- integer(folds)
    for (stratum in sort(unique(summary$stratum))) {
      rows <- which(summary$stratum == stratum)
      rows <- rows[sample.int(length(rows))]
      stratum_load <- integer(folds)
      for (j in rows) {
        candidates <- which(stratum_load == min(stratum_load))
        # Tie-break by total fold size and then randomized order.
        candidates <- candidates[total_load[candidates] == min(total_load[candidates])]
        k <- candidates[sample.int(length(candidates), 1L)]
        assignment[j] <- k
        stratum_load[k] <- stratum_load[k] + summary$size[j]
        total_load[k] <- total_load[k] + summary$size[j]
      }
    }
    for (k in seq_len(folds)) {
      assessment <- which(groups %in% summary$group[assignment == k])
      analysis <- setdiff(seq_along(y), assessment)
      stopifnot(length(assessment) > 0L, !any(groups[analysis] %in% groups[assessment]))
      result[[(r - 1L) * folds + k]] <- list(repeat_id = r, fold = k,
                                            analysis = analysis, assessment = assessment)
    }
  }
  stopifnot(all(table(unlist(lapply(result, `[[`, "assessment"))) == repeats))
  result
}

# A separate stress test holds out entire manufacturers in the training data.
make_brand_folds <- function(data, folds = 5L, seed = 2028L) {
  set.seed(seed)
  counts <- table(data$carCompany)
  brands <- names(counts)[order(-as.integer(counts), runif(length(counts)))]
  loads <- integer(folds)
  assigned <- setNames(integer(length(brands)), brands)
  for (brand in brands) {
    k <- which.min(loads)
    assigned[brand] <- k
    loads[k] <- loads[k] + counts[brand]
  }
  lapply(seq_len(folds), function(k) {
    assessment <- which(assigned[data$carCompany] == k)
    list(repeat_id = 1L, fold = k, analysis = setdiff(seq_len(nrow(data)), assessment),
         assessment = assessment)
  })
}

write_table <- function(x, filename, directory = "results") {
  write.csv(x, file.path(directory, filename), row.names = FALSE, na = "")
}

numeric_summary <- function(data) {
  columns <- names(data)[vapply(data, is.numeric, logical(1))]
  do.call(rbind, lapply(columns, function(col) {
    x <- data[[col]]
    data.frame(variable = col, n = length(x), mean = mean(x), sd = sd(x),
               min = min(x), q1 = unname(quantile(x, .25)), median = median(x),
               q3 = unname(quantile(x, .75)), max = max(x))
  }))
}

category_summary <- function(data) {
  columns <- c("symboling", "carCompany", "fueltype", "aspiration", "doornumber", "carbody",
               "drivewheel", "enginelocation", "enginetype", "cylindernumber", "fuelsystem")
  do.call(rbind, lapply(columns, function(col) {
    by_level <- split(data$price, data[[col]])
    data.frame(variable = col, level = names(by_level), n = lengths(by_level),
               mean_price = vapply(by_level, mean, numeric(1)),
               median_price = vapply(by_level, median, numeric(1)), row.names = NULL)
  }))
}
