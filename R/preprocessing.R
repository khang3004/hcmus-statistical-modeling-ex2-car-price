# Fold-local categorical encoders. Domain hypotheses are configuration values;
# category frequencies, factor levels and fallback values are learned in analysis data.

brand_tier <- function(brand) {
  luxury <- c("bmw", "buick", "jaguar", "porsche")
  midrange <- c("audi", "alfa-romeo", "mercury", "peugeot", "saab", "volvo")
  budget <- c("chevrolet", "dodge", "honda", "isuzu", "mazda", "mitsubishi", "nissan",
              "plymouth", "renault", "subaru", "toyota", "volkswagen")
  tiers <- setNames(rep(c("luxury", "midrange", "budget"),
                        c(length(luxury), length(midrange), length(budget))),
                    c(luxury, midrange, budget))
  value <- unname(tiers[brand])
  value[is.na(value)] <- "unknown_brand"
  value
}

feature_frame <- function(data, config) {
  x <- data[setdiff(names(data), "price")]
  if (config$brand == "tier") x$brand_tier <- brand_tier(x$carCompany)
  if (config$brand != "company") x$carCompany <- NULL
  nominal <- c("symboling", "fueltype", "aspiration", "carbody", "drivewheel",
               "enginelocation", "enginetype", "fuelsystem", "carCompany", "brand_tier")
  if (config$cylinder == "factor") nominal <- c(nominal, "cylindernumber")
  for (col in intersect(nominal, names(x))) x[[col]] <- as.character(x[[col]])
  x
}

fit_category <- function(values, min_count) {
  counts <- sort(table(values), decreasing = TRUE)
  known <- names(counts)
  rare <- names(counts)[counts < min_count]
  retained <- setdiff(known, rare)
  # A new level uses an observed pooled category, or the most frequent training
  # category when no pool exists. The latter is an explicit prediction assumption.
  mapped <- ifelse(values %in% rare, "__other__", values)
  mapped_counts <- sort(table(mapped), decreasing = TRUE)
  fallback <- if (length(rare)) "__other__" else names(mapped_counts)[1L]
  list(known = known, rare = rare, retained = retained, levels = names(mapped_counts),
       fallback = fallback, counts = as.integer(counts))
}

encode_category <- function(values, rule) {
  mapped <- values
  mapped[values %in% rule$rare] <- "__other__"
  novel <- !values %in% rule$known
  mapped[novel] <- rule$fallback
  list(value = factor(mapped, levels = rule$levels), novel = sum(novel))
}

fit_preprocessor <- function(data, config) {
  x <- feature_frame(data, config)
  nominal <- names(x)[vapply(x, is.character, logical(1))]
  rules <- setNames(lapply(nominal, function(col) fit_category(x[[col]], config$min_count)), nominal)
  for (col in nominal) x[[col]] <- encode_category(x[[col]], rules[[col]])$value
  dropped <- names(x)[vapply(x, function(v) length(unique(v)) < 2L, logical(1))]
  list(config = config, rules = rules, predictors = setdiff(names(x), dropped), dropped = dropped)
}

apply_preprocessor <- function(preprocessor, data) {
  x <- feature_frame(data, preprocessor$config)
  novel <- setNames(integer(length(preprocessor$rules)), names(preprocessor$rules))
  for (col in names(preprocessor$rules)) {
    encoded <- encode_category(x[[col]], preprocessor$rules[[col]])
    x[[col]] <- encoded$value
    novel[col] <- encoded$novel
  }
  x <- x[preprocessor$predictors]
  stopifnot(all(complete.cases(x)))
  list(data = x, novel = novel)
}

# Audit material sufficient to apply the exact fitted feature policy later.
preprocessing_rules <- function(preprocessor) {
  do.call(rbind, lapply(names(preprocessor$rules), function(col) {
    rule <- preprocessor$rules[[col]]
    data.frame(variable = col, original = rule$known, count_training = rule$counts,
               encoded = ifelse(rule$known %in% rule$rare, "__other__", rule$known),
               reference = rule$levels[1L], novel_fallback = rule$fallback)
  }))
}

make_design <- function(x_train, x_new) {
  specification <- terms(~ ., data = x_train)
  train <- model.matrix(specification, data = x_train)
  assessment <- model.matrix(specification, data = x_new)
  stopifnot(identical(colnames(train), colnames(assessment)))
  list(train = train, assessment = assessment,
       groups = attr(train, "assign"), terms = attr(specification, "term.labels"))
}

preprocessing_grid <- function() {
  configs <- expand.grid(brand = c("company", "tier", "none"),
                         cylinder = c("numeric", "factor"), min_count = c(1L, 5L, 8L),
                         stringsAsFactors = FALSE)
  configs$config_id <- with(configs, paste(brand, cylinder, min_count, sep = "_"))
  configs
}

# Pure X-only automotive physics & orthogonalized transforms (zero target leakage).
# Orthogonalizes compressionratio within fueltype (diesel ~22 vs gas ~9) to remove
# the ~89 VIF collinearity between fueltype and compressionratio.
add_engineering_features <- function(data) {
  d <- data
  d$log_curbweight <- log(d$curbweight)
  d$log_enginesize <- log(d$enginesize)
  d$log_horsepower <- log(d$horsepower)
  d$log_carwidth <- log(d$carwidth)
  d$log_wheelbase <- log(d$wheelbase)
  d$log_carlength <- log(d$carlength)
  d$log_carheight <- log(d$carheight)
  d$power_to_weight <- d$horsepower / d$curbweight
  d$specific_output <- d$horsepower / d$enginesize
  d$mpg_comb <- 0.55 * d$citympg + 0.45 * d$highwaympg
  d$fuel_gpm <- 100 / d$mpg_comb
  d$log_fuel_gpm <- log(d$fuel_gpm)
  d$is_diesel <- as.numeric(d$fueltype == "diesel")
  d$is_turbo <- as.numeric(d$aspiration == "turbo")
  d$is_rear_engine <- as.numeric(d$enginelocation == "rear")
  d$is_rwd <- as.numeric(d$drivewheel == "rwd")
  d$comp_dev <- d$compressionratio - ifelse(d$fueltype == "diesel", 22, 9)
  d$carbody_s <- factor(ifelse(d$carbody %in% c("convertible", "hardtop"), "sport_top", d$carbody),
                        levels = c("sedan", "hatchback", "wagon", "sport_top"))
  d$cyl_high <- as.numeric(d$cylindernumber >= 6)
  d$is_mpfi <- as.numeric(d$fuelsystem == "mpfi")
  d$is_rotor <- as.numeric(d$enginetype == "rotor")
  d
}

# Drop zero-variance terms per analysis fold (prevents LOBO-CV singularity when
# a brand-exclusive feature like Porsche rear-engine is held out completely).
drop_constant_terms <- function(df, terms_vec) {
  terms_vec[vapply(terms_vec, function(term) length(unique(df[[term]])) >= 2L, logical(1))]
}
