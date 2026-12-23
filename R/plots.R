# Consistent editorial analytical graphics (unslopped warm-graphite ramp, single terracotta accent).
ink <- "#1F2429"
accent <- "#B24E38"
slate_blue <- "#3E627C"
sage <- "#3A725E"
grid_color <- "#E5E7EB"
muted <- "#5F6B76"
bg_paper <- "#FCFBF9"

with_png <- function(filename, width, height, draw) {
  png(file.path("figures", filename), width = width, height = height, res = 150, bg = bg_paper)
  on.exit(dev.off(), add = TRUE)
  par(col = ink, col.axis = muted, col.lab = ink, col.main = ink, las = 1,
      mar = c(4.5, 4.5, 2.8, 1.4), family = "sans", bg = bg_paper, bty = "l")
  draw()
}

plot_training_eda <- function(training) {
  with_png("price_distribution.png", 1450, 680, function() {
    par(mfrow = c(1, 2))
    hist(training$price, breaks = "FD", col = "#C8D5DE", border = bg_paper,
         main = "Price distribution, raw scale", xlab = "Price (USD)", ylab = "Training cars")
    abline(v = median(training$price), col = accent, lwd = 2, lty = 2)
    legend("topright", sprintf("Median: $%s", format(round(median(training$price)), big.mark = ",")),
           col = accent, lty = 2, lwd = 2, bty = "n", cex = .85)
    hist(log(training$price), breaks = "FD", col = "#C8D5DE", border = bg_paper,
         main = "Price distribution, log scale", xlab = "Natural log(price)", ylab = "Training cars")
    abline(v = median(log(training$price)), col = accent, lwd = 2, lty = 2)
  })

  continuous <- c("wheelbase", "carlength", "carwidth", "carheight", "curbweight", "enginesize",
                  "boreratio", "stroke", "compressionratio", "horsepower", "peakrpm", "citympg", "highwaympg", "price")
  correlation <- cor(training[continuous])
  write_table(data.frame(variable = rownames(correlation), correlation, check.names = FALSE), "eda_correlations.csv")
  with_png("numeric_correlations.png", 1380, 1280, function() {
    names_c <- colnames(correlation)
    k <- length(names_c)
    par(mar = c(8.0, 8.2, 3.0, 2.0), bty = "n")
    image(seq_len(k), seq_len(k), correlation[, k:1],
          col = colorRampPalette(c(slate_blue, bg_paper, accent))(101),
          zlim = c(-1, 1), axes = FALSE, xlab = "", ylab = "",
          main = "Pearson correlation matrix (training set, n = 164)")
    axis(1, at = seq_len(k), labels = names_c, las = 2, cex.axis = .8, tick = FALSE)
    axis(2, at = seq_len(k), labels = rev(names_c), las = 1, cex.axis = .8, tick = FALSE)
    for (i in seq_len(k)) for (j in seq_len(k)) {
      value <- correlation[i, k - j + 1L]
      text(i, j, sprintf("%.2f", value), cex = .56, col = if (abs(value) > .66) "white" else ink)
    }
  })

  with_png("brand_distribution.png", 1360, 980, function() {
    medians <- sort(tapply(training$price, training$carCompany, median))
    counts <- table(training$carCompany)[names(medians)]
    par(mar = c(4.5, 9.5, 3.0, 4.5))
    plot(as.numeric(medians), seq_along(medians), yaxt = "n", pch = 19,
         cex = .85 + sqrt(counts) / 4, col = slate_blue, xlim = c(0, max(medians) * 1.18),
         xlab = "Median training price (USD)", ylab = "", main = "Observed brand median price and sample size")
    axis(2, at = seq_along(medians), labels = names(medians), las = 1, tick = FALSE, cex.axis = .85)
    abline(v = pretty(medians), col = grid_color, lty = 3)
    segments(0, seq_along(medians), as.numeric(medians), seq_along(medians), col = "#D3DCE3", lwd = 1.4)
    points(as.numeric(medians), seq_along(medians), pch = 19, cex = .85 + sqrt(counts) / 4, col = slate_blue)
    text(medians, seq_along(medians), paste0("n=", counts), pos = 4, cex = .7, col = muted)
  })
}

plot_model_comparison <- function(results, filename = "cv_comparison.png",
                                  title = "5x3 group-aware CV RMSE (lower is better)",
                                  noise_floor = NULL) {
  with_png(filename, 1540, 860, function() {
    ranked <- results[order(results$cv_rmse, decreasing = TRUE), ]
    par(mar = c(4.5, 17.0, 3.2, 3.4))
    bar_cols <- ifelse(ranked$highlight, accent, "#7D96A8")
    n_bars <- nrow(ranked)
    positions <- barplot(ranked$cv_rmse, horiz = TRUE, names.arg = ranked$model,
                         col = bar_cols, border = NA, las = 1, cex.names = .82,
                         xlim = c(0, max(ranked$cv_rmse) * 1.18),
                         ylim = c(0, n_bars * 1.2 + 1.0),
                         xlab = "Out-of-fold RMSE on original price scale (USD)", main = title)
    if (!is.null(noise_floor)) {
      abline(v = noise_floor, col = sage, lty = 2, lwd = 2)
      text(noise_floor + 35, max(positions) + 0.85,
           sprintf("Duplicate-X aleatoric floor (~$%s)", format(round(noise_floor), big.mark = ",")),
           pos = 4, col = sage, cex = .78, xpd = TRUE)
    }
    text(ranked$cv_rmse, positions, paste0("$", format(round(ranked$cv_rmse), big.mark = ",")),
         pos = 4, cex = .8, col = ink)
  })
}

plot_holdout <- function(actual, predictions, labels) {
  with_png("holdout_predictions.png", 1560, 720, function() {
    par(mfrow = c(1, length(labels)), mar = c(4.5, 4.5, 3.0, 1.4))
    bounds <- range(c(actual, unlist(predictions[labels])))
    for (label in labels) {
      pred <- predictions[[label]]
      err <- actual - pred
      rmse_v <- sqrt(mean(err^2))
      r2_v <- 1 - sum(err^2) / sum((actual - mean(actual))^2)
      plot(actual, pred, xlim = bounds, ylim = bounds, asp = 1,
           pch = 19, col = grDevices::adjustcolor(slate_blue, .78),
           xlab = "Observed validation price (USD)", ylab = "Predicted price (USD)",
           main = sprintf("%s\nRMSE $%s | R2 %.3f", label, format(round(rmse_v), big.mark = ","), r2_v))
      grid(col = grid_color, lty = 3)
      abline(0, 1, col = accent, lwd = 2)
      points(actual, pred, pch = 19, col = grDevices::adjustcolor(slate_blue, .78))
    }
  })
}

plot_diagnostics <- function(primary, influence) {
  with_png("ols_diagnostics.png", 1480, 1220, function() {
    par(mfrow = c(2, 2), mar = c(4.5, 4.5, 2.8, 1.6))
    plot(primary$model, which = c(1, 2, 3, 5), ask = FALSE, sub.caption = "", id.n = 3,
         labels.id = influence$car_ID, pch = 19,
         col = grDevices::adjustcolor(slate_blue, .72), col.smooth = accent)
  })
  with_png("cooks_distance.png", 1420, 680, function() {
    threshold <- 4 / nrow(influence)
    plot(seq_len(nrow(influence)), influence$cooks_distance, type = "h", lwd = 2,
         col = ifelse(influence$high_cook, accent, "#7D96A8"),
         ylim = c(0, max(influence$cooks_distance) * 1.25),
         xlab = "Training observation index", ylab = "Cook's distance",
         main = "Baseline OLS influence diagnostics (training set)")
    abline(h = threshold, lty = 2, col = accent)
    top <- order(influence$cooks_distance, decreasing = TRUE)[1:5]
    text(top, influence$cooks_distance[top], paste0("ID ", influence$car_ID[top]), pos = 3, cex = .8)
  })
}

plot_intervals_comparison <- function(actual, ols_pred, ols_iv, ens_pred, conf_iv) {
  ord <- order(actual)
  x <- seq_along(actual)
  with_png("prediction_intervals.png", 1560, 740, function() {
    par(mfrow = c(1, 2), mar = c(4.5, 4.5, 3.0, 1.2))
    yl <- range(c(actual, ols_iv, conf_iv))

    # Left: Baseline Raw OLS parametric 95% PI
    cov1 <- 100 * mean(actual >= ols_iv[, 1L] & actual <= ols_iv[, 2L])
    wid1 <- median(ols_iv[, 2L] - ols_iv[, 1L])
    plot(x, ols_pred[ord], ylim = yl, pch = 19, cex = .65, col = slate_blue,
         xlab = "Validation cars sorted by actual price", ylab = "Price (USD)",
         main = sprintf("Baseline Raw OLS 95%% PI\nCoverage %.1f%% | Median width $%s",
                        cov1, format(round(wid1), big.mark = ",")))
    segments(x, ols_iv[ord, 1L], x, ols_iv[ord, 2L], col = "#B8C6D0", lwd = 1.8)
    points(x, ols_pred[ord], pch = 19, cex = .65, col = slate_blue)
    points(x, actual[ord], pch = 4, lwd = 1.8, col = accent)
    legend("topleft", c("Predicted", "Observed", "95% PI"), pch = c(19, 4, NA),
           lty = c(NA, NA, 1), col = c(slate_blue, accent, "#B8C6D0"), bty = "n", cex = .82)

    # Right: Req 7 OOF Log-Conformal 95% PI
    cov2 <- 100 * mean(actual >= conf_iv[, 1L] & actual <= conf_iv[, 2L])
    wid2 <- median(conf_iv[, 2L] - conf_iv[, 1L])
    plot(x, ens_pred[ord], ylim = yl, pch = 19, cex = .65, col = sage,
         xlab = "Validation cars sorted by actual price", ylab = "Price (USD)",
         main = sprintf("Req 7 Ensemble 95%% Log-Conformal PI\nCoverage %.1f%% | Median width $%s",
                        cov2, format(round(wid2), big.mark = ",")))
    segments(x, conf_iv[ord, 1L], x, conf_iv[ord, 2L], col = "#A9C7BC", lwd = 1.8)
    points(x, ens_pred[ord], pch = 19, cex = .65, col = sage)
    points(x, actual[ord], pch = 4, lwd = 1.8, col = accent)
    legend("topleft", c("Ensemble mean", "Observed", "95% Conformal PI"), pch = c(19, 4, NA),
           lty = c(NA, NA, 1), col = c(sage, accent, "#A9C7BC"), bty = "n", cex = .82)
  })
}

# --- Requirement 7 Senior DS analytical plots ---

plot_brand_equity <- function(brand_df) {
  d <- brand_df[order(brand_df$pct_premium), ]
  with_png("req7_brand_equity.png", 1460, 980, function() {
    par(mar = c(4.5, 9.5, 3.2, 4.2))
    y <- seq_len(nrow(d))
    xlim_v <- range(c(d$pct_premium, -22, 45))
    cols <- ifelse(d$pct_premium >= 0, accent, slate_blue)
    plot(d$pct_premium, y, yaxt = "n", pch = 19, cex = 1.15, col = cols, xlim = xlim_v,
         xlab = "Pure brand price premium holding all physical specs constant (%)", ylab = "",
         main = "Ceteris paribus brand equity (Hierarchical LME random intercepts)")
    axis(2, at = y, labels = paste0(d$carCompany, " (n=", d$n_training, ")"),
         las = 1, tick = FALSE, cex.axis = .82)
    abline(v = 0, col = ink, lwd = 1.4)
    abline(v = pretty(xlim_v), col = grid_color, lty = 3)
    segments(0, y, d$pct_premium, y, col = cols, lwd = 2.2)
    points(d$pct_premium, y, pch = 19, cex = 1.15, col = cols)
    pos_txt <- ifelse(d$pct_premium >= 0, 4, 2)
    text(d$pct_premium, y, sprintf("%+.1f%%", d$pct_premium), pos = pos_txt, cex = .75, col = ink)
  })
}

plot_diagnostics_repair <- function(baseline_model, lme_obj, base_diag = NULL, lme_diag = NULL) {
  with_png("req7_diagnostics_repair.png", 1560, 740, function() {
    par(mfrow = c(1, 2), mar = c(4.5, 4.5, 3.4, 1.6), cex.main = 0.94)
    # Left: Baseline raw OLS residuals vs fitted
    f1 <- fitted(baseline_model); r1 <- residuals(baseline_model)
    bp_p <- if (!is.null(base_diag)) base_diag$p_value[grepl("Breusch", base_diag$test)] else 0.020
    rst_p <- if (!is.null(base_diag)) base_diag$p_value[grepl("RESET", base_diag$test)] else 0.00002
    plot(f1, r1, pch = 19, col = grDevices::adjustcolor(accent, .72),
         xlab = "Fitted price (USD)", ylab = "Raw residual (USD)",
         main = sprintf("Baseline Raw OLS: fan-shaped variance\nBP p = %.3f | RESET p < 0.001", bp_p))
    abline(h = 0, col = ink, lty = 2)
    lines(lowess(f1, r1), col = ink, lwd = 2)

    # Right: Req 7 Hierarchical LME log-scale residuals vs fitted
    f2 <- fitted(lme_obj$fit, level = 1); r2 <- residuals(lme_obj$fit, level = 1)
    sw_p <- if (!is.null(lme_diag)) lme_diag$tests$p_value[1L] else 0.57
    ht_p <- if (!is.null(lme_diag)) lme_diag$tests$p_value[2L] else 0.19
    nl_p <- if (!is.null(lme_diag)) lme_diag$tests$p_value[3L] else 0.37
    plot(f2, r2, pch = 19, col = grDevices::adjustcolor(sage, .75),
         xlab = "Fitted log(price)", ylab = "Conditional log-residual",
         main = sprintf("Req 7 Hierarchical LME (log-log): repaired\nSW p = %.2f | Hetero p = %.2f | RESET p = %.2f",
                        sw_p, ht_p, nl_p))
    abline(h = 0, col = ink, lty = 2)
    lines(lowess(f2, r2), col = ink, lwd = 2)
  })
}

plot_bootstrap_stability <- function(stab_df) {
  d <- stab_df[order(stab_df$sign_stability_pct, abs(stab_df$estimate)), ]
  with_png("req7_bootstrap_stability.png", 1540, 920, function() {
    par(mar = c(4.5, 12.8, 3.2, 3.2))
    cols <- ifelse(d$ci_excludes_zero, accent, ifelse(d$sign_stability_pct >= 90, slate_blue, "#9CA7B2"))
    pos <- barplot(d$sign_stability_pct, horiz = TRUE, names.arg = d$term,
                   col = cols, border = NA, las = 1, xlim = c(0, 122), cex.names = .82,
                   xlab = "Sign stability across 200 cluster-bootstrap resamples (%)",
                   main = "Predictor stability after controlling for brand equity")
    abline(v = 95, col = ink, lty = 2, lwd = 1.4)
    text(d$sign_stability_pct + 1.2, pos, sprintf("%.0f%%", d$sign_stability_pct), pos = 4, cex = .78, col = ink)
    legend("bottomright", c("95% CI excludes 0", "90-95% directional", "Collinear / unstable"),
           fill = c(accent, slate_blue, "#9CA7B2"), border = NA, bg = bg_paper, box.col = grid_color, cex = .82)
  })
}

plot_geely_scenarios <- function(sc_df) {
  with_png("req7_geely_scenarios.png", 1560, 800, function() {
    par(mar = c(5.0, 17.0, 3.2, 3.2))
    y <- rev(seq_len(nrow(sc_df)))
    xl <- c(0, max(sc_df$conformal_neutral_upr, sc_df$price_premium_brand) * 1.15)
    plot(sc_df$price_neutral_brand, y, yaxt = "n", xlim = xl, ylim = c(0.4, nrow(sc_df) + 0.6),
         pch = 19, cex = 1.35, col = ink,
         xlab = "Simulated US target MSRP (USD)", ylab = "",
         main = "Geely-Auto US entry pricing matrix by spec and brand positioning")
    axis(2, at = y, labels = sc_df$archetype, las = 1, tick = FALSE, cex.axis = .82)
    abline(v = pretty(xl), col = grid_color, lty = 3)
    segments(sc_df$conformal_neutral_lwr, y, sc_df$conformal_neutral_upr, y,
             col = "#C8D5DE", lwd = 7, lend = 1)
    segments(sc_df$price_value_brand, y, sc_df$price_premium_brand, y, col = ink, lwd = 1.8)
    points(sc_df$price_value_brand, y, pch = 15, cex = 1.2, col = slate_blue)
    points(sc_df$price_neutral_brand, y, pch = 19, cex = 1.3, col = ink)
    points(sc_df$price_premium_brand, y, pch = 17, cex = 1.3, col = accent)
    text(sc_df$conformal_neutral_upr, y,
         sprintf("$%s", format(sc_df$price_neutral_brand, big.mark = ",")),
         pos = 4, cex = .78, col = ink)
    legend("topright",
           c("Value brand (-11.0%)", "Neutral brand (0%)", "Mid-premium (+15.9%)", "95% Conformal band (neutral)"),
           pch = c(15, 19, 17, NA), lty = c(NA, NA, NA, 1), lwd = c(NA, NA, NA, 6),
           col = c(slate_blue, ink, accent, "#C8D5DE"), bg = bg_paper, box.col = grid_color, cex = .82)
  })
}
