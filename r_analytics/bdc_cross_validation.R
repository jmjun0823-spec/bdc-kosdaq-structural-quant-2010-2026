# R Cross-Validation Script: 2,000-Path Monte Carlo & OLS Regression
args <- commandArgs(trailingOnly = TRUE)
mc_path <- ifelse(length(args) >= 1, args[1], "outputs/mc_bdc_stress_paths.csv")
out_txt <- ifelse(length(args) >= 2, args[2], "outputs/superweek_r_summary.txt")

path_df <- read.csv(mc_path, stringsAsFactors = FALSE)

t_res <- t.test(path_df$roadmap_outperf_pctp, mu = 0)

if (all(c("twin_shock_spread", "daily_swing_vol", "avgo_ai_surprise") %in% names(path_df))) {
  ols_fit <- lm(
    roadmap_outperf_pctp ~ twin_shock_spread + daily_swing_vol + avgo_ai_surprise,
    data = path_df
  )
} else {
  ols_fit <- lm(
    roadmap_outperf_pctp ~ credit_shock_intensity + nav_lag_severity + exit_liquidity_boost,
    data = path_df
  )
}

sink(out_txt)
cat("=== R Cross-Validation: Dec Superweek FOMC/CPI/AVGO/Volatility Drag ===\n")
cat(sprintf(
  "Paths: %d | Mean Roadmap Outperformance: %+.4f%%p | t-stat: %.4f | p-value: %.3e\n\n",
  nrow(path_df),
  mean(path_df$roadmap_outperf_pctp),
  t_res$statistic,
  t_res$p.value
))
print(summary(ols_fit))
sink()
