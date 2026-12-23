# Statistical Modeling (Exercise 2): US Car Price Prediction for Geely-Auto

Full end-to-end statistical modeling project answering all 7 assignment requirements in [assignment/assignment_ex2.pdf](assignment/assignment_ex2.pdf) on the 205-car US market dataset (`Car_Price.xls`).

## Reports

- Primary LaTeX + TikZ PDF report (12 pages): [report.pdf](report.pdf) ([report.tex](report.tex))
- Markdown summary: [REPORT.md](REPORT.md)
- Standalone editorial HTML report: [report.html](report.html)

## Key Verified Results (Locked 41-Car Group-Aware Holdout)

| Model | 5x3 CV RMSE | Holdout RMSE | Holdout MAE | Holdout R2 |
|---|---:|---:|---:|---:|
| Req 7: Leak-Free Ensemble (40% LME + 30% GAM-Gamma + 30% RF) | \$1,917 | \$2,365 | \$1,508 | 0.900 |
| Req 7: Hierarchical LME (`log(price) ~ log(X) + 1|carCompany`) | \$2,007 | \$2,385 | \$1,499 | 0.899 |
| Baseline: Primary OLS (`tier_factor_8`, raw, AIC) | \$2,229 | \$2,658 | \$1,616 | 0.874 |
| Baseline: Ridge CV Champion (`tier_factor_8`, log) | \$1,953 | \$2,799 | \$1,623 | 0.860 |

- Diagnostic repair: `Hierarchical LME` passes Shapiro-Wilk (`p = 0.571`), heteroscedasticity (`p = 0.187`), and nonlinearity (`p = 0.374`) where Baseline Raw OLS failed all three.
- Conformal 95% PI: improves empirical coverage (`95.7%` CV / `92.7%` holdout vs `91.5%` / `90.2%` OLS) while cutting median interval width by `28.9%` (`$5,032` vs `$7,080`).
- Verification: `14/14` automated invariant tests pass in [tests/test_pipeline.R](tests/test_pipeline.R).

## Reproduce Everything

```bash
uv sync && Rscript -e 'renv::restore(prompt = FALSE)'
.venv/bin/python 00_preprocess.py && \
Rscript 01_model_selection.R && \
Rscript 02_evaluate_baseline.R && \
Rscript 03_advanced_improvements.R && \
Rscript tests/test_pipeline.R && \
xelatex report.tex && xelatex report.tex
```
