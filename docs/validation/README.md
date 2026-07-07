# Validation gate reports

These are the phase-gate reports the project must pass before its quant core is
considered sound, captured from a real-data run (yfinance + FRED). Regenerate
with the commands below; both must end in `Overall pass: True`.

| Report | Gate | Command |
| --- | --- | --- |
| [`baseline_classifier_report.txt`](baseline_classifier_report.txt) | The threshold **and** k-means baselines both flag 2008 GFC, 2020 COVID, 2022 bear, and Q4-2018 as crisis/elevated | `python -m backend.analytics.regimes.validation` |
| [`hmm_validation_report.txt`](hmm_validation_report.txt) | The 3-state Gaussian HMM (Viterbi + posteriors) classifies the same four stress windows as crisis/elevated, with states labeled by volatility mean | `python -m backend.analytics.regimes.hmm_validation` |

Run from the repo root so the root `.env` (and `FRED_API_KEY`) is picked up.

Note: FRED currently serves only ~3 years of the HY OAS series `BAMLH0A0HYM2`,
so the feature pipeline substitutes an HYG/IEF ETF proxy for the high-yield
spread and surfaces a warning in the UI. Both gates pass using that proxy.
