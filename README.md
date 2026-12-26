# Credit Scoring and IFRS-9 Credit Risk Modelling: PD, LGD, EAD and ECL

A credit risk project built on openly licensed data. It follows the workflow used in banks for
credit scoring and for IFRS 9 (PSAK 109, formerly PSAK 71, in Indonesia): develop a scorecard,
estimate the risk parameters, validate them, combine them into expected credit loss, and run the
scorecard as a monitored service.

This public repository shows the methodology, results and charts. The full code base (feature
engineering, WoE binning, validation library, lifetime PD, ECL engine, synthetic data generators,
the MLOps service, and the vintage and roll-rate scripts) is kept in a private repository and is
available on request.

## Results at a glance

**Credit scoring: does the score separate good from bad customers?**

![Gini and KS on TRAIN and TEST, with the Excel cross-check](images/gini_ks_test.png)

**Credit scoring: does risk fall band by band as the score rises?**

![Bad rate by score band, TRAIN sample](images/score_band_risk_rank.png)

**Early warning: where do accounts in each delinquency status go next month?**

![Pooled roll-rate matrix, UCI Taiwan credit card accounts](images/roll_rate.png)

**Early warning: are newer loan cohorts defaulting faster at the same age?**

![Vintage curves, 17 SBA 7(a) approval-year cohorts](images/vintage.png)

**MLOps: the scorecard runs as a monitored service**

![MLOps architecture: training, JSON artifact, FastAPI container, scoring log and PSI monitor container](images/mlops_architecture.png)

![PSI drift alarm: stable on train vs test, significant shift on an unusual batch of applicants](images/mlops_drift_alarm.png)

## Modules

| Module | Topic | Data |
|---|---|---|
| 1 | PD scorecard: WoE logistic regression (champion) vs XGBoost (challenger), full validation | UCI Taiwan credit card (CC BY 4.0) |
| 1b | Score bands: risk grades, 10-band risk rank and Gini/KS check (train and test), optimal band-count simulation, cut-off and PSI | Output of module 1 |
| 2a | Workout LGD: recovery curves, cure-adjusted LGD, time-in-default LGD, LTV and vintage effects | Synthetic defaults and cash flows |
| 2b | EAD and CCF for revolving credit: count- vs exposure-weighted CCF, hybrid method | UCI Taiwan credit card (CC BY 4.0) |
| 3 | Lifetime PD: macro-sensitive Markov chain, scenarios, out-of-time backtest | Synthetic KTA panel, 2.8 million account-months |
| 4 | ECL engine: SICR staging, 12-month and lifetime ECL, 3 weighted scenarios, sensitivities | Outputs of modules 2a and 3 |
| 5 | Small-SME PD (5-year charge-off), vintage curves, industry and severity | SBA 7(a) loans ≤ USD 350k (US public domain) |
| 6 | MLOps: scorecard served as a FastAPI service in Docker, 5 automated tests, PSI drift monitor | Output of module 1 |
| 7 | Vintage and roll-rate analysis: monthly delinquency transitions and roll-forward trend; cumulative default by origination cohort | UCI Taiwan credit card; SBA 7(a) loans |

## What is in this repository

- `scripts/00_download_data.py` and `scripts/01_taiwan_scorecard.py`: the data download and the
  module 1 scorecard script, shown as code samples. They import the private `src/` library, so they
  do not run on their own from this repository.
- `outputs/`: charts for modules 1, 2a and 2b.
- `requirements.txt` and `requirements-lock.txt` (generated on WSL Ubuntu 24.04, Python 3.13).

## Module 1: PD scorecard

**Data preparation**
- 30,000 credit card accounts; target = default in the month after the observation window
- Undocumented category codes regrouped; `SEX` excluded from modelling (protected characteristic)
- 16 behavioural features from 6 months of history: delinquency status, months delinquent,
  utilisation level and trend, payment-to-bill ratios, months with no balance

**Champion: WoE logistic scorecard**
- Monotonic WoE binning (each bin ≥ 5% of accounts, bad rate monotonic across bins)
- Selection: IV ≥ 0.02 → correlation filter (|r| > 0.7) → backward elimination on sign and p-value
- Scaling: 600 points at good:bad odds of 50:1, PDO = 20; points table with automatic
  reconciliation to the model score

**Challenger: XGBoost** with monotonic constraints and early stopping; SHAP importance

**Validation**

| Area | Tests |
|---|---|
| Discrimination | Gini with bootstrap 95% CI, KS, gains and lift; paired bootstrap of challenger uplift |
| Calibration | Average PD vs observed default rate, per-decile Jeffreys test, Hosmer-Lemeshow |
| Stability | Score PSI, feature CSI |
| Model hygiene | Coefficient signs, p-values, VIF, rank ordering |

**Limitation:** the Taiwan data covers a single observation date, so the sample split is random,
not out-of-time. PSI therefore checks sampling stability, not population drift over time.
Modules 3 and 5 cover out-of-time validation.

## Module 1b: Score bands, risk rank and optimal band count

Turns the module 1 score into bands that business users and auditors can read, and checks that
risk falls band by band on both samples.

**Two kinds of bands, two jobs**
- **10 reporting bands (deciles)**: equal-population bands set on TRAIN scores and applied unchanged
  to TEST. Used for every validation view: gains table, risk rank, and the Gini/KS cross-check.
- **Risk grades A to H**: supervised bands for lending decisions, found by a
  decision tree on the score, then merged until bad rate is monotonic
  and neighbouring grades differ significantly. The XGBoost challenger gets 6 grades
  from the same procedure; the scoring API (Module 6) re-fits its own grade cut-offs (A to F), so its
  grades are not the same as these.

**Results (logistic scorecard)**

| | TRAIN (21,000) | TEST (9,000) |
|---|---|---|
| Gini, computed per account | 0.515 | 0.474 |
| Gini, recomputed in Excel from the 10 bands | 0.508 | 0.471 |
| KS, computed per account | 0.415 | 0.392 |
| KS, recomputed in Excel from the 10 bands | 0.414 | 0.391 |
| Bad rate, band 1 (riskiest) to band 10 (safest) | 70.0% to 9.0% | 69.2% to 11.5% |

The per-account figures are the official values; the Excel recomputation reproduces them within
0.007, the gap being the expected effect of grouping accounts into bands. Rank ordering is rated
AMBER: TRAIN has small reversals at bands 7 and 9, TEST at band 10. Above band 5, bad rates sit
between roughly 9% and 14%, so the score separates the riskiest accounts well but treats the
safest half as broadly similar.

**Why 10 bands: simulation of 5 to 20 bands**

| Bands | Gini gap vs per-account (TRAIN) | Bad-rate reversals (TRAIN) | Smallest band (TEST) |
|---|---|---|---|
| 5 | 0.028 | 0 | 1,613 |
| 8 | 0.013 | 2 | 797 |
| **10** | **0.007** | **2** | **454** |
| 12 | 0.006 | 4 | 690 |
| 15 | 0.002 | 4 | 321 |
| 20 | 0.001 | 5 | 207 |

Moving from 8 to 10 bands nearly halves the precision gap with no extra reversals. Beyond 10, the
precision gain is negligible while reversals double and bands shrink to as few as 207 TEST
accounts, which makes each band's bad rate less reliable. Ten bands is also the standard decile
convention, so results compare directly across models and periods.

**Cut-off and stability (TEST):** a cut-off of 542 approves 55.5% of applicants at an 11.6% bad
rate (portfolio 22.1%); declined applicants default at 35.2%. Score PSI train vs test is 0.001.

## Module 2a: Workout LGD (synthetic data)

Openly licensed loan-level recovery data hardly exists, so this module simulates an Indonesian-style
defaulted portfolio (KTA unsecured, KKB vehicle, SME property-secured) with monthly post-default cash
flows: cures, collections, collateral auctions, debt sales and recovery costs. Cash flows after the
reporting date are hidden, as they would be in a real bank, but kept in an answer key so each
estimator can be checked against the true LGD.

- **Workout LGD** = 1 − PV(recoveries − costs) / EAD, discounted at the EIR to the default date
- **Methods compared:** closed cases only (biased), chain-ladder recovery curve, cure-adjusted LGD
- **Stage 3:** time-in-default LGD; LGD rises for unsecured and vehicle loans the longer a case stays unresolved
- **Drivers:** LGD by LTV band and by default year (COVID cohort), with cohort-maturity flags

## Module 2b: EAD and CCF (Taiwan data)

Fixed-horizon approach: drawn balance and undrawn limit in April 2005, exposure in September 2005
for accounts that default in October 2005.

- CCF = (EAD − drawn) / (limit − drawn); compared with limit-factor and balance-factor methods
- **Exposure-weighted** CCF per utilisation × delinquency cell removes the bias of averaging ratios
- **Hybrid** method uses a balance factor for accounts at ≥ 90% utilisation, where the CCF is unstable
- Validated on held-out defaulters: total-EAD bias and bias by utilisation band

## Module 3: Lifetime PD (synthetic panel)

A simulated KTA book (126,000 loans, monthly originations 2019–2025, 36-month term) with a COVID-shaped
GDP shock. Monthly states: current, 1–30, 31–60, 61–90 DPD, default (90+), closed.

- **Model:** non-homogeneous Markov chain. Current→1–30 DPD and roll-forward probabilities come from binomial
  GLMs on score band, months on book, delinquency bucket and GDP(t−3); the GDP coefficient recovers the
  simulation's true value (−0.105 vs −0.10)
- **Lifetime PD:** month-by-month matrix products along each scenario's GDP path (upside / base / downside, 20/60/20)
- **Out-of-time backtest (2024 snapshots, 12-month PD):** point-in-time PD observed/predicted 1.06, Gini 0.62;
  a through-the-cycle PD calibrated on the COVID-heavy window over-predicts by about 40%

## Module 4: ECL engine

- **Staging:** Stage 3 = default in the last 24 months; Stage 2 = more than 30 DPD or annualised lifetime PD ≥ 2×
  origination and +0.5 pp; Stage 1 otherwise
- **ECL:** Σ marginal PD × LGD × amortising EAD × EIR discount, per scenario, probability-weighted; LGD from
  Module 2a (cure-adjusted for Stages 1–2, time-in-default for Stage 3)
- **Result at 31 Dec 2025:** ECL IDR 114.1 bn on IDR 1,258 bn EAD; coverage 1.3% / 26.1% / 90.5% by stage;
  100% downside +10.3%; reconciliation checks run on every execution

## Module 5: Small-SME PD (SBA 7(a))

- Loans up to USD 350k observed for 5 full years; target = charge-off within 60 months (no censoring)
- Development cohorts FY ≤ 2016, out-of-time FY 2017+; WoE logistic vs XGBoost; calibration by cohort
- Vintage curves, charge-off rate by industry, charge-off severity (gross charge-off / approval, a proxy)
- Borrower and bank names are never read

## Module 6: MLOps

- The module 1 scorecard is exported as a readable JSON bundle (coefficients, WoE bins, score scaling,
  grade cut-offs, training score distribution) and served by a FastAPI service: `/score`, `/health`,
  `/monitoring/psi`
- Packaged with Docker Compose as two containers: the API, and a separate monitor that compares live
  scores with the training distribution every 5 minutes and writes an alert when PSI ≥ 0.10
- 5 automated tests: health check, response shape and bounds, input validation, directional sanity
  (more delinquency gives a higher PD) and the PSI endpoint
- Trained on the 30,000 real accounts (test Gini 0.464; slightly below module 1 because the service
  re-fits a lighter, self-contained version of the scorecard)

## Module 7: Vintage and roll-rate analysis

Two standard early-warning tools, each on the open dataset that supports it: roll rates need repeated
monthly statuses (UCI Taiwan, April to September 2005), vintages need an origination date per loan
(SBA 7(a)). Every figure was computed in both pandas and PostgreSQL and the results matched.

**Roll rate (UCI Taiwan, 30,000 accounts, 5 pooled month-pairs)**
- 93.9% of on-time accounts are still on time the next month; once behind, accounts are more likely to
  stay behind or worsen than to recover (64.5% of 4+ months late accounts are still 4+ months late)
- The monthly roll-forward rate from on time to late rose from 3.2% (April to May) to 11.1%
  (August to September)
- The "1 month late" row rests on only 34 accounts, a quirk of this dataset, and is not interpreted

**Vintage (SBA 7(a), 17 approval-year cohorts 2010 to 2026, months on book 6 to 60)**
- At 36 months on book, the 2022 cohort's cumulative default rate is 3.93% against 3.49% for 2016,
  about 13% faster
- The 2020 cohort has the lowest curve, consistent with pandemic relief support at the time
- A cohort and checkpoint is shown only once it has at least 50 matured loans; 2024 and 2025 are still
  too young to compare

## Repository layout

```
├── data/raw/                 downloaded data (empty in the repository)
├── data/processed/
├── scripts/
│   ├── 00_download_data.py
│   └── 01_taiwan_scorecard.py
├── images/                 result slides shown in this README
├── outputs/
│   ├── module1/              ROC, KS, IV, rank ordering, calibration
│   ├── module2a/             recovery curves, LGD methods, time-in-default LGD, LGD distribution
│   └── module2b/             CCF by utilisation, CCF distribution, EAD bias by band
├── DATA_SOURCES.md           licences and citations
└── LICENSE                   MIT
```

## Data and licences

No data is stored in this repository. All datasets are downloaded from their original source
and used under their licences; see [DATA_SOURCES.md](DATA_SOURCES.md). If you use the Taiwan
data, cite:

> Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository.
> https://doi.org/10.24432/C55S3H

## Author

Daniel B. Saragih: credit risk practitioner (20+ years in Indonesian banking and fintech).
