# Experiment Decision Memo: Checkout Shipping Estimator

**Author:** Prakash Kumar  
**Date:** November 2026  
**Experiment Window:** 4 Weeks (28 Days)  
**Recommendation:** **Conditional Ship** - Roll out to Small and Medium merchants (excluding Mobile Safari until telemetry is fixed); **Hold** Enterprise pending shipping-rate caching.

---

## 1. Executive Summary

We tested a real-time **Checkout Shipping Estimator** across 49,132 clean exposed shoppers over a 4-week window. After isolating a Mobile Safari telemetry bug that caused a Sample Ratio Mismatch (SRM), the clean cohort (33,763 users) showed strong overall gains in User Conversion (**+8.43%**, $p_{\text{BH}} = 9.28 \times 10^{-6}$) and GMV per User (**+$4.41 / +9.03%**, $p_{\text{BH}} = 0.0244$).

However, a global rollout is **not** recommended due to two findings uncovered during guardrail and temporal analysis:
1. **Enterprise Latency Breach:** Enterprise checkout latency spiked by **+377.5 ms (+67.98%)** to 932.8 ms (nearly 4x our 100 ms guardrail), with no statistically significant GMV gain ($p_{\text{BH}} = 0.4695$) and a directional +16.68% relative increase in refunds.
2. **Novelty Decay:** Session conversion lift peaked at **+3.94 pp (+21.75% relative)** in Week 1 and cooled to a modest steady-state lift by Weeks 3 to 4 (+1.23 pp in Week 4). Long-term revenue projections should be anchored to Weeks 3 to 4, not the 4-week blended average.

---

## 2. Data Quality Gate & SRM Root Cause

Before evaluating outcomes, the automated quality gate (`src/quality_checks.py`) audited exposure hygiene, traffic balance, and pre-experiment covariates:

* **Exposure Hygiene:** Removed **246** duplicate exposure logs and excluded **98** cross-variant contaminated users, leaving 49,132 unique exposed users.
* **SRM Detection:** Overall traffic failed the 50/50 split check (49.11% treatment share, $p = 7.46 \times 10^{-5}$).
* **Root Cause Isolation:** Segmented chi-square tests pinpointed **`mobile / safari`** as the sole source of the bug (47.12% treatment share, $p = 9.42 \times 10^{-13}$). Every other `(device_type, browser)` slice passed cleanly.
* **Post-Isolation Recovery:** Excluding Mobile Safari left **33,763** clean users (16,878 Control vs. 16,885 Treatment, **50.01%** split, $p = 0.9696$).
* **Covariate Balance:** All four pre-period numeric covariates (`pre_sessions`, `pre_checkout_sessions`, `pre_orders`, `pre_gmv_usd`) passed Welch's t-tests ($p \ge 0.75$) with $|\text{SMD}| \le 0.0034$. Merchant tier mix also passed ($\chi^2 = 0.6937, p = 0.7069$).

---

## 3. Overall Statistical Results (Clean Cohort, $N = 33,763$)

All primary and guardrail metrics were evaluated using **Benjamini-Hochberg (FDR = 0.05)** to control false positives across the metric family.

| Metric | Type | Control | Treatment | Abs. Diff | Rel. Lift | $p_{\text{BH}}$ | Significant |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **User Conversion (CUPED)** | Primary | 25.97% | 28.16% | +2.19 pp | +8.43% | 9.28e-06 | Yes |
| **GMV per User (CUPED)** | Primary | $48.88 | $53.29 | +$4.41 | +9.03% | 2.44e-02 | Yes |
| **Session Conversion (Delta)** | Primary | 18.30% | 20.14% | +1.84 pp | +10.05% | 2.75e-07 | Yes |
| **Avg Checkout Latency (ms)** | Guardrail | 490.8 ms | 656.7 ms | +165.9 ms | +33.80% | < 1e-16 | Yes (Regression) |
| **Order Refund Rate (Delta)** | Guardrail | 4.56% | 4.89% | +0.33 pp | +7.29% | 4.26e-01 | No |

### Methodological Notes
* **CUPED Variance Reduction:** Adjusting `exp_gmv_usd` with `pre_gmv_usd` reduced variance by **2.1%** (lowering MDE from $5.26 to $5.21, equivalent to ~0.6 days of runtime saved). Gains are modest because ~75% of shoppers have $0 pre-period GMV, limiting linear correlation.
* **Unit Mismatch Correction:** Because traffic was randomized by `user_id` rather than `session_id`, a naive session z-test understated standard errors by **2.2%** (Delta Method SE = 0.003464 vs. Naive SE = 0.003388, inflation factor = 1.023x). All ratio metrics use user-clustered Delta Method standard errors.

---

## 4. Merchant-Tier Trade-Off Analysis

Slicing the clean cohort by `merchant_tier` (12 tests, BH-adjusted at FDR = 0.05) reveals that the overall latency regression is driven almost entirely by Enterprise stores:

![Merchant Tier Trade-Off](figures/merchant_tier_tradeoff.png)

| Tier | User Conv. Lift (CUPED) | GMV Lift (CUPED) | Latency Change | Refund Rate Change | Decision |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Small** | **+10.80%** ($p_{\text{BH}}=0.005$) | **+$2.90 / +18.50%** ($p_{\text{BH}}=0.002$) | +26.3 ms (+6.3%) | -0.03 pp ($p_{\text{BH}}=0.99$) | **Ship** |
| **Medium** | **+7.81%** ($p_{\text{BH}}=0.027$) | **+$6.51 / +21.23%** ($p_{\text{BH}}=0.0001$) | +46.6 ms (+9.7%) | +0.01 pp ($p_{\text{BH}}=0.99$) | **Ship** |
| **Enterprise** | **+7.32%** ($p_{\text{BH}}=0.019$) | +$4.01 / +4.45% ($p_{\text{BH}}=0.469$) | **+377.5 ms (+68.0%)** | +0.85 pp ($p_{\text{BH}}=0.30$) | **Hold** |

---

## 5. Weekly Novelty Decay

Tracking session conversion lift by experiment week (Delta Method) shows a steep Week 1 novelty spike that cools into steady state:

![Weekly Novelty Decay](figures/weekly_novelty_decay.png)

* **Week 1:** +3.94 pp (+21.75% relative, $p = 1.50 \times 10^{-8}$)
* **Week 2:** +2.21 pp (+12.31% relative, $p = 0.0012$)
* **Week 3:** -0.00 pp (-0.02% relative, $p = 0.9946$)
* **Week 4:** +1.23 pp (+6.83% relative, $p = 0.0667$)

**Implication:** Finance and Product should model annualized GMV impact using the Weeks 3 to 4 steady-state conversion trajectory rather than the 4-week blended average.

---

## 6. Recommended Next Steps

1. **Ship to Small & Medium Merchants (Non-Mobile Safari):** Capture immediate conversion and GMV upside where latency impact is negligible (< 50 ms) and refund rates are flat.
2. **Fix Mobile Safari Telemetry:** Partner with Engineering to resolve the ~10% treatment exposure drop on iOS Safari and run a 1-week validation check before enabling the feature on that browser.
3. **Optimize Enterprise Shipping Lookups:** Hold Enterprise rollout until Engineering implements carrier-rate caching or asynchronous estimation to bring Enterprise latency overhead below 100 ms, then re-test Enterprise in a dedicated follow-up experiment.