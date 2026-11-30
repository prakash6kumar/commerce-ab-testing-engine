# Checkout Shipping Estimator: End-to-End E-Commerce Experimentation Pipeline

An end-to-end A/B testing pipeline built in **PostgreSQL** and **Python** that simulates, audits, and analyzes a 4-week e-commerce checkout experiment across **49,132 exposed shoppers**.

Rather than running a textbook t-test on clean CSVs, this project models four real-world experimentation failure modes: **Sample Ratio Mismatch (SRM)** from a browser telemetry bug, **heavy-tailed GMV variance**, **user-vs-session unit mismatch**, and **novelty decay with a merchant-tier latency trade-off**.

---

## Executive Decision: Conditional Ship

* **Ship to Small & Medium Merchants (Non-Mobile Safari):** Statistically significant lifts in User Conversion (**+10.80%** Small, **+7.81%** Medium) and GMV per User (**+18.50%** Small, **+21.23%** Medium), with negligible checkout latency overhead (+26 ms to +47 ms, well below the 100 ms guardrail).
* **Hold Enterprise Rollout:** Checkout latency spiked by **+377.5 ms (+67.98%)** to 932.8 ms, GMV lift (+4.45%, $p_{\text{BH}} = 0.4695$) was not statistically significant, and refund rates ticked up directionally (+16.68% relative). Hold pending carrier-rate caching.
* **Fix Mobile Safari Telemetry:** Automated SRM checks isolated a ~10% treatment exposure drop strictly on `mobile / safari` ($p = 9.42 \times 10^{-13}$). Hold iOS Safari rollout until logging is patched and validated.

Full write-up: [Executive Decision Memo](reports/decision_memo.md)

---

## Key Visuals

### Merchant-Tier Conversion vs. Latency Trade-Off
![Merchant Tier Trade-Off](reports/figures/merchant_tier_tradeoff.png)

### Weekly Novelty Decay (Weeks 1 to 4)
![Weekly Novelty Decay](reports/figures/weekly_novelty_decay.png)

---

## Pipeline Architecture & Methods

| Stage | Script | What It Does |
| :--- | :--- | :--- |
| **1. Data Warehouse** | `sql/schema.sql`, `src/generate_data.py` | Generates 8 weeks of realistic e-commerce logs (4-week pre-period + 4-week experiment) into PostgreSQL (`merchants`, `users`, `exposures`, `sessions`, `orders`). |
| **2. SQL ETL** | `sql/build_experiment_tables.sql` | Deduplicates repeat exposures (246 rows), removes cross-variant contamination (98 users), enforces post-exposure filtering (`session_start >= exposed_at`), and builds user- and session-level analytical tables. |
| **3. Quality Gate** | `src/quality_checks.py` | Automates exposure hygiene audits, overall and segmented chi-square SRM tests ($\alpha = 0.001$), and pre-experiment covariate balance checks (Welch's t-test, SMD, chi-square independence). |
| **4. Statistical Engine** | `src/stats_engine.py` | Implements **CUPED** variance reduction (pooled $\theta$), **Power Analysis / MDE**, **Delta Method** ratio tests (proving naive session z-tests understate SE by 2.2%), and **Benjamini-Hochberg (FDR = 0.05)** correction. |
| **5. Segmentation & Reporting** | `src/segmentation_and_plots.py` | Runs 12 BH-adjusted merchant-tier tests, tracks weekly novelty decay (Week 1 +3.94 pp cooling to Week 4 +1.23 pp), and exports decision-memo charts. |

---

## Summary of Results (Clean Cohort, $N = 33,763$)

| Metric | Control | Treatment | Rel. Lift | $p_{\text{BH}}$ | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **User Conversion (CUPED)** | 25.97% | 28.16% | **+8.43%** | 9.28e-06 | Win |
| **GMV per User (CUPED)** | $48.88 | $53.29 | **+9.03%** | 2.44e-02 | Win |
| **Session Conversion (Delta)** | 18.30% | 20.14% | **+10.05%** | 2.75e-07 | Win |
| **Avg Checkout Latency** | 490.8 ms | 656.7 ms | **+33.80%** | < 1e-16 | Regression (Enterprise-driven) |
| **Order Refund Rate (Delta)** | 4.56% | 4.89% | +7.29% | 4.26e-01 | Flat |

---

## Reproducing Locally

1. **Configure PostgreSQL & Environment:**
   Create a local database named `experimentation` and copy `.env.example` to `.env` with your PostgreSQL credentials.

2. **Install dependencies:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt

### Option B: Run with Docker (Recommended)
```bash
docker compose up --build
