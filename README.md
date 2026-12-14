# Pharma Commercial Analytics: SQL Segmentation & Marketing Mix Optimization

A reproducible portfolio project that combines a synthetic physician-level commercial panel, portable SQL analysis, a regularized marketing mix model (MMM), and constrained budget optimization. All data is synthetic and intended for demonstration; it does not represent real patients, physicians, products, or market performance.

## Business problem

Commercial leaders need to understand how prescription demand varies by region, brand, and physician tier, and how a fixed promotional budget might be allocated across field detailing, digital, conferences, and email. The project creates 24 months of weekly observations (2023–2024) for five regions, three physician tiers, three brands, and 12 physicians per region-tier combination. The generated dataset contains **exactly 56,160 rows** at physician × brand × week grain.

Each observation includes prescriptions, baseline demand, and spend and activity flags for all four channels. Demand includes seasonality, gradual trend, physician/region/brand variation, random noise, and diminishing promotional returns.

## Project layout

```text
data/
  generate_data.py                 Reproducible synthetic data generator
  pharma_commercial_data.csv       Generated 56,160-row dataset
sql/
  commercial_queries.sql           Portable quality, performance, segment, and channel queries
src/
  mmm_and_optimization.py          SQLite aggregation, MMM, ROI, optimization, charts
notebooks/
  mmm_analysis.ipynb               Walkthrough of the analysis
assets/
  weekly_demand.png
  channel_roi.png
  optimized_allocation.png
```

## Run it

Python 3.10+ is recommended.

```bash
python -m pip install -r requirements.txt
python data/generate_data.py
python src/mmm_and_optimization.py
```

The generator accepts `--seed`, `--weeks`, and `--output`. The analysis accepts `--data`. Run the notebook from the repository root for the interactive walkthrough.

## SQL analysis

The data is loaded into an in-memory SQLite database and aggregated to weekly totals for modeling. `sql/commercial_queries.sql` also includes reusable queries for:

- Duplicate grain, missing key, negative volume/spend checks, and deterministic `ROW_NUMBER()` deduplication.
- Monthly regional-brand volume, `LAG()`-based month-over-month change, and within-region brand `DENSE_RANK()`.
- Physician-tier reach, prescriptions, baseline, incremental volume, uplift, and promotional investment.
- Regional channel spend and descriptive prescription lift in weeks with channel activity.

The SQL uses ISO date strings and `SUBSTR`, window functions, CTEs, and standard aggregation/null handling supported by both SQLite and PostgreSQL.

## MMM and optimization

Weekly channel spend is aggregated with SQL. Each channel is transformed with geometric adstock (decay = 0.5) followed by `log1p(adstock / 1,000)` to represent carryover and diminishing marginal response. Ridge regression includes baseline demand and a time index as controls. The model uses the first 80% of weeks for fitting and the last 20% for a chronological holdout.

Channel ROI is a modeled counterfactual proxy: predicted prescriptions with the observed channel history minus predictions with that channel's transformed media feature set to zero, divided by observed spend. This is an associational model output, not causal proof. Correlated channel histories and a short aggregate time series can make individual channel effects unstable; zero or negative model contributions are reported as zero in this nonnegative ROI proxy.

The optimizer uses `scipy.optimize.minimize` (SLSQP) to maximize the model's predicted weekly prescriptions under a fixed weekly budget equal to the panel's average spend. Each channel is bounded between 5% and 55% of the budget. This is a scenario analysis under the fitted model, not a prescriptive real-world allocation.

### Before vs. After Budget Reallocation

The comparison below uses the same fixed average weekly budget (**44,193 spend units**) before and after optimization. Channel rows show one-channel-at-a-time counterfactual prescriptions against the model's zero-media baseline; they are not additive. The **Total plan** row compares the full current mix with the optimized mix. Incremental prescription lift is calculated above the zero-media baseline.

| Channel / plan | Current Spend % | Optimized Spend % | Predicted Weekly Prescriptions (Before → After) | Lift in Incremental Prescriptions |
|---|---:|---:|---:|---:|
| Field Rep Detailing | 50.0% | 35.0% | 31,419 → 31,204 | -9.1% |
| Digital Campaigns | 27.9% | 55.0% | 37,574 → 39,309 | +20.4% |
| Medical Conferences | 5.7% | 5.0% | 29,063 → 29,063 | +0.0% |
| Email Outreach | 16.4% | 5.0% | 29,063 → 29,063 | +0.0% |
| **Total plan** | **100.0%** | **100.0%** | **33,283 → 36,749** | **+82.1%** |

With the included seed-42 dataset and current Ridge Regression settings, the chronological holdout metrics are **R² = 0.807** and **MAPE = 1.4%**. The optimized mix is Field Rep 35%, Digital 55%, Conferences 5%, and Email 5%.

Small changes in library versions can change the last digits. The holdout metrics assess prediction on this synthetic panel and should not be interpreted as validation on a real market.

## Charts

![Weekly prescription demand and baseline](assets/weekly_demand.png)

![Modeled channel ROI proxy](assets/channel_roi.png)

![Optimized weekly budget allocation](assets/optimized_allocation.png)

## Limitations

The data generating process is known and synthetic, and the MMM has only 104 weekly observations after aggregation. The channel ROI estimates are sensitive to collinearity, model specification, and aggregation. Activity-conditioned SQL comparisons are descriptive and do not isolate treatment effects. A real deployment would need validated commercial data, holdout experiments or other causal evidence, compliance review, uncertainty analysis, and operational constraints.
