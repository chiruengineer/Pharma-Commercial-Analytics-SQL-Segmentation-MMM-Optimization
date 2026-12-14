-- Pharma Commercial Analytics: SQL Segmentation & Marketing Mix Optimization
-- Input grain: one physician x brand x week. Dates use ISO YYYY-MM-DD strings.

-- 1) Data quality: duplicates at the declared grain, nulls, and invalid metrics.
SELECT week_start, physician_id, brand, COUNT(*) AS row_count
FROM pharma_commercial_data
GROUP BY week_start, physician_id, brand
HAVING COUNT(*) > 1;

SELECT
  SUM(CASE WHEN week_start IS NULL OR physician_id IS NULL OR brand IS NULL THEN 1 ELSE 0 END) AS missing_keys,
  SUM(CASE WHEN prescriptions < 0 OR baseline_demand < 0 THEN 1 ELSE 0 END) AS negative_volume_rows,
  SUM(CASE WHEN field_rep_spend < 0 OR digital_spend < 0 OR conference_spend < 0 OR email_spend < 0 THEN 1 ELSE 0 END) AS negative_spend_rows
FROM pharma_commercial_data;

-- Deterministic deduplication pattern if upstream ingestion contains repeated rows.
WITH ranked AS (
  SELECT *, ROW_NUMBER() OVER (
    PARTITION BY week_start, physician_id, brand
    ORDER BY prescriptions DESC, baseline_demand DESC
  ) AS duplicate_rank
  FROM pharma_commercial_data
)
SELECT * FROM ranked WHERE duplicate_rank = 1;

-- 2) Regional brand performance and month-over-month change.
WITH monthly AS (
  SELECT SUBSTR(week_start, 1, 7) AS month, region, brand,
         SUM(prescriptions) AS prescriptions,
         SUM(baseline_demand) AS baseline_demand,
         SUM(prescriptions) - SUM(baseline_demand) AS incremental_rx
  FROM pharma_commercial_data
  GROUP BY SUBSTR(week_start, 1, 7), region, brand
), with_lag AS (
  SELECT *, LAG(prescriptions) OVER (PARTITION BY region, brand ORDER BY month) AS prior_month_rx
  FROM monthly
)
SELECT month, region, brand, prescriptions, baseline_demand, incremental_rx,
       100.0 * (prescriptions - prior_month_rx) / NULLIF(prior_month_rx, 0) AS mom_growth_pct,
       DENSE_RANK() OVER (PARTITION BY month, region ORDER BY prescriptions DESC) AS brand_rank
FROM with_lag
ORDER BY month, region, brand_rank;

-- 3) Physician tier segmentation: contribution and uplift against baseline.
SELECT physician_tier, COUNT(DISTINCT physician_id) AS physicians,
       SUM(prescriptions) AS prescriptions,
       SUM(baseline_demand) AS baseline_demand,
       SUM(prescriptions) - SUM(baseline_demand) AS incremental_rx,
       100.0 * (SUM(prescriptions) - SUM(baseline_demand)) / NULLIF(SUM(baseline_demand), 0) AS uplift_pct,
       SUM(field_rep_spend + digital_spend + conference_spend + email_spend) AS total_spend
FROM pharma_commercial_data
GROUP BY physician_tier
ORDER BY prescriptions DESC;

-- 4) Channel spend versus prescription lift, by channel and region.
WITH channel_totals AS (
  SELECT region, 'Field Rep Detailing' AS channel, SUM(field_rep_spend) AS spend,
         SUM(CASE WHEN field_rep_activity = 1 THEN prescriptions - baseline_demand ELSE 0 END) AS active_week_lift
  FROM pharma_commercial_data GROUP BY region
  UNION ALL
  SELECT region, 'Digital Campaigns', SUM(digital_spend),
         SUM(CASE WHEN digital_activity = 1 THEN prescriptions - baseline_demand ELSE 0 END)
  FROM pharma_commercial_data GROUP BY region
  UNION ALL
  SELECT region, 'Medical Conferences', SUM(conference_spend),
         SUM(CASE WHEN conference_activity = 1 THEN prescriptions - baseline_demand ELSE 0 END)
  FROM pharma_commercial_data GROUP BY region
  UNION ALL
  SELECT region, 'Email Outreach', SUM(email_spend),
         SUM(CASE WHEN email_activity = 1 THEN prescriptions - baseline_demand ELSE 0 END)
  FROM pharma_commercial_data GROUP BY region
)
SELECT region, channel, spend, active_week_lift,
       active_week_lift / NULLIF(spend, 0) AS lift_per_currency_unit
FROM channel_totals
ORDER BY region, lift_per_currency_unit DESC;
