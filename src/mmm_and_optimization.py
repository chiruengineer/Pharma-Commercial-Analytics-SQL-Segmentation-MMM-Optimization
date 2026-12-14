"""SQL-backed marketing mix modeling and constrained budget allocation."""
from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_percentage_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "pharma_commercial_data.csv"
ASSETS = ROOT / "assets"
CHANNELS = {
    "field_rep": "Field Rep Detailing", "digital": "Digital Campaigns",
    "conference": "Medical Conferences", "email": "Email Outreach",
}
SPEND_COLS = [f"{key}_spend" for key in CHANNELS]


def load_sql_panel(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load CSV into SQLite, then retrieve a weekly panel with SQL aggregation."""
    with sqlite3.connect(":memory:") as con:
        pd.read_csv(data_path).to_sql("pharma_commercial_data", con, index=False, if_exists="replace")
        sql = """
        SELECT week_start,
               SUM(prescriptions) AS prescriptions,
               SUM(baseline_demand) AS baseline_demand,
               SUM(field_rep_spend) AS field_rep_spend,
               SUM(digital_spend) AS digital_spend,
               SUM(conference_spend) AS conference_spend,
               SUM(email_spend) AS email_spend
        FROM pharma_commercial_data
        GROUP BY week_start
        ORDER BY week_start
        """
        return pd.read_sql_query(sql, con, parse_dates=["week_start"])


def transform_media(panel: pd.DataFrame, adstock_rate: float = 0.5) -> pd.DataFrame:
    """Apply geometric adstock followed by log saturation to weekly channel spend."""
    transformed = pd.DataFrame(index=panel.index)
    for col in SPEND_COLS:
        adstock = np.zeros(len(panel), dtype=float)
        raw = panel[col].to_numpy(dtype=float)
        for i, value in enumerate(raw):
            adstock[i] = value + (adstock_rate * adstock[i - 1] if i else 0.0)
        # Scale keeps media inputs interpretable while retaining channel saturation.
        transformed[col] = np.log1p(adstock / 1000.0)
    return transformed


def fit_model(panel: pd.DataFrame, adstock_rate: float = 0.5):
    x = transform_media(panel, adstock_rate)
    # Control for underlying demand and smooth trend so channel effects are not proxies for size.
    x["baseline_demand"] = panel["baseline_demand"].to_numpy()
    x["time_index"] = np.arange(len(panel), dtype=float)
    y = panel["prescriptions"].to_numpy()
    split = max(1, int(len(panel) * 0.8))
    model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    model.fit(x.iloc[:split], y[:split])
    pred = model.predict(x.iloc[split:])
    metrics = {"r2": float(r2_score(y[split:], pred)),
               "mape": float(mean_absolute_percentage_error(y[split:], pred))}
    return model, x, metrics, split


def channel_roi(model, panel: pd.DataFrame, adstock_rate: float = 0.5) -> pd.DataFrame:
    """Estimate in-sample marginal prescriptions per spend dollar via one-channel counterfactuals."""
    x = transform_media(panel, adstock_rate)
    x["baseline_demand"] = panel["baseline_demand"].to_numpy()
    x["time_index"] = np.arange(len(panel), dtype=float)
    base = model.predict(x)
    records = []
    for key, label in CHANNELS.items():
        changed = x.copy()
        changed[f"{key}_spend"] = 0.0
        incremental = float(np.maximum(base - model.predict(changed), 0).sum())
        spend = float(panel[f"{key}_spend"].sum())
        records.append({"channel": label, "spend": spend, "incremental_prescriptions": incremental,
                        "prescriptions_per_dollar": incremental / spend if spend else 0.0})
    return pd.DataFrame(records).sort_values("prescriptions_per_dollar", ascending=False)


def optimize_budget(model, panel: pd.DataFrame, total_budget: float | None = None,
                    adstock_rate: float = 0.5) -> pd.DataFrame:
    """Optimize a fixed weekly budget and return a channel-level before/after comparison."""
    x0_panel = transform_media(panel, adstock_rate)
    x0_panel["baseline_demand"] = panel["baseline_demand"].to_numpy()
    x0_panel["time_index"] = np.arange(len(panel), dtype=float)
    n = len(CHANNELS)
    current = panel[SPEND_COLS].mean().to_numpy(dtype=float)
    budget = float(total_budget) if total_budget is not None else float(current.sum())
    # Preserve the observed channel mix when a caller supplies a different fixed budget.
    current = current * (budget / current.sum())
    baseline = float(panel["baseline_demand"].tail(13).mean())
    time_index = float(len(panel) - 1)

    def predict_alloc(allocation):
        # Long-run weekly average spend translated into a steady-state geometric adstock.
        row = x0_panel.tail(13).mean().to_frame().T
        for col, amount in zip(SPEND_COLS, allocation):
            row[col] = np.log1p((amount / (1 - adstock_rate)) / 1000.0)
        row["baseline_demand"] = baseline
        row["time_index"] = time_index
        return float(model.predict(row)[0])

    initial = np.array([budget / n] * n)
    result = minimize(lambda a: -predict_alloc(a), initial, method="SLSQP",
                      bounds=[(budget * 0.05, budget * 0.55)] * n,
                      constraints=[{"type": "eq", "fun": lambda a: np.sum(a) - budget}],
                      options={"maxiter": 500, "ftol": 1e-8})
    if not result.success:
        raise RuntimeError(f"Budget optimization failed: {result.message}")
    current_rx = predict_alloc(current)
    optimized_rx = predict_alloc(result.x)
    zero_media = x0_panel.tail(13).mean().to_frame().T
    zero_media[SPEND_COLS] = 0.0
    zero_media["baseline_demand"] = baseline
    zero_media["time_index"] = time_index
    baseline_rx = float(model.predict(zero_media)[0])

    # Estimate channel-level incremental prescriptions by a one-channel-at-a-time
    # counterfactual. The final row reports the full plan outcome and avoids implying
    # that channel-level marginal contributions are additive under correlated media.
    rows = []
    for i, (key, label) in enumerate(CHANNELS.items()):
        before_only = np.zeros(n); before_only[i] = current[i]
        after_only = np.zeros(n); after_only[i] = result.x[i]
        before_increment = max(0.0, predict_alloc(before_only) - baseline_rx)
        after_increment = max(0.0, predict_alloc(after_only) - baseline_rx)
        lift = (after_increment / before_increment - 1) * 100 if before_increment else 0.0
        rows.append({"channel": label, "current_spend_pct": current[i] / budget * 100,
                     "optimized_spend_pct": result.x[i] / budget * 100,
                     "predicted_rx_before": baseline_rx + before_increment,
                     "predicted_rx_after": baseline_rx + after_increment,
                     "incremental_rx_lift_pct": lift, "row_type": "channel"})
    total_before_increment = max(0.0, current_rx - baseline_rx)
    total_after_increment = max(0.0, optimized_rx - baseline_rx)
    total_lift = (total_after_increment / total_before_increment - 1) * 100 if total_before_increment else 0.0
    rows.append({"channel": "Total plan", "current_spend_pct": 100.0,
                 "optimized_spend_pct": 100.0, "predicted_rx_before": current_rx,
                 "predicted_rx_after": optimized_rx, "incremental_rx_lift_pct": total_lift,
                 "row_type": "total", "budget_total": budget,
                 "baseline_predicted_rx": baseline_rx})
    return pd.DataFrame(rows)


def make_charts(panel, roi, allocation, metrics):
    ASSETS.mkdir(exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(panel.week_start, panel.prescriptions, label="Observed prescriptions", lw=1.8)
    ax.plot(panel.week_start, panel.baseline_demand, label="Baseline demand", lw=1.5)
    ax.set(title="Weekly prescriptions and baseline demand", xlabel="Week", ylabel="Prescriptions")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(ASSETS / "weekly_demand.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ordered = roi.sort_values("prescriptions_per_dollar")
    ax.barh(ordered.channel, ordered.prescriptions_per_dollar, color="#2b7a78")
    ax.set(title="Modeled channel efficiency", xlabel="Incremental prescriptions per spend unit", ylabel="")
    fig.tight_layout(); fig.savefig(ASSETS / "channel_roi.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.2))
    channel_rows = allocation[allocation.row_type == "channel"]
    ax.bar(channel_rows.channel, channel_rows.optimized_spend_pct, color="#e07a5f")
    ax.set(title="Optimized weekly budget allocation", ylabel="Share of fixed budget (%)", xlabel="")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout(); fig.savefig(ASSETS / "optimized_allocation.png", dpi=180); plt.close(fig)


def run(data_path: Path = DATA_PATH):
    panel = load_sql_panel(data_path)
    model, _, metrics, split = fit_model(panel)
    roi = channel_roi(model, panel)
    allocation = optimize_budget(model, panel)
    make_charts(panel, roi, allocation, metrics)
    coef = model[-1].coef_
    feature_names = list(transform_media(panel).columns) + ["baseline_demand", "time_index"]
    coefficients = dict(zip(feature_names, coef))
    outcome = allocation[allocation.row_type == "total"].iloc[0]
    result = {"metrics": metrics, "train_weeks": split, "test_weeks": len(panel)-split,
              "channel_roi": roi.to_dict("records"), "optimization": outcome.to_dict(),
              "model_coefficients": coefficients}
    print(f"Holdout R²: {metrics['r2']:.3f} | MAPE: {metrics['mape']:.1%}")
    print("\nChannel ROI proxy (incremental prescriptions / spend unit):")
    print(roi.to_string(index=False, formatters={"prescriptions_per_dollar": "{:.5f}".format}))
    print("\nBefore vs. After Budget Reallocation (fixed weekly budget):")
    display = allocation[["channel", "current_spend_pct", "optimized_spend_pct",
                          "predicted_rx_before", "predicted_rx_after", "incremental_rx_lift_pct"]].copy()
    display.columns = ["Channel", "Current Spend %", "Optimized Spend %",
                       "Predicted Weekly Prescriptions (Before)",
                       "Predicted Weekly Prescriptions (After)", "% Lift in Incremental Prescriptions"]
    print(display.to_string(index=False, formatters={
        "Current Spend %": "{:.1f}%".format, "Optimized Spend %": "{:.1f}%".format,
        "Predicted Weekly Prescriptions (Before)": "{:,.0f}".format,
        "Predicted Weekly Prescriptions (After)": "{:,.0f}".format,
        "% Lift in Incremental Prescriptions": "{:+.1f}%".format}))
    opt = result["optimization"]
    print(f"Same fixed weekly budget: {opt['budget_total']:,.0f} spend units")
    print(f"Charts saved in {ASSETS}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    args = parser.parse_args()
    run(args.data)
