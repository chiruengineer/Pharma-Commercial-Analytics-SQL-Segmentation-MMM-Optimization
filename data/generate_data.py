"""Generate a reproducible, synthetic weekly pharmaceutical commercial panel."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


CHANNELS = {
    "field_rep": ("Field Rep Detailing", 0.43, 0.72),
    "digital": ("Digital Campaigns", 0.24, 0.46),
    "conference": ("Medical Conferences", 0.19, 0.32),
    "email": ("Email Outreach", 0.14, 0.22),
}
REGIONS = {"Northeast": 1.12, "Midwest": 0.96, "South": 1.04, "West": 1.09, "Central": 0.88}
TIERS = {"Tier 1": 1.65, "Tier 2": 1.00, "Tier 3": 0.56}
BRANDS = {"Cardiovex": 1.16, "Neurovia": 0.91, "Glycora": 1.02}


def generate(output: Path, seed: int = 42, start: str = "2023-01-02", weeks: int = 104) -> pd.DataFrame:
    """Create physician-brand-week observations with seasonal demand and diminishing channel response."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start, periods=weeks, freq="W-MON")
    records: list[dict] = []
    physician_profiles = {}
    for region in REGIONS:
        for tier in TIERS:
            for n in range(1, 13):
                physician_profiles[(region, tier, n)] = float(rng.lognormal(0, 0.18))

    for wi, date in enumerate(dates):
        seasonal = 1 + 0.095 * np.sin(2 * np.pi * (date.isocalendar().week - 3) / 52)
        winter_lift = 1.0 + (0.035 if date.month in (11, 12, 1, 2) else 0.0)
        for (region, tier, physician_n), physician_factor in physician_profiles.items():
            physician_id = f"{region[:3].upper()}-{tier[-1]}-{physician_n:02d}"
            for brand, brand_factor in BRANDS.items():
                # Correlated but varied investments by physician, brand, and week.
                channel_spends = {}
                for key, (_, mean, _) in CHANNELS.items():
                    active = rng.random() < (0.66 if key != "conference" else 0.17)
                    channel_spends[key] = float(rng.gamma(2.0, mean * 72) if active else 0.0)
                baseline = (19 + 14 * TIERS[tier]) * REGIONS[region] * brand_factor * physician_factor * seasonal * winter_lift
                channel_lift = sum(
                    coeff * np.log1p(channel_spends[key] / 38.0)
                    for key, (_, _, coeff) in CHANNELS.items()
                )
                # Smooth adoption drift, bounded and shared across products.
                trend = 1 + 0.00075 * wi
                rx = max(0.0, baseline * trend * (1 + channel_lift) + rng.normal(0, 5.0 + baseline * 0.075))
                row = {
                    "week_start": date.date().isoformat(), "region": region,
                    "physician_id": physician_id, "physician_tier": tier,
                    "brand": brand, "baseline_demand": round(float(baseline * trend), 3),
                    "prescriptions": round(float(rx), 3),
                }
                for key, (label, _, _) in CHANNELS.items():
                    spend = channel_spends[key]
                    row[f"{key}_spend"] = round(spend, 2)
                    row[f"{key}_activity"] = int(spend > 0)
                records.append(row)
    df = pd.DataFrame.from_records(records)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("pharma_commercial_data.csv"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weeks", type=int, default=104)
    args = parser.parse_args()
    frame = generate(args.output, seed=args.seed, weeks=args.weeks)
    print(f"Wrote {len(frame):,} rows to {args.output}")
