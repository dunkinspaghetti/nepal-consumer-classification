"""Synthetic customer-transaction dataset for Act 3 / AFS RFM customer segmentation.

Generates 500 synthetic customers across 5 latent behavioral archetypes:
1. Budget Builder (low spend, low frequency)
2. Growth Aspirant (moderate spend, rising frequency)
3. Stable Provider (steady frequency & spend)
4. Practical Achiever (high spend, moderate frequency)
5. Premium Seeker (high frequency, high spend)

Schema matches the AFS RFM bundle's exact 5-field input (see
RFM MODEL Schema Reference.md, Sheet 2 cols A-E), plus the derived
R/F/M fields Act 3 clusters on, plus `archetype` as the synthetic
generation ground truth (analogous to NCCS's wqnt/nccs_grade — a way
to check whether discovered clusters recover real structure). This
dataset is AFS retail customers only; it carries no NCCS household-survey
fields (education/durables/wqnt/nccs_grade do not belong on a synthetic
retail customer and were removed 2026-07-28 — see 26.01-nccs-classifier.md
Act 3 review).

- Customer ID, Customer Name, Last Purchase Date, Total Purchases, Total Revenue
- Recency (days since last purchase), Frequency (= Total Purchases), Monetary (= Total Revenue)
- archetype (ground truth generation label: Budget Builder, Growth Aspirant, etc.)
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

RNG_SEED = 42
TODAY = datetime(2026, 7, 24)

# (name, count, recency_mu/sd, freq_mu/sd, mon_mu/sd)
ARCHETYPE_SPECS = [
    ("Budget Builder", 100, (210, 45), (2.0, 0.8), (350, 120)),
    ("Growth Aspirant", 100, (35, 15), (6.0, 1.8), (1800, 450)),
    ("Stable Provider", 100, (65, 25), (9.0, 2.5), (3500, 800)),
    ("Practical Achiever", 100, (85, 30), (5.0, 1.5), (5500, 1200)),
    ("Premium Seeker", 100, (20, 8), (18.0, 4.0), (9500, 1800)),
]


def generate(seed: int = RNG_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    cust_n = 0

    for name, n, (rec_mu, rec_sd), (freq_mu, freq_sd), (mon_mu, mon_sd) in ARCHETYPE_SPECS:
        recency = rng.normal(rec_mu, rec_sd, n).clip(1, 700).round().astype(int)
        frequency = rng.normal(freq_mu, freq_sd, n).clip(1, None).round().astype(int)
        monetary = rng.normal(mon_mu, mon_sd, n).clip(50, None).round(2)

        for i in range(n):
            cust_n += 1
            last_date = (TODAY - timedelta(days=int(recency[i]))).strftime("%d/%m/%Y")
            rows.append({
                "Customer ID": f"C-{cust_n:04d}",
                "Customer Name": f"Customer {cust_n}",
                "Last Purchase Date": last_date,
                "Total Purchases": int(frequency[i]),
                "Total Revenue": float(monetary[i]),
                "Recency": int(recency[i]),
                "Frequency": int(frequency[i]),
                "Monetary": float(monetary[i]),
                "archetype": name,
            })

    df = pd.DataFrame(rows)
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def demo():
    df = generate()
    assert len(df) == 500
    assert df["Customer ID"].is_unique
    assert list(df.columns) == [
        "Customer ID", "Customer Name", "Last Purchase Date",
        "Total Purchases", "Total Revenue", "Recency", "Frequency",
        "Monetary", "archetype",
    ]
    print(df.head())
    print(f"\nSuccessfully generated {len(df)} synthetic customer records.")
    print(df["archetype"].value_counts())


if __name__ == "__main__":
    demo()
