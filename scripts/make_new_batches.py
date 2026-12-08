"""Generate two batches of "new customers" to try predictions and drift checks.

- new_customers.csv: same kind of customers as the training data (expect: stable).
- new_customers_drifted.csv: a newer customer base: short tenure, higher prices,
  mostly monthly contracts and a contract type the model has never seen
  (expect: significant drift).

Both files include the true churn column, so the app also reports live accuracy.

Usage:  python scripts/make_new_batches.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "datasets" / "sample"


def batch(n: int, seed: int, drifted: bool) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    if drifted:
        tenure = rng.integers(1, 13, n)
        monthly = np.round(rng.normal(90, 15, n).clip(18, 150), 2)
        contract = rng.choice(
            ["Month-to-month", "One year", "Weekly"], n, p=[0.75, 0.1, 0.15]
        )
    else:
        tenure = rng.integers(1, 72, n)
        monthly = np.round(rng.normal(65, 20, n).clip(18, 120), 2)
        contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.2])
    churn_prob = 0.45 - 0.004 * tenure + 0.002 * (monthly - 65)
    churn_prob = churn_prob + np.where(contract == "Two year", -0.1, 0.15)
    churn = rng.random(n) < churn_prob.clip(0.02, 0.9)
    return pd.DataFrame(
        {
            "customer_id": [f"N{seed}{i:05d}" for i in range(n)],
            "tenure_months": tenure,
            "monthly_charges": monthly,
            "total_charges": np.round(tenure * monthly, 2),
            "contract": contract,
            "paperless_billing": rng.choice(["Yes", "No"], n),
            "country": "DE",
            "churn": np.where(churn, "Yes", "No"),
        }
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, drifted in [("new_customers.csv", False), ("new_customers_drifted.csv", True)]:
        df = batch(200, 7 if not drifted else 8, drifted)
        df.to_csv(OUT / name, index=False)
        print(f"Wrote {len(df)} rows to {OUT / name}")


if __name__ == "__main__":
    main()
