
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(
    "data/processed/inventory_projection.csv",
    parse_dates=["order_date"]
)

risk = pd.read_csv(
    "data/processed/inventory_risk.csv"
).iloc[0]

plt.figure(figsize=(12, 6))

plt.plot(
    df["order_date"],
    df["projected_inventory"],
    label="Projected inventory",
    linewidth=2
)

plt.axhline(
    y=risk["reorder_point"],
    linestyle="--",
    label="Reorder point"
)

plt.axhline(
    y=0,
    linestyle=":",
    label="Stock depletion"
)

plt.fill_between(
    df["order_date"],
    df["projected_inventory"],
    alpha=0.15
)

plt.title(
    "OpsPilot AI - Inventory Risk Projection"
)

plt.xlabel("Date")
plt.ylabel("Inventory units")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "data/processed/inventory_risk.png",
    dpi=150
)

plt.show()
