"""
Smartphone Returns Dataset Generator
------------------------------------
This script creates a synthetic but realistic dataset for machine learning experiments.
It generates phone purchase records with features like brand, condition, specs, price,
and a target label (`returned`) indicating whether the phone was returned.
"""

# -------------------------
# Imports
# -------------------------
import numpy as np          # For fast numerical computations and random sampling
import pandas as pd         # For handling tabular data
from pathlib import Path    # For OS-agnostic file paths

# -------------------------
# Random Seed for Reproducibility
# -------------------------
# Setting the seed ensures you get the SAME dataset every time you run this script.
rng = np.random.default_rng(42)

# -------------------------
# Output Path
# -------------------------
# Save the generated CSV in the same directory as this script
OUT = Path(__file__).parent / "smartphone_returns.csv"

# -------------------------
# Define Categorical Pools (Enums)
# -------------------------
# Arrays for brands, conditions, RAM sizes, storage sizes, and carriers
brands = np.array(["Apple", "Samsung", "Google", "OnePlus", "Xiaomi"])
conditions = np.array(["New", "OpenBox", "Refurbished"])
ram_gb_choices = np.array([6, 8, 12, 16])
storage_gb_choices = np.array([64, 128, 256, 512])
carriers = np.array(["Unlocked", "Verizon", "AT&T", "T-Mobile"])

# -------------------------
# Number of Samples
# -------------------------
N = 5000  # Total rows to generate

# -------------------------
# Randomly Sample Categorical Features with Realistic Probabilities
# -------------------------
# Brand distribution: Apple and Samsung dominate
brand = rng.choice(brands, N, p=[0.36, 0.32, 0.14, 0.10, 0.08])
# Most phones are new, some open box, few refurbished
condition = rng.choice(conditions, N, p=[0.70, 0.20, 0.10])
# Mid-range RAM is most common
ram_gb = rng.choice(ram_gb_choices, N, p=[0.20, 0.45, 0.25, 0.10])
# Popular storage: 128 GB, followed by 256 GB
storage_gb = rng.choice(storage_gb_choices, N, p=[0.10, 0.40, 0.35, 0.15])
# Most phones are unlocked, carriers share the rest
carrier = rng.choice(carriers, N, p=[0.55, 0.15, 0.15, 0.15])

# -------------------------
# Generate Numeric Features
# -------------------------
# Prices are normally distributed around $850, clipped to $200-$2000
price = rng.normal(850, 220, N).clip(200, 2000)
# Discounts average $80, capped between $0 and $600
usd_discount = rng.normal(80, 60, N).clip(0, 600)
# User ratings are mostly high, capped at 5 stars
user_rating = rng.normal(4.4, 0.5, N).clip(1.0, 5.0)
# Poisson distribution for number of support tickets
num_support_tickets_30d = rng.poisson(0.6, N).clip(0, 10)
# Days since purchase: 1 to 119 days
days_since_purchase = rng.integers(1, 120, N)
# Expedited shipping is chosen ~30% of the time
expedited_shipping = rng.choice([0, 1], N, p=[0.7, 0.3])

# -------------------------
# Calculate "Propensity to Return" (Business Logic)
# -------------------------
# Base return probability
base = 0.08

# Brand-specific biases: Google and Xiaomi have slightly higher return rates
brand_bias = (
    np.where(brand == "Google", 0.03, 0.0) +
    np.where(brand == "Xiaomi", 0.02, 0.0)
)

# Condition-specific biases: Refurbished > OpenBox > New
condition_bias = (
    np.where(condition == "Refurbished", 0.07, 0.0) +
    np.where(condition == "OpenBox", 0.03, 0.0)
)

# Price bias: cheaper phones slightly more likely to be returned
price_bias = np.clip((1200 - price) / 3000, -0.05, 0.06)

# Rating bias: lower ratings increase chance of return
rating_bias = np.clip((4.0 - user_rating) / 5.0, 0.0, 0.10)

# Support bias: more tickets → higher return probability
support_bias = np.clip(num_support_tickets_30d * 0.02, 0.0, 0.2)

# Shipping bias: expedited shipping slightly increases returns
shipping_bias = np.where(expedited_shipping == 1, 0.01, 0.0)

# -------------------------
# Combine All Biases into Final Propensity
# -------------------------
propensity = (
    base +
    brand_bias +
    condition_bias +
    price_bias +
    rating_bias +
    support_bias +
    shipping_bias
)

# Clip final probability between 1% and 60%
propensity = np.clip(propensity, 0.01, 0.60)

# -------------------------
# Simulate Return Labels
# -------------------------
# Use binomial sampling to decide if a phone was returned
returned = rng.binomial(1, propensity)

# -------------------------
# Assemble Final DataFrame
# -------------------------
frame = pd.DataFrame({
    "brand": brand,
    "condition": condition,
    "ram_gb": ram_gb,
    "storage_gb": storage_gb,
    "carrier": carrier,
    "price": price.round(2),
    "usd_discount": usd_discount.round(2),
    "user_rating": user_rating.round(2),
    "num_support_tickets_30d": num_support_tickets_30d,
    "days_since_purchase": days_since_purchase,
    "expedited_shipping": expedited_shipping,
    "returned": returned,
})

# -------------------------
# Save CSV to Disk
# -------------------------
frame.to_csv(OUT, index=False)

# -------------------------
# Print Quick Stats
# -------------------------
print(
    f"Wrote {OUT} with shape {frame.shape} | "
    f"return rate={frame['returned'].mean():.2%}"
)
