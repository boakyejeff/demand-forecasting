"""
Generate Synthetic Retail Demand Data
Author: Jeffrey Appiagyei | GitHub: boakyejeff
"""

import numpy as np
import pandas as pd
from pathlib import Path


def generate_demand_data(
    n_days: int = 1095,
    n_products: int = 50,
    start_date: str = "2023-01-01",
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic retail demand data with realistic patterns.

    Args:
        n_days: Number of days to generate (default 1095 = 3 years).
        n_products: Number of unique products.
        start_date: Start date for the time series.
        seed: Random seed for reproducibility.

    Returns:
        DataFrame with columns: date, product_id, demand, price, promotion,
        is_holiday, day_of_week, month, year.
    """
    np.random.seed(seed)

    dates = pd.date_range(start=start_date, periods=n_days, freq="D")
    products = [f"PROD_{i:03d}" for i in range(1, n_products + 1)]

    records = []
    for product_id in products:
        base_demand = np.random.uniform(20, 80)
        trend = np.random.uniform(-0.01, 0.03)

        for i, date in enumerate(dates):
            yearly_season = 10 * np.sin(2 * np.pi * date.dayofyear / 365.25)
            weekly_pattern = 5 * np.sin(2 * np.pi * date.dayofweek / 7)

            noise = np.random.normal(0, 3)
            demand = max(0, base_demand + trend * i + yearly_season + weekly_pattern + noise)

            price = round(np.random.uniform(5, 50), 2)
            promotion = int(np.random.random() < 0.15)

            is_holiday = int(
                date.month == 12 and date.day in [24, 25, 26, 31]
                or (date.month == 1 and date.day == 1)
                or (date.month == 7 and date.day == 4)
            )

            records.append(
                {
                    "date": date,
                    "product_id": product_id,
                    "demand": round(demand),
                    "price": price,
                    "promotion": promotion,
                    "is_holiday": is_holiday,
                    "day_of_week": date.dayofweek,
                    "month": date.month,
                    "year": date.year,
                }
            )

    df = pd.DataFrame(records)
    return df


def main():
    output_dir = Path(__file__).parent / "data"
    output_dir.mkdir(exist_ok=True)

    print("Generating synthetic demand data...")
    df = generate_demand_data()

    output_path = output_dir / "demand.csv"
    df.to_csv(output_path, index=False)

    print(f"Saved {len(df):,} records to {output_path}")
    print(f"Products: {df['product_id'].nunique()}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"\nSample statistics:")
    print(df[["demand", "price"]].describe().round(2))


if __name__ == "__main__":
    main()
