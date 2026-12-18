"""AdaptPrice Phase 2: Product-Day Aggregation & Feature Engineering Pipeline.

Reads the Phase 1 cleaned transaction dataset (`Data/processed/cleaned_retail_data.csv`),
aggregates transactions to the product-day (`stock_code`, `date`) level, engineers
leak-free calendar, historical demand, price, and product features, adds clearly
labelled simulated business variables (`sim_*`) driven by `config.py`, assigns
a chronological train/test split, and saves:
  - Data/processed/product_daily_features.csv

Usage:
    python src/feature_engineering.py
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Allow running directly via `python src/feature_engineering.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


def load_cleaned_transactions(path: Path = config.CLEANED_DATA_PATH) -> pd.DataFrame:
    """Load the cleaned transaction-level dataset produced in Phase 1."""
    if not path.exists():
        raise FileNotFoundError(
            f"Cleaned transaction data not found at {path}. "
            "Run Phase 1 (`python src/data_cleaning.py`) first."
        )
    df = pd.read_csv(
        path,
        parse_dates=["invoice_date"],
        dtype={"invoice_no": str, "stock_code": str, "description": str, "country": str},
    )
    df["customer_id"] = pd.to_numeric(df["customer_id"], errors="coerce").astype("Int64")
    return df


def aggregate_product_daily(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate transactions to product-day level strictly by `stock_code`.

    Grouping by `stock_code` (never `description`) avoids splitting a single SKU
    whose wording changed over time.
    """
    df = cleaned_df.copy()
    df["date"] = df["invoice_date"].dt.normalize()

    daily_df = (
        df.groupby(["stock_code", "date"], sort=True)
        .agg(
            daily_quantity=("quantity", "sum"),
            daily_revenue=("revenue", "sum"),
            avg_price=("unit_price", "mean"),
            median_price=("unit_price", "median"),
            num_transactions=("invoice_no", "size"),
            num_unique_customers=("customer_id", "nunique"),
            has_wholesale_order=("is_qty_outlier_iqr", "any"),
        )
        .reset_index()
    )

    daily_df["daily_quantity"] = daily_df["daily_quantity"].astype(int)
    daily_df["daily_revenue"] = daily_df["daily_revenue"].round(4)
    daily_df["avg_price"] = daily_df["avg_price"].round(4)
    daily_df["median_price"] = daily_df["median_price"].round(4)
    daily_df["num_transactions"] = daily_df["num_transactions"].astype(int)
    daily_df["num_unique_customers"] = daily_df["num_unique_customers"].astype(int)
    daily_df["has_wholesale_order"] = daily_df["has_wholesale_order"].astype(bool)

    return daily_df.sort_values(["stock_code", "date"]).reset_index(drop=True)


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar & seasonality indicators derived purely from `date`."""
    out = df.copy()
    dt = out["date"]
    out["day_of_week"] = dt.dt.dayofweek.astype(int)          # 0=Mon .. 6=Sun
    out["day_of_month"] = dt.dt.day.astype(int)               # 1..31
    out["month"] = dt.dt.month.astype(int)                    # 1..12
    out["quarter"] = dt.dt.quarter.astype(int)                # 1..4
    out["year"] = dt.dt.year.astype(int)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["is_month_end"] = dt.dt.is_month_end.astype(int)
    return out


def add_historical_demand_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly past-only lag and calendar-time rolling demand features.

    Anti-leakage design:
    - `sales_lag_1`: previous active sale's quantity (`shift(1)`), NaN on a
      product's first observed date (no fabricated pre-history).
    - `prev_7d_sales` / `prev_14d_sales`: sum of units sold strictly in the
      calendar windows [t - 7d, t - 1d] and [t - 14d, t - 1d] (`closed='left'`).
      On day 1 of a product's history these remain NaN. Once a product has prior
      history (`elapsed_days > 0`), an empty trailing window truthfully equals 0.
    - `rolling_avg_7d` / `rolling_avg_14d`: true daily average rate over the
      available trailing calendar window (`prev_Wd_sales / min(elapsed_days, W)`),
      so slow-moving products are not overstated.
    """
    out = df.sort_values(["stock_code", "date"]).reset_index(drop=True)
    grouped = out.groupby("stock_code", sort=False)

    # Previous observed sales day quantity and calendar gap
    out["sales_lag_1"] = grouped["daily_quantity"].shift(1)
    prev_date = grouped["date"].shift(1)
    out["days_since_prev_sale"] = (out["date"] - prev_date).dt.days

    # Elapsed calendar days since each product's first observed sale
    first_date = grouped["date"].transform("first")
    elapsed_days = (out["date"] - first_date).dt.days

    # Strictly past calendar-time rolling sums using closed='left' (excludes day t)
    indexed = out.set_index("date")
    for window in config.ROLLING_WINDOWS_DAYS:
        roll_sum = (
            indexed.groupby("stock_code", sort=False)["daily_quantity"]
            .rolling(f"{window}D", closed="left")
            .sum()
            .reset_index(level=0, drop=True)
            .to_numpy()
        )
        # Preserve NaN on day 1 (no history exists); for elapsed_days >= 1,
        # an empty trailing window means 0 observed sales during that past window.
        roll_sum_clean = np.where(elapsed_days == 0, np.nan, np.nan_to_num(roll_sum, nan=0.0))
        denom = np.where(elapsed_days == 0, np.nan, np.minimum(elapsed_days, window))
        roll_avg = roll_sum_clean / denom

        out[f"prev_{window}d_sales"] = np.round(roll_sum_clean, 4)
        out[f"rolling_avg_{window}d"] = np.round(roll_avg, 4)

    return out


def add_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute past-only price reference features and price change percentage.

    Uses strictly historical prices (`shift(1)` / expanding past median) so
    future test-period prices never leak into earlier rows.
    """
    out = df.sort_values(["stock_code", "date"]).reset_index(drop=True)
    grouped = out.groupby("stock_code", sort=False)

    out["prev_avg_price"] = grouped["avg_price"].shift(1).round(4)

    # Expanding historical median of past avg_price (strictly before current date)
    shifted_price = grouped["avg_price"].shift(1)
    out["hist_median_price"] = (
        shifted_price.groupby(out["stock_code"], sort=False)
        .expanding()
        .median()
        .reset_index(level=0, drop=True)
        .round(4)
    )

    # Percentage price change relative to previous observed average price
    out["price_change_pct"] = np.where(
        out["prev_avg_price"].notna() & (out["prev_avg_price"] > 0),
        ((out["avg_price"] - out["prev_avg_price"]) / out["prev_avg_price"]) * 100.0,
        np.nan,
    )
    out["price_change_pct"] = out["price_change_pct"].round(4)
    return out


def add_product_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly expanding (past-only) product-level historical summaries.

    Every metric uses observations strictly prior to `date` so there is zero
    target leakage into day `t` or across the chronological train/test boundary.
    """
    out = df.sort_values(["stock_code", "date"]).reset_index(drop=True)
    grouped = out.groupby("stock_code", sort=False)

    # Count of strictly prior active sales days (0 on day 1 -> NaN for past stats)
    past_active_days = grouped.cumcount()

    # Strictly prior cumulative totals via (cumsum - current_row)
    cum_qty_prior = grouped["daily_quantity"].cumsum() - out["daily_quantity"]
    cum_rev_prior = grouped["daily_revenue"].cumsum() - out["daily_revenue"]
    cum_tx_prior = grouped["num_transactions"].cumsum() - out["num_transactions"]

    has_history = past_active_days > 0
    out["hist_avg_demand"] = np.where(
        has_history, cum_qty_prior / np.where(has_history, past_active_days, 1), np.nan
    )
    out["hist_avg_demand"] = out["hist_avg_demand"].round(4)

    out["hist_total_revenue"] = np.where(has_history, cum_rev_prior, np.nan)
    out["hist_total_revenue"] = out["hist_total_revenue"].round(4)

    out["hist_num_transactions"] = np.where(has_history, cum_tx_prior, np.nan)

    # Product sales frequency = prior active sales days / elapsed calendar days
    first_date = grouped["date"].transform("first")
    elapsed_days = (out["date"] - first_date).dt.days
    out["product_sales_frequency"] = np.where(
        elapsed_days > 0, past_active_days / np.where(elapsed_days > 0, elapsed_days, 1), np.nan
    )
    out["product_sales_frequency"] = out["product_sales_frequency"].round(4)

    return out


def add_chronological_split(
    df: pd.DataFrame, split_date: str = config.TRAIN_TEST_SPLIT_DATE
) -> pd.DataFrame:
    """Assign chronological train/test labels based on `config.TRAIN_TEST_SPLIT_DATE`."""
    out = df.copy()
    cutoff = pd.Timestamp(split_date)
    out["dataset_split"] = np.where(out["date"] < cutoff, "train", "test")
    return out


def add_simulated_business_variables(df: pd.DataFrame) -> pd.DataFrame:
    """Generate clearly labelled, reproducible simulated business variables (`sim_*`).

    IMPORTANT: These columns are synthetic approximations configured in `config.py`
    because the UCI Online Retail II dataset does not contain actual unit costs,
    inventory balances, or competitor prices. They MUST NOT be interpreted as
    historical facts.

    Anti-leakage guarantee:
    - `sim_unit_cost` uses each SKU's training-period median price (falling back
      to first observed price for test-only cold-start SKUs).
    - `sim_available_inventory` scales from past-only demand (`rolling_avg_14d`
      or `hist_avg_demand`, never day-t `daily_quantity`).
    - `sim_competitor_price` references `hist_median_price` (falling back to
      day-t `avg_price` only on a SKU's very first day).
    """
    out = df.sort_values(["stock_code", "date"]).reset_index(drop=True)
    rng = np.random.default_rng(config.SIMULATION_RANDOM_SEED)

    # 1. Reproducible per-SKU assumed gross margin & estimated unit cost
    unique_skus = np.sort(out["stock_code"].unique())
    sku_margins = np.clip(
        rng.normal(
            loc=config.SIM_GROSS_MARGIN_MEAN,
            scale=config.SIM_GROSS_MARGIN_STD,
            size=len(unique_skus),
        ),
        config.SIM_GROSS_MARGIN_MIN,
        config.SIM_GROSS_MARGIN_MAX,
    )
    margin_map = pd.Series(np.round(sku_margins, 4), index=unique_skus)

    # Training-only median price per SKU (fallback: first observed price for cold-start test SKUs)
    train_median_price = (
        out.loc[out["dataset_split"] == "train"]
        .groupby("stock_code")["avg_price"]
        .median()
    )
    first_obs_price = out.groupby("stock_code")["avg_price"].first()
    base_price_map = first_obs_price.copy()
    base_price_map.update(train_median_price)

    out["sim_assumed_margin"] = out["stock_code"].map(margin_map).astype(float)
    sku_base_price = out["stock_code"].map(base_price_map).astype(float)
    out["sim_unit_cost"] = np.round(sku_base_price * (1.0 - out["sim_assumed_margin"]), 4)

    # 2. Reproducible simulated daily opening inventory (past demand * days of cover)
    past_demand_proxy = np.where(
        out["rolling_avg_14d"].notna() & (out["rolling_avg_14d"] > 0),
        out["rolling_avg_14d"],
        np.where(
            out["hist_avg_demand"].notna() & (out["hist_avg_demand"] > 0),
            out["hist_avg_demand"],
            config.SIM_INVENTORY_DEFAULT_DEMAND,
        ),
    )
    days_of_cover = rng.uniform(
        low=config.SIM_INVENTORY_DAYS_COVER_MIN,
        high=config.SIM_INVENTORY_DAYS_COVER_MAX,
        size=len(out),
    )
    out["sim_available_inventory"] = np.maximum(
        config.SIM_INVENTORY_MIN_UNITS,
        np.round(past_demand_proxy * days_of_cover),
    ).astype(int)

    # 3. Reproducible simulated competitor reference price
    ref_price = np.where(out["hist_median_price"].notna(), out["hist_median_price"], out["avg_price"])
    comp_ratio = np.clip(
        rng.normal(
            loc=config.SIM_COMPETITOR_RATIO_MEAN,
            scale=config.SIM_COMPETITOR_RATIO_STD,
            size=len(out),
        ),
        config.SIM_COMPETITOR_RATIO_MIN,
        config.SIM_COMPETITOR_RATIO_MAX,
    )
    out["sim_competitor_price"] = np.round(np.maximum(0.01, ref_price * comp_ratio), 4)
    out["sim_price_vs_competitor_ratio"] = np.round(
        out["avg_price"] / out["sim_competitor_price"], 4
    )

    return out


def build_product_daily_features(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Run all Phase 2 aggregation and feature engineering stages in sequence."""
    daily_df = aggregate_product_daily(cleaned_df)
    daily_df = add_calendar_features(daily_df)
    daily_df = add_historical_demand_features(daily_df)
    daily_df = add_price_features(daily_df)
    daily_df = add_product_features(daily_df)
    daily_df = add_chronological_split(daily_df)
    daily_df = add_simulated_business_variables(daily_df)

    # Arrange columns in explicit documented order
    ordered_cols = (
        config.IDENTIFIER_COLUMNS
        + [config.TARGET_COLUMN]
        + config.NON_FEATURE_OBSERVED_COLUMNS
        + config.MODEL_FEATURE_COLUMNS
    )
    return daily_df[ordered_cols]


def run_feature_engineering(
    cleaned_path: Path = config.CLEANED_DATA_PATH,
    output_path: Path = config.PRODUCT_DAILY_FEATURES_PATH,
) -> pd.DataFrame:
    """Execute end-to-end Phase 2 feature engineering and save CSV output."""
    print(f"[AdaptPrice Phase 2] Loading Phase 1 cleaned data: {cleaned_path}")
    cleaned_df = load_cleaned_transactions(cleaned_path)
    print(f"  - Loaded {len(cleaned_df):,} cleaned transactions")

    print("[AdaptPrice Phase 2] Aggregating product-day records & engineering features...")
    features_df = build_product_daily_features(cleaned_df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_csv(output_path, index=False)

    train_cnt = int((features_df["dataset_split"] == "train").sum())
    test_cnt = int((features_df["dataset_split"] == "test").sum())
    print(f"\n[AdaptPrice Phase 2] Saved product-day features -> {output_path}")
    print(f"  - Total product-day rows : {len(features_df):,}")
    print(f"  - Total columns          : {features_df.shape[1]}")
    print(f"  - Unique SKUs            : {features_df['stock_code'].nunique():,}")
    print(f"  - Date coverage          : {features_df['date'].min().date()} -> {features_df['date'].max().date()}")
    print(f"  - Chronological split    : train={train_cnt:,} ({100*train_cnt/len(features_df):.1f}%) | test={test_cnt:,} ({100*test_cnt/len(features_df):.1f}%) [cutoff: {config.TRAIN_TEST_SPLIT_DATE}]")
    return features_df


if __name__ == "__main__":
    run_feature_engineering()
