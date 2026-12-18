"""Cached data loading and business calculation wrappers for the AdaptPrice dashboard.

All heavy model/CSV loads are cached with Streamlit (`@st.cache_resource` and
`@st.cache_data`) so user interactions never reload or retrain the Phase 3 model.
All pricing, simulation, and demand calculations delegate directly to the Phase 3–4
modules (`src/predict_demand.py`, `src/pricing_optimizer.py`, `src/pricing_simulator.py`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.predict_demand import load_demand_artifacts
from src.pricing_optimizer import (
    build_product_snapshot,
    evaluate_price_grid,
    generate_candidate_price_grid,
    optimize_product_price,
)
from src.pricing_simulator import simulate_pricing_scenario
from src.train_demand_model import compute_regression_metrics

# Configurable market event presets (explicitly simulated scenarios, NOT new ML models)
MARKET_EVENT_PRESETS: dict[str, dict[str, object]] = {
    "Base Case": {
        "label": "Base Case",
        "demand_multiplier": 1.00,
        "inventory_multiplier": 1.00,
        "description": "Default simulated inventory and baseline demand multiplier (1.00x).",
    },
    "Festival Sale": {
        "label": "Festival Sale",
        "demand_multiplier": 1.35,
        "inventory_multiplier": 1.00,
        "description": "Simulated holiday / promotional surge (+35% demand multiplier).",
    },
    "Low Stock": {
        "label": "Low Stock",
        "demand_multiplier": 1.00,
        "inventory_multiplier": 0.15,
        "description": "Simulated supply constraint (available inventory reduced to 15% of base).",
    },
    "Demand Drop": {
        "label": "Demand Drop",
        "demand_multiplier": 0.70,
        "inventory_multiplier": 1.00,
        "description": "Simulated off-peak / softer demand scenario (-30% demand multiplier).",
    },
}

# Verified GitHub repository URL from local git remote configuration
GITHUB_REPO_URL = "https://github.com/Zyrus-47/AdaptPrice"
DATASET_SOURCE_URL = "https://archive.ics.uci.edu/dataset/502/online+retail+ii"

# Featured SKUs shown cleanly at the top of selectors (real, diverse Phase 4 sample SKUs)
FEATURED_SKUS = [
    "85123A",  # White Hanging Heart T-Light Holder (high-volume elastic flagship)
    "22423",   # Regency Cakestand 3 Tier (#1 revenue flagship)
    "85099B",  # Jumbo Bag Red Retrospot (high volume)
    "22086",   # Paper Chain Kit 50's Christmas (seasonal elastic)
    "23084",   # Rabbit Night Light (highly elastic)
    "48138",   # Doormat Union Flag (high-ticket elastic)
    "37370",   # Retro Coffee Mugs Assorted (inelastic, low inventory)
    "22501",   # Picnic Basket Wicker Large (inelastic, very low inventory)
    "21584",   # Retrospot Small Tube Matches (insufficient OLS elasticity)
    "22045",   # Spaceboy Gift Wrap (insufficient OLS elasticity)
]


@st.cache_resource(show_spinner=False)
def get_model_artifacts() -> tuple[object, object, dict[str, object]]:
    """Load saved Phase 3 XGBoost model, preprocessor, and metadata once per server."""
    return load_demand_artifacts()


@st.cache_data(show_spinner=False)
def get_product_daily_features() -> pd.DataFrame:
    """Load Phase 2 product-daily feature table once into cache."""
    return pd.read_csv(
        config.PRODUCT_DAILY_FEATURES_PATH,
        parse_dates=["date"],
        dtype={"stock_code": str, "dataset_split": str},
    )


@st.cache_data(show_spinner=False)
def get_trading_dates() -> np.ndarray:
    """Return sorted unique store trading dates."""
    df = get_product_daily_features()
    return np.sort(df["date"].unique())


@st.cache_data(show_spinner=False)
def get_elasticity_table() -> pd.DataFrame:
    """Load Phase 2 product-level price elasticity table."""
    return pd.read_csv(config.PRICE_ELASTICITY_PATH, dtype={"stock_code": str})


@st.cache_data(show_spinner=False)
def get_model_comparison_table() -> pd.DataFrame:
    """Load Phase 3 model comparison metrics CSV."""
    return pd.read_csv(config.MODEL_COMPARISON_PATH)


@st.cache_data(show_spinner=False)
def get_phase3_evaluation_summary() -> dict[str, object]:
    """Load Phase 3 evaluation & SHAP summary JSON (real precomputed values)."""
    path = config.PHASE3_REPORT_DIR / "evaluation_summary.json"
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def get_phase1_eda_metrics() -> dict[str, object]:
    """Load Phase 1 EDA metrics JSON (monthly revenue & seasonality)."""
    path = config.PROJECT_ROOT / "reports" / "phase1_eda" / "eda_metrics.json"
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def get_holdout_predictions() -> pd.DataFrame:
    """Load real Phase 3 holdout test predictions (Sep–Dec 2011) for Demand Forecast page."""
    path = config.PHASE3_REPORT_DIR / "test_predictions.csv.gz"
    return pd.read_csv(
        path,
        usecols=["stock_code", "date", "daily_quantity", "is_zero_sales_day", "pred_best", "pred_baseline", "avg_price"],
        parse_dates=["date"],
        dtype={"stock_code": str},
    )


@st.cache_data(show_spinner=False)
def get_product_catalog() -> pd.DataFrame:
    """Build sorted product lookup catalog joining elasticity metadata and test availability."""
    el = get_elasticity_table().copy()
    holdout_skus = set(get_holdout_predictions()["stock_code"].unique())

    el["product_name"] = el["product_name"].fillna(el["stock_code"]).astype(str).str.strip()
    el["has_holdout_test"] = el["stock_code"].isin(holdout_skus)
    el["is_featured"] = el["stock_code"].isin(FEATURED_SKUS)
    featured_rank = {sku: idx for idx, sku in enumerate(FEATURED_SKUS)}
    el["featured_order"] = el["stock_code"].map(lambda s: featured_rank.get(s, 999))

    el = el.sort_values(
        ["is_featured", "featured_order", "total_revenue"],
        ascending=[False, True, False],
    ).reset_index(drop=True)

    el["display_label"] = el["stock_code"] + " — " + el["product_name"].str.slice(0, 46)
    return el


def get_cached_product_snapshot(stock_code: str) -> dict[str, object]:
    """Build strictly past-only Phase-3-aligned snapshot for one product."""
    features_df = get_product_daily_features()
    elasticity_df = get_elasticity_table()
    trading_dates = get_trading_dates()
    return build_product_snapshot(
        stock_code=stock_code,
        features_df=features_df,
        trading_dates=trading_dates,
        elasticity_df=elasticity_df,
    )


def run_product_pricing_analysis(
    stock_code: str,
    event_name: str = "Base Case",
    custom_price: float | None = None,
    price_range_pct: float = config.DEFAULT_PRICE_RANGE_PCT,
    override_unit_cost: float | None = None,
    override_inventory: float | None = None,
) -> dict[str, object]:
    """Run optimisation + scenario simulation using the real Phase 4 engines.

    Keeps all business calculations cleanly separated from Streamlit UI rendering.
    """
    snapshot = get_cached_product_snapshot(stock_code)
    artifacts = get_model_artifacts()
    preset = MARKET_EVENT_PRESETS.get(event_name, MARKET_EVENT_PRESETS["Base Case"])

    base_inv = float(snapshot["sim_available_inventory"])
    base_cost = float(snapshot["sim_unit_cost"])

    scenario_inv = (
        float(override_inventory)
        if override_inventory is not None
        else max(1.0, round(base_inv * float(preset["inventory_multiplier"])))
    )
    scenario_cost = float(override_unit_cost) if override_unit_cost is not None else base_cost
    demand_mult = float(preset["demand_multiplier"])

    sim_result = simulate_pricing_scenario(
        product_snapshot=snapshot,
        custom_candidate_price=custom_price,
        unit_cost=scenario_cost,
        available_inventory=scenario_inv,
        demand_multiplier=demand_mult,
        price_range_pct=price_range_pct,
        n_grid_points=config.DEFAULT_PRICE_GRID_POINTS,
        artifacts=artifacts,
    )
    sim_result["snapshot"] = snapshot
    sim_result["event_preset"] = preset
    return sim_result


def compute_weekday_profit_heatmap(
    stock_code: str,
    price_range_pct: float = config.DEFAULT_PRICE_RANGE_PCT,
    n_price_points: int = 21,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Compute Candidate Price x Weekday Expected Profit matrix via the real pricing engine.

    Varies `day_of_week` (0=Mon .. 6=Sun) and `is_weekend` on copies of the product's
    snapshot and evaluates each row through `evaluate_price_grid` (XGBoost model +
    simulated cost & inventory).
    """
    snapshot = get_cached_product_snapshot(stock_code)
    artifacts = get_model_artifacts()
    opt = optimize_product_price(
        snapshot,
        price_range_pct=price_range_pct,
        n_grid_points=n_price_points,
        artifacts=artifacts,
    )
    summary = opt["summary"]

    ref_price = float(summary["reference_price"])
    unit_cost = float(summary["sim_unit_cost"])
    inv = float(summary["sim_available_inventory"])
    grid, _, _ = generate_candidate_price_grid(ref_price, price_range_pct=price_range_pct, n_points=n_price_points)

    weekday_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    records = []
    for dow, name in enumerate(weekday_names):
        day_snap = dict(snapshot)
        day_snap["day_of_week"] = dow
        day_snap["is_weekend"] = 1 if dow >= 5 else 0
        cdf = evaluate_price_grid(
            day_snap,
            candidate_prices=grid,
            unit_cost=unit_cost,
            available_inventory=inv,
            demand_multiplier=1.0,
            artifacts=artifacts,
        )
        cdf["weekday"] = name
        cdf["dow"] = dow
        records.append(cdf)

    hm_df = pd.concat(records, ignore_index=True)
    return hm_df, summary


def get_sku_forecast_series(stock_code: str) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Return historical actuals (pre-split) and real holdout actual vs predicted demand."""
    sku = str(stock_code).strip().upper()
    features_df = get_product_daily_features()
    holdout_df = get_holdout_predictions()

    cutoff = pd.Timestamp(config.TRAIN_TEST_SPLIT_DATE)
    hist_start = cutoff - pd.Timedelta(days=90)

    # Recent pre-cutoff historical actual sales (active days in Jun–Aug 2011)
    hist_sub = (
        features_df[
            (features_df["stock_code"] == sku)
            & (features_df["date"] >= hist_start)
            & (features_df["date"] < cutoff)
        ][["date", "daily_quantity", "avg_price"]]
        .sort_values("date")
        .reset_index(drop=True)
    )

    # Real chronological holdout actual vs XGBoost predicted demand (Sep–Dec 2011)
    hold_sub = (
        holdout_df[holdout_df["stock_code"] == sku]
        .sort_values("date")
        .reset_index(drop=True)
    )

    sku_metrics: dict[str, float] = {}
    if not hold_sub.empty:
        sku_metrics = compute_regression_metrics(
            hold_sub["daily_quantity"].to_numpy(),
            hold_sub["pred_best"].to_numpy(),
        )
        sku_metrics["n_holdout_days"] = int(len(hold_sub))
        sku_metrics["total_actual_units"] = int(hold_sub["daily_quantity"].sum())
        sku_metrics["total_pred_units"] = round(float(hold_sub["pred_best"].sum()), 1)

    return hist_sub, hold_sub, sku_metrics
