"""AdaptPrice Phase 4: Dynamic Pricing & Profit Optimisation Engine.

Reuses the saved Phase 3 XGBoost Tweedie demand model (`models/best_demand_model.joblib`)
and preprocessing pipeline (`models/demand_preprocessor.joblib`) without retraining.
Evaluates a guarded grid of candidate prices for each product and selects the price
that maximises expected profit (not revenue) subject to simulated unit cost and
available inventory constraints.

Core business equations:
    Expected Units Sold = min(max(Predicted Demand, 0), Available Inventory)
    Expected Revenue    = Candidate Price * Expected Units Sold
    Expected Profit     = (Candidate Price - Unit Cost) * Expected Units Sold

Important methodological rules:
  1. Never multiplies predicted demand by OLS elasticity again (price sensitivity
     is already embedded in the trained XGBoost demand model).
  2. Updates all price-dependent features (`avg_price`, `price_change_pct`,
     `sim_price_vs_competitor_ratio`) consistently via `src/predict_demand.py`.
  3. Enforces configurable price guardrails (±20% default, ±30% hard maximum).
  4. Never fabricates missing/invalid cost or inventory values; flags edge cases
     and unprofitable scenarios transparently.
  5. Clearly marks all unit costs, inventories, and expected profits as simulated.

Usage:
    python src/pricing_optimizer.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable, Mapping
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.predict_demand import load_demand_artifacts, predict_demand


def load_pricing_context(
    features_path: Path = config.PRODUCT_DAILY_FEATURES_PATH,
    elasticity_path: Path = config.PRICE_ELASTICITY_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, tuple[object, object, dict[str, object]]]:
    """Load Phase 2 processed tables and saved Phase 3 model artifacts (no retraining)."""
    features_df = pd.read_csv(
        features_path,
        parse_dates=["date"],
        dtype={"stock_code": str, "dataset_split": str},
    )
    elasticity_df = pd.read_csv(elasticity_path, dtype={"stock_code": str})
    trading_dates = np.sort(features_df["date"].unique())
    artifacts = load_demand_artifacts()
    return features_df, elasticity_df, trading_dates, artifacts


def build_product_snapshot(
    stock_code: str,
    features_df: pd.DataFrame,
    trading_dates: np.ndarray | None = None,
    elasticity_df: pd.DataFrame | None = None,
    as_of_date: str | pd.Timestamp | None = None,
) -> dict[str, object]:
    """Build a strictly past-only, Phase-3-panel-consistent feature snapshot for one SKU.

    Why adjust `hist_avg_demand` using the causal trailing-K trading-day count?
    Phase 2 `product_daily_features.csv` stores active-sales-day averages, whereas
    the Phase 3 XGBoost model was trained on the causal complete panel (active days
    + up to K=5 zero-sales trading days after each sale). Recomputing the single SKU's
    past causal panel denominator takes <1 ms, uses zero future data, and keeps
    inference features aligned with the trained model's feature distribution.
    """
    sku = str(stock_code).strip().upper()
    sub = features_df[features_df["stock_code"] == sku].sort_values("date")
    if as_of_date is not None:
        sub = sub[sub["date"] <= pd.Timestamp(as_of_date)]
    if sub.empty:
        raise KeyError(f"Stock code '{sku}' not found in product_daily_features.csv.")

    latest = sub.iloc[-1].to_dict()

    # Align past-only `hist_avg_demand` to the Phase 3 causal panel denominator
    if len(sub) > 1:
        tdates = trading_dates if trading_dates is not None else np.sort(features_df["date"].unique())
        date_to_idx = pd.Series(np.arange(len(tdates)), index=tdates)
        t_idx = sub["date"].map(date_to_idx).to_numpy(dtype=np.int32)
        prior_gaps = np.diff(t_idx) - 1
        prior_zero_days = int(np.minimum(np.maximum(prior_gaps, 0), config.ZERO_FILL_TRAILING_TRADING_DAYS).sum())
        prior_panel_days = (len(sub) - 1) + prior_zero_days
        prior_total_qty = float(sub["daily_quantity"].iloc[:-1].sum())
        latest["hist_avg_demand"] = round(prior_total_qty / prior_panel_days, 4)

    # Attach non-modeling descriptive & elasticity metadata (never passed to XGBoost)
    latest["product_name"] = sku
    latest["elasticity_status"] = "unknown"
    latest["elasticity_all"] = np.nan
    latest["elasticity_retail"] = np.nan
    latest["elasticity_quality_tier"] = "unknown"
    latest["historical_total_revenue"] = float(sub["daily_revenue"].sum())
    latest["historical_active_days"] = int(len(sub))

    if elasticity_df is not None:
        erow = elasticity_df[elasticity_df["stock_code"] == sku]
        if not erow.empty:
            e = erow.iloc[0]
            latest["product_name"] = str(e.get("product_name", sku))
            latest["elasticity_status"] = str(e.get("elasticity_status", "unknown"))
            latest["elasticity_all"] = float(e["elasticity"]) if pd.notna(e.get("elasticity")) else np.nan
            latest["elasticity_retail"] = float(e["elasticity_retail"]) if pd.notna(e.get("elasticity_retail")) else np.nan
            latest["elasticity_quality_tier"] = str(e.get("quality_tier", "unknown"))

    return latest


def generate_candidate_price_grid(
    reference_price: float,
    price_range_pct: float = config.DEFAULT_PRICE_RANGE_PCT,
    n_points: int = config.DEFAULT_PRICE_GRID_POINTS,
) -> tuple[np.ndarray, float, float]:
    """Generate an ordered candidate price grid strictly inside the configured guardrail.

    Guarantees:
      - `0 < price_range_pct <= config.MAX_PRICE_RANGE_PCT` (±30% hard cap).
      - Every candidate price lies in `[min_price, max_price]` with floor >= 0.01.
      - Exact `reference_price` is always included in the grid for clean comparison.
    """
    if not np.isfinite(reference_price) or reference_price <= 0:
        raise ValueError(f"`reference_price` must be finite and > 0, got {reference_price}.")
    if not np.isfinite(price_range_pct) or price_range_pct <= 0:
        raise ValueError(f"`price_range_pct` must be > 0, got {price_range_pct}.")
    if price_range_pct > config.MAX_PRICE_RANGE_PCT + 1e-12:
        raise ValueError(
            f"`price_range_pct` ({price_range_pct:.2%}) exceeds maximum allowed guardrail "
            f"({config.MAX_PRICE_RANGE_PCT:.0%})."
        )
    if n_points < 3:
        raise ValueError("`n_points` must be at least 3.")

    min_price = max(config.MIN_CANDIDATE_PRICE, float(reference_price * (1.0 - price_range_pct)))
    max_price = float(reference_price * (1.0 + price_range_pct))

    raw_grid = np.linspace(min_price, max_price, int(n_points))
    # Include exact reference_price and clip strictly within guardrail bounds
    grid = np.unique(np.append(raw_grid, float(reference_price)))
    grid = np.clip(grid, min_price, max_price)
    return grid, min_price, max_price


def evaluate_price_grid(
    product_snapshot: Mapping[str, object] | pd.Series,
    candidate_prices: Iterable[float],
    unit_cost: float,
    available_inventory: float,
    demand_multiplier: float = 1.0,
    artifacts: tuple[object, object, dict[str, object]] | None = None,
) -> pd.DataFrame:
    """Evaluate predicted demand, revenue, and profit across candidate prices.

    Uses the trained Phase 3 XGBoost demand model directly via `predict_demand`
    without re-applying OLS elasticity. Applies explicit `demand_multiplier`
    (for scenario testing) before capping fulfilled units at `available_inventory`.
    """
    prices = np.round(np.asarray(list(candidate_prices), dtype=float), 4)
    if len(prices) == 0:
        raise ValueError("`candidate_prices` must contain at least one price.")

    cost_rounded = round(float(unit_cost), 4)
    inv_val = float(available_inventory)

    base = dict(product_snapshot) if isinstance(product_snapshot, Mapping) else product_snapshot.to_dict()
    grid_input = pd.DataFrame([base] * len(prices))
    # Ensure scenario-level simulated business features align with evaluation inputs
    grid_input["sim_unit_cost"] = cost_rounded
    grid_input["sim_available_inventory"] = inv_val

    raw_predicted_demand = predict_demand(grid_input, candidate_price=prices, artifacts=artifacts)
    adjusted_demand = np.round(np.maximum(raw_predicted_demand * float(demand_multiplier), 0.0), 4)
    expected_units_sold = np.round(np.minimum(adjusted_demand, inv_val), 4)
    expected_revenue = np.round(prices * expected_units_sold, 4)
    unit_margin = np.round(prices - cost_rounded, 4)
    expected_profit = np.round(unit_margin * expected_units_sold, 4)

    return pd.DataFrame(
        {
            "candidate_price": prices,
            "raw_predicted_demand": np.round(raw_predicted_demand, 4),
            "predicted_demand": adjusted_demand,
            "expected_units_sold": expected_units_sold,
            "expected_revenue": expected_revenue,
            "unit_margin": unit_margin,
            "expected_profit": expected_profit,
            "is_inventory_constrained": adjusted_demand > inv_val,
            "is_profitable": expected_profit > config.PROFIT_ZERO_EPSILON,
        }
    )


def _is_valid_number(val: object, allow_zero: bool = True) -> bool:
    """Check whether a value is a finite real number satisfying non-negativity."""
    if val is None:
        return False
    try:
        f = float(val)
    except (TypeError, ValueError):
        return False
    if not np.isfinite(f):
        return False
    return f >= 0.0 if allow_zero else f > 0.0


def optimize_product_price(
    product_snapshot: Mapping[str, object] | pd.Series,
    price_range_pct: float = config.DEFAULT_PRICE_RANGE_PCT,
    n_grid_points: int = config.DEFAULT_PRICE_GRID_POINTS,
    reference_price: float | None = None,
    unit_cost: float | None = None,
    available_inventory: float | None = None,
    demand_multiplier: float = 1.0,
    artifacts: tuple[object, object, dict[str, object]] | None = None,
) -> dict[str, object]:
    """Find the profit-maximising candidate price within the allowed price guardrail.

    Returns a dictionary with:
      - `summary`: flat metrics dict comparing current vs recommended pricing
      - `curve_df`: full candidate-price curve DataFrame ready for plotting/Phase 5 UI
    """
    snap = dict(product_snapshot) if isinstance(product_snapshot, Mapping) else product_snapshot.to_dict()
    warnings: list[str] = []

    stock_code = str(snap.get("stock_code", "UNKNOWN"))
    product_name = str(snap.get("product_name", stock_code))

    # 1. Resolve reference price (prefer strictly past `hist_median_price`, fallback `avg_price`)
    if reference_price is not None:
        ref_price = reference_price
    elif _is_valid_number(snap.get("hist_median_price"), allow_zero=False):
        ref_price = float(snap["hist_median_price"])
    elif _is_valid_number(snap.get("avg_price"), allow_zero=False):
        ref_price = float(snap["avg_price"])
        warnings.append("Historical median price unavailable; fell back to latest observed avg_price.")
    else:
        ref_price = np.nan

    # 2. Resolve simulated unit cost & available inventory (never silently invent missing values!)
    cost_val = snap.get("sim_unit_cost") if unit_cost is None else unit_cost
    inv_val = snap.get("sim_available_inventory") if available_inventory is None else available_inventory

    # Validate inputs explicitly
    invalid_reasons: list[str] = []
    if not _is_valid_number(ref_price, allow_zero=False):
        invalid_reasons.append(f"Invalid or missing reference_price ({ref_price}).")
    if not _is_valid_number(cost_val, allow_zero=True):
        invalid_reasons.append(f"Invalid or missing simulated unit_cost ({cost_val}).")
    if not _is_valid_number(inv_val, allow_zero=True):
        invalid_reasons.append(f"Invalid or missing simulated available_inventory ({inv_val}).")
    if not _is_valid_number(demand_multiplier, allow_zero=True):
        invalid_reasons.append(f"Invalid demand_multiplier ({demand_multiplier}); must be >= 0.")

    if invalid_reasons:
        warnings.extend(invalid_reasons)
        return {
            "summary": {
                "stock_code": stock_code,
                "product_name": product_name,
                "status": "invalid_inputs",
                "is_profitable": False,
                "reference_price": ref_price if _is_valid_number(ref_price, allow_zero=False) else np.nan,
                "recommended_price": np.nan,
                "price_change_vs_ref_pct": np.nan,
                "guardrail_min_price": np.nan,
                "guardrail_max_price": np.nan,
                "sim_unit_cost": cost_val if _is_valid_number(cost_val, allow_zero=True) else np.nan,
                "sim_available_inventory": inv_val if _is_valid_number(inv_val, allow_zero=True) else np.nan,
                "demand_multiplier": demand_multiplier,
                "current_predicted_demand": np.nan,
                "recommended_predicted_demand": np.nan,
                "current_expected_units": np.nan,
                "recommended_expected_units": np.nan,
                "current_expected_revenue": np.nan,
                "recommended_expected_revenue": np.nan,
                "current_expected_profit": np.nan,
                "recommended_expected_profit": np.nan,
                "profit_uplift_abs": np.nan,
                "profit_uplift_pct": np.nan,
                "revenue_maximising_price": np.nan,
                "revenue_maximising_profit": np.nan,
                "is_inventory_constrained_at_current": False,
                "is_inventory_constrained_at_recommended": False,
                "elasticity_status": str(snap.get("elasticity_status", "unknown")),
                "elasticity_all": snap.get("elasticity_all", np.nan),
                "elasticity_retail": snap.get("elasticity_retail", np.nan),
                "warnings": "; ".join(warnings),
                "disclaimer": config.SIMULATION_DISCLAIMER,
            },
            "curve_df": pd.DataFrame(),
        }

    ref_price = float(ref_price)
    cost_val = float(cost_val)
    inv_val = float(inv_val)
    mult_val = float(demand_multiplier)

    if str(snap.get("elasticity_status", "")) == "insufficient_data":
        warnings.append(
            "Product has insufficient price variation for standalone OLS elasticity; "
            "demand predictions rely on global XGBoost features."
        )

    # 3. Generate guarded candidate price grid (validates price_range_pct <= 30%)
    grid, min_price, max_price = generate_candidate_price_grid(
        reference_price=ref_price,
        price_range_pct=price_range_pct,
        n_points=n_grid_points,
    )

    # 4. Evaluate full candidate price curve using identical assumptions
    curve_df = evaluate_price_grid(
        product_snapshot=snap,
        candidate_prices=grid,
        unit_cost=cost_val,
        available_inventory=inv_val,
        demand_multiplier=mult_val,
        artifacts=artifacts,
    )

    # Identify exact current/reference row in the grid
    ref_idx = int(np.argmin(np.abs(curve_df["candidate_price"].to_numpy() - ref_price)))
    cur_row = curve_df.iloc[ref_idx]

    # Identify revenue-maximising price for educational contrast
    rev_max_idx = int(curve_df["expected_revenue"].idxmax())
    rev_max_row = curve_df.iloc[rev_max_idx]

    # 5. Select profit-maximising candidate price (only if positive profit is achievable)
    profitable_df = curve_df[curve_df["is_profitable"]]
    if profitable_df.empty:
        status = "no_profitable_price"
        is_profitable = False
        rec_idx = None
        rec_price = np.nan
        rec_demand = np.nan
        rec_units = np.nan
        rec_rev = np.nan
        rec_profit = np.nan
        rec_inv_constrained = False
        price_change_vs_ref = np.nan
        uplift_abs = np.nan
        uplift_pct = np.nan

        if inv_val <= 0:
            warnings.append("Available inventory is 0; no units can be sold.")
        elif cost_val >= max_price:
            warnings.append(
                f"No profitable price exists within ±{price_range_pct:.0%} guardrail: "
                f"simulated unit cost (£{cost_val:.2f}) >= max candidate price (£{max_price:.2f})."
            )
        elif float(curve_df["predicted_demand"].max()) <= config.PROFIT_ZERO_EPSILON:
            warnings.append("Predicted demand is zero across all candidate prices.")
        else:
            warnings.append("No candidate price within the allowed guardrail achieved positive expected profit.")
    else:
        status = "optimal_found"
        is_profitable = True
        max_profit = float(profitable_df["expected_profit"].max())
        # Tie-break near-identical maximum profit by choosing the price closest to reference_price
        near_opt = profitable_df[profitable_df["expected_profit"] >= max_profit - config.PROFIT_ZERO_EPSILON].copy()
        near_opt["_dist"] = np.abs(near_opt["candidate_price"] - ref_price)
        rec_idx = int(near_opt["_dist"].idxmin())
        rec_row = curve_df.iloc[rec_idx]

        rec_price = float(rec_row["candidate_price"])
        rec_demand = float(rec_row["predicted_demand"])
        rec_units = float(rec_row["expected_units_sold"])
        rec_rev = float(rec_row["expected_revenue"])
        rec_profit = float(rec_row["expected_profit"])
        rec_inv_constrained = bool(rec_row["is_inventory_constrained"])
        price_change_vs_ref = round(((rec_price - ref_price) / ref_price) * 100.0, 2)

        cur_profit = float(cur_row["expected_profit"])
        uplift_abs = round(rec_profit - cur_profit, 4)

        # Safe percentage uplift: never divide by zero or negative baseline profit!
        if cur_profit > config.PROFIT_ZERO_EPSILON:
            uplift_pct = round((uplift_abs / cur_profit) * 100.0, 2)
        else:
            uplift_pct = np.nan
            warnings.append(
                f"Baseline expected profit at reference price (£{cur_profit:.2f}) is <= 0; "
                "percentage profit uplift is omitted to avoid misleading ratios."
            )

        if cost_val > ref_price:
            warnings.append(
                f"Reference price (£{ref_price:.2f}) is below simulated unit cost (£{cost_val:.2f}); "
                "recommended price restores positive margin within guardrail."
            )

    # Add explicit plot markers to curve_df for direct Phase 4/5 visualisation reuse
    curve_df["is_reference_price"] = False
    curve_df.loc[ref_idx, "is_reference_price"] = True
    curve_df["is_recommended_price"] = False
    if rec_idx is not None:
        curve_df.loc[rec_idx, "is_recommended_price"] = True
    curve_df["is_revenue_max_price"] = False
    curve_df.loc[rev_max_idx, "is_revenue_max_price"] = True

    summary = {
        "stock_code": stock_code,
        "product_name": product_name,
        "status": status,
        "is_profitable": is_profitable,
        "reference_price": round(ref_price, 4),
        "recommended_price": round(rec_price, 4) if pd.notna(rec_price) else np.nan,
        "price_change_vs_ref_pct": price_change_vs_ref,
        "guardrail_min_price": round(min_price, 4),
        "guardrail_max_price": round(max_price, 4),
        "sim_unit_cost": round(cost_val, 4),
        "sim_available_inventory": round(inv_val, 2),
        "demand_multiplier": round(mult_val, 4),
        "current_predicted_demand": round(float(cur_row["predicted_demand"]), 4),
        "recommended_predicted_demand": round(rec_demand, 4) if pd.notna(rec_demand) else np.nan,
        "current_expected_units": round(float(cur_row["expected_units_sold"]), 4),
        "recommended_expected_units": round(rec_units, 4) if pd.notna(rec_units) else np.nan,
        "current_expected_revenue": round(float(cur_row["expected_revenue"]), 4),
        "recommended_expected_revenue": round(rec_rev, 4) if pd.notna(rec_rev) else np.nan,
        "current_expected_profit": round(float(cur_row["expected_profit"]), 4),
        "recommended_expected_profit": round(rec_profit, 4) if pd.notna(rec_profit) else np.nan,
        "profit_uplift_abs": uplift_abs,
        "profit_uplift_pct": uplift_pct,
        "revenue_maximising_price": round(float(rev_max_row["candidate_price"]), 4),
        "revenue_maximising_profit": round(float(rev_max_row["expected_profit"]), 4),
        "is_inventory_constrained_at_current": bool(cur_row["is_inventory_constrained"]),
        "is_inventory_constrained_at_recommended": rec_inv_constrained,
        "elasticity_status": str(snap.get("elasticity_status", "unknown")),
        "elasticity_all": snap.get("elasticity_all", np.nan),
        "elasticity_retail": snap.get("elasticity_retail", np.nan),
        "warnings": "; ".join(warnings),
        "disclaimer": config.SIMULATION_DISCLAIMER,
    }

    return {"summary": summary, "curve_df": curve_df}


def optimize_portfolio(
    stock_codes: Iterable[str],
    features_df: pd.DataFrame | None = None,
    elasticity_df: pd.DataFrame | None = None,
    trading_dates: np.ndarray | None = None,
    artifacts: tuple[object, object, dict[str, object]] | None = None,
    price_range_pct: float = config.DEFAULT_PRICE_RANGE_PCT,
    n_grid_points: int = config.DEFAULT_PRICE_GRID_POINTS,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Run profit optimisation across a portfolio of stock codes."""
    if features_df is None or elasticity_df is None or artifacts is None:
        features_df, elasticity_df, trading_dates, artifacts = load_pricing_context()

    summaries: list[dict[str, object]] = []
    curves: dict[str, pd.DataFrame] = {}

    for code in stock_codes:
        snap = build_product_snapshot(
            code,
            features_df=features_df,
            trading_dates=trading_dates,
            elasticity_df=elasticity_df,
        )
        res = optimize_product_price(
            snap,
            price_range_pct=price_range_pct,
            n_grid_points=n_grid_points,
            artifacts=artifacts,
        )
        summaries.append(res["summary"])
        curves[snap["stock_code"]] = res["curve_df"]

    return pd.DataFrame(summaries), curves


if __name__ == "__main__":
    sample_skus = [
        "85123A", "22423", "22086", "23084", "48138",
        "22501", "71459", "37370", "21584", "22045",
    ]
    results_df, _ = optimize_portfolio(sample_skus)
    cols = [
        "stock_code", "product_name", "status", "reference_price",
        "recommended_price", "price_change_vs_ref_pct",
        "current_expected_profit", "recommended_expected_profit",
        "profit_uplift_abs", "profit_uplift_pct",
    ]
    print(results_df[cols].to_string(index=False))
