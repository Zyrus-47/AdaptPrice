"""AdaptPrice Phase 4: Interactive Pricing Scenario Simulator.

Provides stateless, side-effect-free "what-if" pricing simulation built on top
of `src/pricing_optimizer.py` and the saved Phase 3 XGBoost demand model.

Supports:
  - Testing custom candidate prices directly against current & recommended prices
  - Overriding simulated available inventory
  - Overriding simulated unit cost
  - Applying an explicit scenario `demand_multiplier` (not a new trained model)
  - Comparing named business scenarios side-by-side (e.g., Base Case, Low Stock,
    Cost Inflation, Demand Surge, Demand Slump)

All scenario modifications operate on copies and never mutate original datasets
or Phase 1–3 artifacts.

Usage (smoke test):
    python src/pricing_simulator.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Mapping, Sequence
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.pricing_optimizer import (
    build_product_snapshot,
    evaluate_price_grid,
    load_pricing_context,
    optimize_product_price,
)


def simulate_pricing_scenario(
    product_snapshot: Mapping[str, object] | pd.Series,
    custom_candidate_price: float | None = None,
    unit_cost: float | None = None,
    available_inventory: float | None = None,
    demand_multiplier: float = 1.0,
    price_range_pct: float = config.DEFAULT_PRICE_RANGE_PCT,
    n_grid_points: int = config.DEFAULT_PRICE_GRID_POINTS,
    reference_price: float | None = None,
    artifacts: tuple[object, object, dict[str, object]] | None = None,
) -> dict[str, object]:
    """Run a single isolated pricing what-if scenario without mutating source data.

    Returns:
        dict with keys:
          - `optimization`: full output from `optimize_product_price` under scenario inputs
          - `custom_price_eval`: dict of metrics for `custom_candidate_price` (if supplied)
          - `comparison_table`: clean DataFrame comparing Current vs Recommended (and Custom)
          - `scenario_inputs`: explicit record of scenario overrides applied
    """
    # Operate strictly on a shallow copy so caller data is never mutated
    snap_copy = dict(product_snapshot) if isinstance(product_snapshot, Mapping) else product_snapshot.to_dict()

    opt_result = optimize_product_price(
        product_snapshot=snap_copy,
        price_range_pct=price_range_pct,
        n_grid_points=n_grid_points,
        reference_price=reference_price,
        unit_cost=unit_cost,
        available_inventory=available_inventory,
        demand_multiplier=demand_multiplier,
        artifacts=artifacts,
    )
    summary = opt_result["summary"]

    rows: list[dict[str, object]] = [
        {
            "pricing_option": "Current (Reference Price)",
            "price": summary["reference_price"],
            "predicted_demand": summary["current_predicted_demand"],
            "expected_units_sold": summary["current_expected_units"],
            "expected_revenue": summary["current_expected_revenue"],
            "expected_profit": summary["current_expected_profit"],
            "profit_vs_current": 0.0,
            "inventory_constrained": summary["is_inventory_constrained_at_current"],
        }
    ]

    custom_eval: dict[str, object] | None = None
    if custom_candidate_price is not None and summary["status"] != "invalid_inputs":
        if not np.isfinite(custom_candidate_price) or float(custom_candidate_price) <= 0:
            raise ValueError(f"`custom_candidate_price` must be finite and > 0, got {custom_candidate_price}.")

        eval_df = evaluate_price_grid(
            product_snapshot=snap_copy,
            candidate_prices=[float(custom_candidate_price)],
            unit_cost=float(summary["sim_unit_cost"]),
            available_inventory=float(summary["sim_available_inventory"]),
            demand_multiplier=float(summary["demand_multiplier"]),
            artifacts=artifacts,
        )
        c_row = eval_df.iloc[0]
        cur_p = float(summary["current_expected_profit"])
        c_profit = float(c_row["expected_profit"])
        in_guardrail = (
            float(summary["guardrail_min_price"]) - 1e-9
            <= float(custom_candidate_price)
            <= float(summary["guardrail_max_price"]) + 1e-9
        )
        custom_eval = {
            "custom_price": round(float(custom_candidate_price), 4),
            "within_guardrail": in_guardrail,
            "predicted_demand": float(c_row["predicted_demand"]),
            "expected_units_sold": float(c_row["expected_units_sold"]),
            "expected_revenue": float(c_row["expected_revenue"]),
            "expected_profit": c_profit,
            "profit_vs_current": round(c_profit - cur_p, 4),
            "is_inventory_constrained": bool(c_row["is_inventory_constrained"]),
            "is_profitable": bool(c_row["is_profitable"]),
        }
        rows.append(
            {
                "pricing_option": f"Custom Candidate (£{float(custom_candidate_price):.2f})",
                "price": round(float(custom_candidate_price), 4),
                "predicted_demand": float(c_row["predicted_demand"]),
                "expected_units_sold": float(c_row["expected_units_sold"]),
                "expected_revenue": float(c_row["expected_revenue"]),
                "expected_profit": c_profit,
                "profit_vs_current": round(c_profit - cur_p, 4),
                "inventory_constrained": bool(c_row["is_inventory_constrained"]),
            }
        )

    if summary["is_profitable"]:
        rows.append(
            {
                "pricing_option": "Recommended (Profit-Max)",
                "price": summary["recommended_price"],
                "predicted_demand": summary["recommended_predicted_demand"],
                "expected_units_sold": summary["recommended_expected_units"],
                "expected_revenue": summary["recommended_expected_revenue"],
                "expected_profit": summary["recommended_expected_profit"],
                "profit_vs_current": summary["profit_uplift_abs"],
                "inventory_constrained": summary["is_inventory_constrained_at_recommended"],
            }
        )
    else:
        rows.append(
            {
                "pricing_option": "Recommended (None Profitable)",
                "price": np.nan,
                "predicted_demand": np.nan,
                "expected_units_sold": np.nan,
                "expected_revenue": np.nan,
                "expected_profit": np.nan,
                "profit_vs_current": np.nan,
                "inventory_constrained": False,
            }
        )

    return {
        "optimization": opt_result,
        "custom_price_eval": custom_eval,
        "comparison_table": pd.DataFrame(rows),
        "scenario_inputs": {
            "stock_code": summary["stock_code"],
            "reference_price": summary["reference_price"],
            "sim_unit_cost": summary["sim_unit_cost"],
            "sim_available_inventory": summary["sim_available_inventory"],
            "demand_multiplier": summary["demand_multiplier"],
            "price_range_pct": price_range_pct,
            "custom_candidate_price": custom_candidate_price,
            "disclaimer": config.SIMULATION_DISCLAIMER,
        },
    }


def run_scenario_comparison(
    product_snapshot: Mapping[str, object] | pd.Series,
    scenarios: Sequence[Mapping[str, object]] | None = None,
    price_range_pct: float = config.DEFAULT_PRICE_RANGE_PCT,
    artifacts: tuple[object, object, dict[str, object]] | None = None,
) -> pd.DataFrame:
    """Compare multiple named pricing scenarios for one product side-by-side.

    Each scenario dict may specify:
      - `name`: scenario label
      - `cost_multiplier` (default 1.0) or explicit `unit_cost`
      - `inventory_override` or `inventory_multiplier` (default 1.0)
      - `demand_multiplier` (default 1.0)
    """
    snap = dict(product_snapshot) if isinstance(product_snapshot, Mapping) else product_snapshot.to_dict()
    base_cost = float(snap["sim_unit_cost"])
    base_inv = float(snap["sim_available_inventory"])

    if scenarios is None:
        scenarios = [
            {"name": "Base Case (Simulated Defaults)", "cost_multiplier": 1.0, "inventory_multiplier": 1.0, "demand_multiplier": 1.0},
            {"name": "Low Inventory Crunch (5% Stock)", "cost_multiplier": 1.0, "inventory_override": max(5.0, round(base_inv * 0.05)), "demand_multiplier": 1.0},
            {"name": "Supplier Cost Inflation (+20% Cost)", "cost_multiplier": 1.20, "inventory_multiplier": 1.0, "demand_multiplier": 1.0},
            {"name": "Demand Surge (1.30x Multiplier)", "cost_multiplier": 1.0, "inventory_multiplier": 1.0, "demand_multiplier": 1.30},
            {"name": "Demand Slump (0.70x Multiplier)", "cost_multiplier": 1.0, "inventory_multiplier": 1.0, "demand_multiplier": 0.70},
        ]

    records: list[dict[str, object]] = []
    for sc in scenarios:
        sc_cost = float(sc["unit_cost"]) if "unit_cost" in sc else round(base_cost * float(sc.get("cost_multiplier", 1.0)), 4)
        if "inventory_override" in sc:
            sc_inv = float(sc["inventory_override"])
        else:
            sc_inv = round(base_inv * float(sc.get("inventory_multiplier", 1.0)), 2)
        sc_mult = float(sc.get("demand_multiplier", 1.0))

        res = simulate_pricing_scenario(
            product_snapshot=snap,
            unit_cost=sc_cost,
            available_inventory=sc_inv,
            demand_multiplier=sc_mult,
            price_range_pct=price_range_pct,
            artifacts=artifacts,
        )
        s = res["optimization"]["summary"]
        records.append(
            {
                "scenario": str(sc.get("name", "Scenario")),
                "sim_unit_cost": s["sim_unit_cost"],
                "sim_available_inventory": s["sim_available_inventory"],
                "demand_multiplier": s["demand_multiplier"],
                "status": s["status"],
                "reference_price": s["reference_price"],
                "recommended_price": s["recommended_price"],
                "price_change_pct": s["price_change_vs_ref_pct"],
                "current_profit": s["current_expected_profit"],
                "recommended_profit": s["recommended_expected_profit"],
                "profit_uplift_abs": s["profit_uplift_abs"],
                "profit_uplift_pct": s["profit_uplift_pct"],
                "inventory_constrained": s["is_inventory_constrained_at_recommended"],
            }
        )

    return pd.DataFrame(records)


if __name__ == "__main__":
    features_df, elasticity_df, trading_dates, artifacts = load_pricing_context()
    snap = build_product_snapshot("85123A", features_df, trading_dates, elasticity_df)
    print(f"=== Scenario Comparison for {snap['stock_code']} ({snap['product_name']}) ===")
    sc_df = run_scenario_comparison(snap, artifacts=artifacts)
    print(sc_df.to_string(index=False))

    print("\n=== Single Custom-Price What-If Test (Custom Price = £3.20, Inventory = 120) ===")
    custom_res = simulate_pricing_scenario(
        snap,
        custom_candidate_price=3.20,
        available_inventory=120,
        demand_multiplier=1.10,
        artifacts=artifacts,
    )
    print(custom_res["comparison_table"].to_string(index=False))
