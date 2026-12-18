"""AdaptPrice Phase 4: Validation & Edge-Case Test Suite.

Verifies mathematical invariants, guardrails, monotonicity, inventory caps,
formula accuracy, profit optimality, simulator isolation, and all required
edge cases without modifying Phase 1–3 artifacts.

Run directly or via pytest:
    python tests/test_pricing_optimizer.py
    pytest tests/test_pricing_optimizer.py -v
"""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.pricing_optimizer import (
    build_product_snapshot,
    generate_candidate_price_grid,
    load_pricing_context,
    optimize_product_price,
)
from src.pricing_simulator import run_scenario_comparison, simulate_pricing_scenario


class TestPricingOptimizer(unittest.TestCase):
    """Comprehensive validation & edge-case tests for Phase 4 pricing engine."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.features_df, cls.elasticity_df, cls.trading_dates, cls.artifacts = load_pricing_context()
        cls.snap_rich = build_product_snapshot(
            "85123A", cls.features_df, cls.trading_dates, cls.elasticity_df
        )
        cls.snap_insuff = build_product_snapshot(
            "21584", cls.features_df, cls.trading_dates, cls.elasticity_df
        )
        cls.snap_inelastic = build_product_snapshot(
            "37370", cls.features_df, cls.trading_dates, cls.elasticity_df
        )

    def test_01_guardrail_bounds_and_validation(self) -> None:
        """Candidate prices stay inside configured guardrail; >30% or <=0% raises ValueError."""
        ref = 10.0
        grid20, lo20, hi20 = generate_candidate_price_grid(ref, price_range_pct=0.20, n_points=41)
        self.assertAlmostEqual(lo20, 8.0, places=6)
        self.assertAlmostEqual(hi20, 12.0, places=6)
        self.assertTrue((grid20 >= lo20 - 1e-9).all() and (grid20 <= hi20 + 1e-9).all())
        self.assertTrue(np.any(np.isclose(grid20, ref)))

        grid30, lo30, hi30 = generate_candidate_price_grid(ref, price_range_pct=0.30, n_points=41)
        self.assertAlmostEqual(lo30, 7.0, places=6)
        self.assertAlmostEqual(hi30, 13.0, places=6)
        self.assertTrue((grid30 >= lo30 - 1e-9).all() and (grid30 <= hi30 + 1e-9).all())

        with self.assertRaises(ValueError):
            generate_candidate_price_grid(ref, price_range_pct=0.35)
        with self.assertRaises(ValueError):
            generate_candidate_price_grid(ref, price_range_pct=0.0)
        with self.assertRaises(ValueError):
            generate_candidate_price_grid(ref, price_range_pct=-0.10)

    def test_02_demand_monotonicity_and_formulas(self) -> None:
        """Predicted demand is non-increasing with price; units, revenue & profit formulas exact."""
        for snap in (self.snap_rich, self.snap_insuff, self.snap_inelastic):
            res = optimize_product_price(snap, price_range_pct=0.20, artifacts=self.artifacts)
            s = res["summary"]
            cdf = res["curve_df"]

            # Strictly inside guardrail
            self.assertTrue((cdf["candidate_price"] >= s["guardrail_min_price"] - 1e-4).all())
            self.assertTrue((cdf["candidate_price"] <= s["guardrail_max_price"] + 1e-4).all())

            # Monotonic non-increasing predicted demand within tolerance
            diffs = np.diff(cdf["predicted_demand"].to_numpy())
            self.assertTrue(
                (diffs <= config.MONOTONICITY_TOLERANCE).all(),
                f"Monotonicity violated for {snap['stock_code']}: max diff = {diffs.max()}",
            )

            # Inventory cap never exceeded and demand non-negative
            self.assertTrue((cdf["predicted_demand"] >= 0.0).all())
            self.assertTrue((cdf["expected_units_sold"] <= s["sim_available_inventory"] + 1e-6).all())

            # Exact revenue and profit formulas across entire grid
            expected_rev = cdf["candidate_price"] * cdf["expected_units_sold"]
            expected_prof = (cdf["candidate_price"] - s["sim_unit_cost"]) * cdf["expected_units_sold"]
            self.assertTrue(np.allclose(cdf["expected_revenue"], expected_rev, atol=1e-2))
            self.assertTrue(np.allclose(cdf["expected_profit"], expected_prof, atol=1e-2))

            # Recommended price maximises calculated expected profit across grid
            self.assertEqual(s["status"], "optimal_found")
            self.assertAlmostEqual(
                s["recommended_expected_profit"],
                float(cdf["expected_profit"].max()),
                places=3,
            )
            self.assertGreaterEqual(
                s["recommended_expected_profit"],
                s["current_expected_profit"] - 1e-4,
            )

    def test_03_edge_case_insufficient_elasticity_data(self) -> None:
        """SKU with insufficient OLS elasticity still optimises cleanly and emits warning."""
        res = optimize_product_price(self.snap_insuff, artifacts=self.artifacts)
        s = res["summary"]
        self.assertEqual(s["elasticity_status"], "insufficient_data")
        self.assertEqual(s["status"], "optimal_found")
        self.assertIn("insufficient", s["warnings"].lower())

    def test_04_edge_case_very_low_inventory(self) -> None:
        """Very low inventory caps expected units sold and pushes optimal price upward."""
        res = optimize_product_price(
            self.snap_rich,
            available_inventory=5.0,
            price_range_pct=0.20,
            artifacts=self.artifacts,
        )
        s = res["summary"]
        cdf = res["curve_df"]
        self.assertEqual(s["status"], "optimal_found")
        self.assertTrue((cdf["expected_units_sold"] <= 5.0 + 1e-6).all())
        self.assertTrue(s["is_inventory_constrained_at_recommended"])
        # When demand >> 5 units across grid, profit-max price should hit upper guardrail
        self.assertAlmostEqual(s["recommended_price"], s["guardrail_max_price"], places=3)

    def test_05_edge_case_unit_cost_above_reference_price_recoverable(self) -> None:
        """When unit_cost > reference_price (negative baseline profit) but < max_price, recover safely with NaN % uplift."""
        ref = float(self.snap_rich["hist_median_price"])  # £2.95
        high_cost = round(ref * 1.05, 4)  # Above reference, below +20% max (£3.54)
        res = optimize_product_price(
            self.snap_rich,
            unit_cost=high_cost,
            price_range_pct=0.20,
            artifacts=self.artifacts,
        )
        s = res["summary"]
        self.assertEqual(s["status"], "optimal_found")
        self.assertLess(s["current_expected_profit"], 0.0)
        self.assertGreater(s["recommended_expected_profit"], 0.0)
        self.assertGreater(s["recommended_price"], high_cost)
        # Percentage uplift MUST be NaN (never misleading negative/infinite %!)
        self.assertTrue(pd.isna(s["profit_uplift_pct"]))
        self.assertIn("percentage profit uplift is omitted", s["warnings"].lower())

    def test_06_edge_case_no_profitable_price_exists(self) -> None:
        """When unit_cost >= max candidate price, clearly report no_profitable_price."""
        ref = float(self.snap_rich["hist_median_price"])
        prohibitive_cost = round(ref * 1.50, 4)  # Above +20% guardrail
        res = optimize_product_price(
            self.snap_rich,
            unit_cost=prohibitive_cost,
            price_range_pct=0.20,
            artifacts=self.artifacts,
        )
        s = res["summary"]
        self.assertEqual(s["status"], "no_profitable_price")
        self.assertFalse(s["is_profitable"])
        self.assertTrue(pd.isna(s["recommended_price"]))
        self.assertTrue(pd.isna(s["profit_uplift_pct"]))
        self.assertIn("no profitable price", s["warnings"].lower())

    def test_07_edge_case_zero_demand_and_zero_inventory(self) -> None:
        """Zero demand multiplier or zero inventory yields no_profitable_price with no divide-by-zero."""
        res_zero_dem = optimize_product_price(
            self.snap_rich, demand_multiplier=0.0, artifacts=self.artifacts
        )
        self.assertEqual(res_zero_dem["summary"]["status"], "no_profitable_price")
        self.assertEqual(res_zero_dem["summary"]["current_expected_profit"], 0.0)
        self.assertTrue(pd.isna(res_zero_dem["summary"]["profit_uplift_pct"]))

        res_zero_inv = optimize_product_price(
            self.snap_rich, available_inventory=0.0, artifacts=self.artifacts
        )
        self.assertEqual(res_zero_inv["summary"]["status"], "no_profitable_price")
        self.assertEqual(res_zero_inv["summary"]["current_expected_units"], 0.0)
        self.assertTrue(pd.isna(res_zero_inv["summary"]["profit_uplift_pct"]))

    def test_08_edge_case_missing_or_invalid_cost_and_inventory(self) -> None:
        """Missing/NaN/negative cost or inventory returns invalid_inputs without inventing values."""
        bad_snap = copy.deepcopy(self.snap_rich)
        bad_snap["sim_unit_cost"] = np.nan
        res_nan_cost = optimize_product_price(bad_snap, artifacts=self.artifacts)
        self.assertEqual(res_nan_cost["summary"]["status"], "invalid_inputs")
        self.assertTrue(res_nan_cost["curve_df"].empty)

        res_neg_inv = optimize_product_price(
            self.snap_rich, available_inventory=-10.0, artifacts=self.artifacts
        )
        self.assertEqual(res_neg_inv["summary"]["status"], "invalid_inputs")

        res_neg_cost = optimize_product_price(
            self.snap_rich, unit_cost=-1.5, artifacts=self.artifacts
        )
        self.assertEqual(res_neg_cost["summary"]["status"], "invalid_inputs")

    def test_09_simulator_isolation_and_consistent_assumptions(self) -> None:
        """Simulator applies scenario overrides consistently to current & recommended without mutating source."""
        original_copy = copy.deepcopy(self.snap_rich)
        sim = simulate_pricing_scenario(
            self.snap_rich,
            custom_candidate_price=3.20,
            unit_cost=2.10,
            available_inventory=100.0,
            demand_multiplier=1.25,
            price_range_pct=0.20,
            artifacts=self.artifacts,
        )
        # Verify original dict was never mutated
        self.assertEqual(self.snap_rich["sim_unit_cost"], original_copy["sim_unit_cost"])
        self.assertEqual(self.snap_rich["sim_available_inventory"], original_copy["sim_available_inventory"])

        # Verify current-price and custom-price evaluations share exact same scenario assumptions
        s = sim["optimization"]["summary"]
        self.assertEqual(s["sim_unit_cost"], 2.10)
        self.assertEqual(s["sim_available_inventory"], 100.0)
        self.assertEqual(s["demand_multiplier"], 1.25)
        self.assertEqual(len(sim["comparison_table"]), 3)
        self.assertTrue(sim["custom_price_eval"]["within_guardrail"])

        # Verify multi-scenario comparison returns 5 scenarios cleanly
        sc_df = run_scenario_comparison(self.snap_rich, artifacts=self.artifacts)
        self.assertEqual(len(sc_df), 5)

    def test_10_phase1_to_phase3_artifacts_untouched(self) -> None:
        """Verify original Excel and Phase 1–3 artifacts remain intact."""
        self.assertEqual(config.RAW_DATA_PATH.stat().st_size, 45622278)
        self.assertTrue(config.CLEANED_DATA_PATH.exists())
        self.assertTrue(config.PRODUCT_DAILY_FEATURES_PATH.exists())
        self.assertTrue(config.PRICE_ELASTICITY_PATH.exists())
        self.assertTrue(config.BEST_DEMAND_MODEL_PATH.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
