"""AdaptPrice Phase 6: End-to-End Integration, Reconciliation & Reproducibility Tests.

Validates the full system across Phases 1–5 without retraining models or
mutating any existing datasets:
  1. Data pipeline schema, anti-leakage & exact unit/revenue reconciliation
  2. Saved XGBoost model parity against stored holdout test predictions
  3. Broader multi-SKU pricing optimiser invariants (guardrails, monotonicity,
     exact formula consistency, inventory caps, profit optimality)
  4. All 8 scenario simulations + deterministic reproducibility & immutability
  5. Dashboard state preservation across navigation & cached artifact reuse
  6. Relative-path portability (no hardcoded absolute Windows paths in src/ or app.py)
"""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.dashboard.data_loader import get_model_artifacts
from src.predict_demand import load_demand_artifacts
from src.pricing_optimizer import (
    build_product_snapshot,
    load_pricing_context,
    optimize_product_price,
)
from src.pricing_simulator import simulate_pricing_scenario
from src.train_demand_model import compute_regression_metrics


class TestEndToEndAdaptPrice(unittest.TestCase):
    """Project-wide integration and reproducibility checks."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.features_df, cls.elasticity_df, cls.trading_dates, cls.artifacts = load_pricing_context()

    def test_01_data_pipeline_reconciliation_and_chronology(self) -> None:
        """Cleaned transactions, product-day aggregation, and Phase 3 panel reconcile exactly."""
        cleaned = pd.read_csv(
            config.CLEANED_DATA_PATH,
            usecols=["invoice_no", "stock_code", "quantity", "unit_price", "revenue", "description"],
            dtype={"invoice_no": str, "stock_code": str},
        )
        panel_comp = pd.read_csv(config.PANEL_COMPARISON_PATH)

        # Raw Excel untouched
        self.assertEqual(config.RAW_DATA_PATH.stat().st_size, 45622278)

        # Cleaned invariants
        self.assertFalse(cleaned["invoice_no"].str.upper().str.startswith("C").any())
        self.assertTrue((cleaned["quantity"] > 0).all())
        self.assertTrue((cleaned["unit_price"] > 0).all())
        self.assertTrue(cleaned["description"].notna().all())

        # Exact unit & revenue reconciliation across Phases 1, 2, 3
        self.assertEqual(int(cleaned["quantity"].sum()), int(self.features_df["daily_quantity"].sum()))
        self.assertEqual(int(cleaned["quantity"].sum()), int(panel_comp.iloc[-1]["total_units"]))
        self.assertAlmostEqual(float(cleaned["revenue"].sum()), float(self.features_df["daily_revenue"].sum()), places=1)

        # Zero duplicate (stock_code, date) keys & strict chronological split
        self.assertEqual(int(self.features_df.duplicated(subset=["stock_code", "date"]).sum()), 0)
        train_max = self.features_df.loc[self.features_df["dataset_split"] == "train", "date"].max()
        test_min = self.features_df.loc[self.features_df["dataset_split"] == "test", "date"].min()
        self.assertLess(train_max, test_min)

        # Simulated columns strictly prefixed with `sim_`
        self.assertTrue(all(c.startswith("sim_") for c in config.SIMULATED_BUSINESS_COLUMNS))

    def test_02_saved_model_parity_with_stored_holdout_predictions(self) -> None:
        """Loaded XGBoost model reproduces stored holdout predictions accurately without retraining."""
        model, preprocessor, metadata = self.artifacts
        test_df = pd.read_csv(
            config.PHASE3_REPORT_DIR / "test_predictions.csv.gz",
            nrows=5000,
            dtype={"stock_code": str},
        )
        X_proc = preprocessor.transform(test_df[metadata["feature_columns"]]).astype(np.float32)
        live_preds = np.clip(model.predict(X_proc), 0.0, None)
        max_diff = float(np.max(np.abs(live_preds - test_df["pred_best"].to_numpy())))
        self.assertLess(max_diff, 1e-3, f"Saved model drifted from stored predictions: {max_diff}")

        # Verify model comparison CSV matches expected XGBoost holdout benchmark
        comp = pd.read_csv(config.MODEL_COMPARISON_PATH)
        xgb_row = comp[(comp["split"] == "test") & (comp["model"] == "XGBoost")].iloc[0]
        base_row = comp[(comp["split"] == "test") & (comp["model"] == "Baseline (14d Rolling Avg)")].iloc[0]
        self.assertLess(xgb_row["mae"], base_row["mae"])
        self.assertLess(xgb_row["rmse"], base_row["rmse"])
        self.assertLess(xgb_row["wape_pct"], base_row["wape_pct"])
        self.assertGreater(xgb_row["r2"], base_row["r2"])

    def test_03_broader_30_sku_pricing_optimizer_invariants(self) -> None:
        """Verify guardrails, monotonicity, exact formulas (1e-3), and optimality across 30 diverse SKUs."""
        top_rev_skus = self.elasticity_df.nlargest(15, "total_revenue")["stock_code"].tolist()
        insuff_skus = self.elasticity_df[self.elasticity_df["elasticity_status"] == "insufficient_data"].nlargest(8, "total_revenue")["stock_code"].tolist()
        inelastic_skus = self.elasticity_df[
            (self.elasticity_df["quality_tier"] == "high_confidence") & (self.elasticity_df["elasticity"] > -1.0) & (self.elasticity_df["elasticity"] < 0)
        ].nlargest(7, "total_revenue")["stock_code"].tolist()

        sample_30 = list(dict.fromkeys(top_rev_skus + insuff_skus + inelastic_skus))[:30]
        for sku in sample_30:
            snap = build_product_snapshot(sku, self.features_df, self.trading_dates, self.elasticity_df)
            res = optimize_product_price(snap, artifacts=self.artifacts)
            s, cdf = res["summary"], res["curve_df"]

            self.assertFalse(cdf.empty, f"Empty curve for {sku}")
            self.assertTrue((cdf["candidate_price"] >= s["guardrail_min_price"] - 1e-4).all())
            self.assertTrue((cdf["candidate_price"] <= s["guardrail_max_price"] + 1e-4).all())
            self.assertEqual(int(cdf["is_reference_price"].sum()), 1)
            self.assertTrue((np.diff(cdf["predicted_demand"].to_numpy()) <= config.MONOTONICITY_TOLERANCE).all())
            self.assertTrue((cdf["expected_units_sold"] <= s["sim_available_inventory"] + 1e-6).all())

            # Exact formula precision after rounding fix
            exp_rev = cdf["candidate_price"] * cdf["expected_units_sold"]
            exp_prof = (cdf["candidate_price"] - s["sim_unit_cost"]) * cdf["expected_units_sold"]
            self.assertTrue(np.allclose(cdf["expected_revenue"], exp_rev, atol=1e-3), f"Revenue formula mismatch for {sku}")
            self.assertTrue(np.allclose(cdf["expected_profit"], exp_prof, atol=1e-3), f"Profit formula mismatch for {sku}")

            if s["is_profitable"]:
                self.assertAlmostEqual(s["recommended_expected_profit"], float(cdf["expected_profit"].max()), places=3)

    def test_04_all_eight_scenarios_reproducible_and_non_mutating(self) -> None:
        """All 8 required business scenarios are deterministic and leave input data untouched."""
        snap = build_product_snapshot("85123A", self.features_df, self.trading_dates, self.elasticity_df)
        backup = copy.deepcopy(snap)
        c0, i0 = float(snap["sim_unit_cost"]), float(snap["sim_available_inventory"])

        scenarios = [
            ("base", dict(unit_cost=c0, available_inventory=i0, demand_multiplier=1.0), "optimal_found"),
            ("festival", dict(unit_cost=c0, available_inventory=i0, demand_multiplier=1.35), "optimal_found"),
            ("demand_drop", dict(unit_cost=c0, available_inventory=i0, demand_multiplier=0.70), "optimal_found"),
            ("low_inv", dict(unit_cost=c0, available_inventory=80.0, demand_multiplier=1.0), "optimal_found"),
            ("high_cost", dict(unit_cost=round(c0 * 1.25, 4), available_inventory=i0, demand_multiplier=1.0), "optimal_found"),
            ("zero_inv", dict(unit_cost=c0, available_inventory=0.0, demand_multiplier=1.0), "no_profitable_price"),
            ("zero_dem", dict(unit_cost=c0, available_inventory=i0, demand_multiplier=0.0), "no_profitable_price"),
            ("invalid_cost", dict(unit_cost=np.nan, available_inventory=i0, demand_multiplier=1.0), "invalid_inputs"),
        ]
        for label, kw, expected_status in scenarios:
            r1 = simulate_pricing_scenario(snap, artifacts=self.artifacts, **kw)["optimization"]["summary"]
            r2 = simulate_pricing_scenario(snap, artifacts=self.artifacts, **kw)["optimization"]["summary"]
            self.assertEqual(r1["status"], expected_status, f"Unexpected status for {label}")
            self.assertEqual(r1["status"], r2["status"])
            if pd.notna(r1["recommended_price"]):
                self.assertEqual(r1["recommended_price"], r2["recommended_price"])
                self.assertEqual(r1["recommended_expected_profit"], r2["recommended_expected_profit"])

        self.assertEqual(snap, backup, "Scenario simulation mutated source snapshot!")

    def test_05_dashboard_navigation_preserves_state_and_caches_model(self) -> None:
        """Switching pages preserves selected SKU & market event; model cache avoids reloads."""
        m1, p1, _ = get_model_artifacts()
        m2, p2, _ = get_model_artifacts()
        self.assertIs(m1, m2, "Streamlit cache_resource did not reuse model object!")
        self.assertIs(p1, p2, "Streamlit cache_resource did not reuse preprocessor object!")

        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=45)
        at.run()
        at.selectbox(key="optimiser_sku_select").select("22423").run()
        at.button(key="btn_ev_Festival Sale").click().run()

        for page in ("Demand Forecast", "Insights", "About", "Price Optimiser"):
            at.button(key=f"rail_nav_{page}").click().run()
            self.assertFalse(at.exception, f"Exception on page {page}: {at.exception}")

        self.assertEqual(at.session_state["selected_sku"], "22423")
        self.assertEqual(at.session_state["market_event"], "Festival Sale")

    def test_06_no_hardcoded_absolute_paths_in_production_code(self) -> None:
        """All production code (`config.py`, `app.py`, `src/*.py`) uses relative Path resolution."""
        prod_files = [
            PROJECT_ROOT / "config.py",
            PROJECT_ROOT / "app.py",
            *(PROJECT_ROOT / "src").rglob("*.py"),
        ]
        for fp in prod_files:
            text = fp.read_text(encoding="utf-8")
            self.assertNotIn("E:\\AdaptPrice", text, f"Hardcoded absolute path found in {fp}")
            self.assertNotIn("E:/AdaptPrice", text, f"Hardcoded absolute path found in {fp}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
