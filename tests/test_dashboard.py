"""Automated Streamlit AppTest & calculation verification suite for AdaptPrice Phase 5."""

from __future__ import annotations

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
from src.dashboard.data_loader import (
    compute_weekday_profit_heatmap,
    get_sku_forecast_series,
    run_product_pricing_analysis,
)
from src.pricing_optimizer import build_product_snapshot, load_pricing_context, optimize_product_price


class TestAdaptPriceDashboard(unittest.TestCase):
    """End-to-end UI, navigation, interaction, and engine-parity tests."""

    def test_01_landing_page_and_product_switching(self) -> None:
        """Landing page loads Price Optimiser cleanly and updates when switching SKUs."""
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
        at.run()
        self.assertFalse(at.exception, f"Landing page exception: {at.exception}")
        self.assertEqual(at.session_state["nav_page"], "Price Optimiser")
        self.assertEqual(at.session_state["selected_sku"], "85123A")

        # Switch to inelastic low-inventory SKU 37370
        at.selectbox(key="optimiser_sku_select").select("37370").run()
        self.assertFalse(at.exception, f"SKU 37370 exception: {at.exception}")
        self.assertEqual(at.session_state["selected_sku"], "37370")

        # Switch to insufficient-elasticity SKU 21584
        at.selectbox(key="optimiser_sku_select").select("21584").run()
        self.assertFalse(at.exception, f"SKU 21584 exception: {at.exception}")
        md_text = "\n".join(m.value for m in at.markdown)
        self.assertIn("Insufficient Data", md_text)

    def test_02_what_if_slider_min_mid_max(self) -> None:
        """What-if slider updates cleanly across minimum, middle, and maximum guardrail prices."""
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
        at.run()
        slider_key = f"what_if_slider_85123A_{config.DEFAULT_PRICE_RANGE_PCT}"
        slider = at.slider(key=slider_key)
        lo, hi = float(slider.min), float(slider.max)
        mid = round((lo + hi) / 2.0, 2)

        for val in (lo, mid, hi):
            at.slider(key=slider_key).set_value(val).run()
            self.assertFalse(at.exception, f"Slider exception at £{val}: {at.exception}")
            md_text = "\n".join(m.value for m in at.markdown)
            self.assertIn(f"£{val:,.2f}", md_text)

    def test_03_market_event_buttons(self) -> None:
        """All three market event buttons (Festival Sale, Low Stock, Demand Drop) + Base Case work."""
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
        at.run()
        for ev in ("Festival Sale", "Low Stock", "Demand Drop", "Base Case"):
            at.button(key=f"btn_ev_{ev}").click().run()
            self.assertFalse(at.exception, f"Event '{ev}' exception: {at.exception}")
            self.assertEqual(at.session_state["market_event"], ev)

    def test_04_low_inventory_and_no_profitable_price_ui(self) -> None:
        """Prohibitive custom cost & zero custom inventory surface clean error alerts without crash."""
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
        at.run()

        # Enable cost override -> prohibitive cost £10.00 (> max £3.54 for 85123A)
        at.checkbox(key="chk_override_cost").check().run()
        at.number_input[0].set_value(10.0).run()
        self.assertFalse(at.exception, f"Prohibitive cost exception: {at.exception}")
        err_text = " ".join(e.value for e in at.error)
        self.assertIn("no profitable price", err_text.lower())

        # Uncheck cost override, enable zero inventory override
        at.checkbox(key="chk_override_cost").uncheck().run()
        at.checkbox(key="chk_override_inv").check().run()
        at.number_input[0].set_value(0).run()
        self.assertFalse(at.exception, f"Zero inventory exception: {at.exception}")
        err_text = " ".join(e.value for e in at.error)
        self.assertIn("inventory is 0", err_text.lower())

    def test_05_all_four_pages_render_cleanly(self) -> None:
        """Navigate across Demand Forecast, Insights, and About via default icon rail with zero exceptions."""
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
        at.run()
        self.assertTrue(at.session_state["sidebar_collapsed"])

        for page in ("Demand Forecast", "Insights", "About"):
            at.button(key=f"rail_nav_{page}").click().run()
            self.assertFalse(at.exception, f"Page '{page}' exception: {at.exception}")
            self.assertEqual(at.session_state["nav_page"], page)
            if page == "Demand Forecast":
                # Verify Play Forecast animation runs cleanly with zero errors
                at.button(key="btn_play_forecast").click().run()
                self.assertFalse(at.exception, f"Play Forecast exception: {at.exception}")

    def test_07_sidebar_icon_rail_and_quick_skus(self) -> None:
        """App loads with minimized icon rail; expanding reveals radio nav & Quick-Jump SKUs."""
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
        at.run()
        # Default state: minimized navigable icon rail
        self.assertTrue(at.session_state["sidebar_collapsed"])

        # Navigate across pages directly using icon-rail buttons while minimized
        for page in ("Insights", "Demand Forecast", "About", "Price Optimiser"):
            at.button(key=f"rail_nav_{page}").click().run()
            self.assertFalse(at.exception, f"Icon-rail nav '{page}' exception: {at.exception}")
            self.assertEqual(at.session_state["nav_page"], page)
            self.assertTrue(at.session_state["sidebar_collapsed"])

        # Expand sidebar to verify expanded navigation and Quick-Jump SKUs
        at.button(key="btn_sb_expand").click().run()
        self.assertFalse(at.exception, f"Expand sidebar exception: {at.exception}")
        self.assertFalse(at.session_state["sidebar_collapsed"])

        # Switch to Insights via expanded nav button, then click Quick-Jump SKU 22423 -> jumps to Price Optimiser with SKU 22423
        at.button(key="rail_nav_Insights").click().run()
        self.assertEqual(at.session_state["nav_page"], "Insights")
        at.button(key="sb_quick_22423").click().run()
        self.assertFalse(at.exception, f"Quick-Jump SKU exception: {at.exception}")
        self.assertEqual(at.session_state["nav_page"], "Price Optimiser")
        self.assertEqual(at.session_state["selected_sku"], "22423")

        # Verify Scenario Controls & Profit/Revenue/Both stay on Price Optimiser in BOTH expanded and collapsed modes
        for ev in ("Festival Sale", "Low Stock", "Demand Drop", "Base Case"):
            at.button(key=f"btn_ev_{ev}").click().run()
            self.assertEqual(at.session_state["nav_page"], "Price Optimiser")
            self.assertEqual(at.session_state["market_event"], ev)
        for mode in ("Revenue", "Both", "Profit"):
            at.radio(key="curve_metric_mode_radio").set_value(mode).run()
            self.assertEqual(at.session_state["nav_page"], "Price Optimiser")
            self.assertEqual(at.session_state["chart_metric_mode"], mode)

        # Collapse sidebar back into icon rail and verify controls still never redirect away from Price Optimiser
        at.button(key="btn_sb_collapse").click().run()
        self.assertFalse(at.exception, f"Collapse sidebar exception: {at.exception}")
        self.assertTrue(at.session_state["sidebar_collapsed"])
        self.assertEqual(at.session_state["nav_page"], "Price Optimiser")

        for ev in ("Festival Sale", "Low Stock", "Demand Drop", "Base Case"):
            at.button(key=f"btn_ev_{ev}").click().run()
            self.assertEqual(at.session_state["nav_page"], "Price Optimiser")
        for mode in ("Revenue", "Both", "Profit"):
            at.radio(key="curve_metric_mode_radio").set_value(mode).run()
            self.assertEqual(at.session_state["nav_page"], "Price Optimiser")

    def test_06_engine_parity_and_phase1_to_4_integrity(self) -> None:
        """Dashboard calculations match src/pricing_optimizer.py identically; Phase 1–4 untouched."""
        features_df, elasticity_df, trading_dates, artifacts = load_pricing_context()
        for sku in ("85123A", "22423", "37370", "21584"):
            dash_res = run_product_pricing_analysis(sku, event_name="Base Case")
            snap = build_product_snapshot(sku, features_df, trading_dates, elasticity_df)
            direct_res = optimize_product_price(snap, artifacts=artifacts)
            self.assertEqual(
                dash_res["optimization"]["summary"]["recommended_price"],
                direct_res["summary"]["recommended_price"],
            )
            self.assertEqual(
                dash_res["optimization"]["summary"]["recommended_expected_profit"],
                direct_res["summary"]["recommended_expected_profit"],
            )

        # Verify heatmap and holdout forecast series helpers
        hm_df, _ = compute_weekday_profit_heatmap("85123A")
        self.assertEqual(hm_df["weekday"].nunique(), 7)
        hist_df, hold_df, sku_m = get_sku_forecast_series("85123A")
        self.assertGreater(len(hold_df), 50)
        self.assertIn("wape_pct", sku_m)

        # Verify Phases 1–4 artifacts untouched
        self.assertEqual(config.RAW_DATA_PATH.stat().st_size, 45622278)
        self.assertTrue(config.CLEANED_DATA_PATH.exists())
        self.assertTrue(config.PRODUCT_DAILY_FEATURES_PATH.exists())
        self.assertTrue(config.BEST_DEMAND_MODEL_PATH.exists())
        self.assertTrue(config.PRICE_OPTIMIZATION_RESULTS_PATH.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
