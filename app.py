"""AdaptPrice — Intelligent Dynamic Pricing Dashboard.

Styled with E:\\TBOTicketMVP's pure-neutral dark palette (#0D0D0D / #171717 /
#212121 + #7DB38A sage-green accent), collapsible icon-rail sidebar, staged
shimmer-to-reveal card animations, streaming text narratives, and multi-section
workspace views.

Backed strictly by Phases 1–4 artifacts and engines (no retraining, no duplicated
pricing logic):
  1. Price Optimiser  (3-section unified workspace, default landing page)
  2. Demand Forecast  (2-section split + Play Forecast streaming reveal)
  3. Insights         (2x2 dense analytics grid + streaming market summary)
  4. About            (2-section overview + streaming problem & disclaimer)

Launch:
    streamlit run app.py
"""

from __future__ import annotations

import html
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.dashboard.charts import (
    build_demand_forecast_chart,
    build_elasticity_comparison_chart,
    build_price_optimization_chart,
    build_price_profit_heatmap,
    build_seasonality_chart,
    build_shap_importance_chart,
)
from src.dashboard.data_loader import (
    DATASET_SOURCE_URL,
    GITHUB_REPO_URL,
    compute_weekday_profit_heatmap,
    get_elasticity_table,
    get_model_artifacts,
    get_model_comparison_table,
    get_phase1_eda_metrics,
    get_phase3_evaluation_summary,
    get_product_catalog,
    get_sku_forecast_series,
    run_product_pricing_analysis,
)
from src.dashboard.styles import (
    COLORS,
    inject_global_styles,
    render_inventory_meter,
    render_kpi_row_animated,
    render_pipeline_diagram,
    render_staged_kv_card,
    render_streaming_pricing_brief,
    render_streaming_text_card,
)

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AdaptPrice — Dynamic Pricing Engine",
    page_icon="▲",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_ITEMS = [
    ("Price Optimiser", "◈", "Price Optimiser — Profit & What-If Engine"),
    ("Demand Forecast", "∿", "Demand Forecast — Holdout Evaluation"),
    ("Insights", "▦", "Insights — Heatmap, Seasonality & Elasticity"),
    ("About", "ⓘ", "About — Architecture & Disclaimer"),
]
NAV_ICON_MAP = {name: icon for name, icon, _ in NAV_ITEMS}
QUICK_SKUS = [
    ("85123A", "Heart T-Light"),
    ("22423", "Cakestand 3T"),
    ("37370", "Coffee Mugs"),
    ("21584", "Tube Matches"),
]


def _init_session_state() -> None:
    defaults = {
        "nav_page": "Price Optimiser",
        "sidebar_collapsed": True,
        "selected_sku": "85123A",
        "market_event": "Base Case",
        "price_range_pct": config.DEFAULT_PRICE_RANGE_PCT,
        "before_after_view": "Side by Side",
        "chart_metric_mode": "Profit",
        "stream_nonce": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _select_quick_sku(sku: str) -> None:
    """Callback to switch SKU and navigate cleanly to Price Optimiser before widgets instantiate."""
    st.session_state["selected_sku"] = sku
    st.session_state["optimiser_sku_select"] = sku
    st.session_state["nav_page"] = "Price Optimiser"


def _set_sidebar_collapsed(collapsed: bool) -> None:
    """Toggle sidebar between full panel (252px) and minimized icon rail (70px)."""
    st.session_state["sidebar_collapsed"] = collapsed


def _rail_navigate(page_name: str) -> None:
    """Navigate cleanly to any page without widget-key collisions."""
    st.session_state["nav_page"] = page_name


def _set_market_event(event_name: str) -> None:
    """Switch active simulated market event cleanly via callback (no mid-script st.rerun)."""
    st.session_state["market_event"] = event_name


# ---------------------------------------------------------------------------
# Collapsible Icon-Rail Sidebar (Zero Dead Space + Clickable Icons When Minimized)
# ---------------------------------------------------------------------------
def render_sidebar() -> str:
    """Render expanded full sidebar (252px) or minimized navigable icon rail (70px).

    Uses persistent button keys (`rail_nav_*`) in both collapsed and expanded modes so
    `st.session_state["nav_page"]` is never owned or garbage-collected by a conditionally
    mounted radio widget.
    """
    collapsed = bool(st.session_state["sidebar_collapsed"])
    active_page = str(st.session_state["nav_page"])

    with st.sidebar:
        if collapsed:
            # --- Minimized 70px Icon Rail (navigable without reopening!) ---
            st.button(
                "»",
                key="btn_sb_expand",
                help="Expand sidebar",
                width="stretch",
                on_click=_set_sidebar_collapsed,
                args=(False,),
            )

            st.markdown("<div style='height:8px; border-bottom:1px solid #2A2A2A; margin-bottom:10px;'></div>", unsafe_allow_html=True)

            for name, icon, tooltip in NAV_ITEMS:
                is_active = active_page == name
                st.button(
                    icon,
                    key=f"rail_nav_{name}",
                    help=tooltip,
                    type="primary" if is_active else "secondary",
                    width="stretch",
                    on_click=_rail_navigate,
                    args=(name,),
                )

            st.markdown("<div style='height:10px; border-bottom:1px solid #2A2A2A; margin:10px 0;'></div>", unsafe_allow_html=True)

            # Compact status indicator dot at bottom of icon rail
            st.markdown(
                """
                <div style="display:flex; flex-direction:column; align-items:center; gap:6px; padding-top:4px;"
                     title="XGBoost Tweedie cached & ready">
                  <span class="ap-brand-dot"></span>
                  <span style="font-size:9px; color:#6E6E6E; letter-spacing:0.06em;">LIVE</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            return active_page

        # --- Expanded 252px Sidebar (Purposefully Populated, Zero Empty Space) ---
        hdr_l, hdr_r = st.columns([3.2, 1.0], vertical_alignment="center")
        with hdr_l:
            st.markdown(
                """
                <div class="ap-brand">
                  <div class="ap-brand-dot"></div>
                  <div>
                    <div class="ap-brand-name">AdaptPrice</div>
                    <div class="ap-brand-tag">Pricing Engine</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with hdr_r:
            st.button(
                "«",
                key="btn_sb_collapse",
                help="Minimize to icon rail",
                width="stretch",
                on_click=_set_sidebar_collapsed,
                args=(True,),
            )

        st.markdown("<div style='border-bottom:1px solid #2A2A2A; margin:0.45rem 0 0.7rem 0;'></div>", unsafe_allow_html=True)

        # Navigation (same persistent button keys as icon rail -> zero state loss!)
        st.markdown('<div class="ap-section-label">Navigation</div>', unsafe_allow_html=True)
        for name, icon, tooltip in NAV_ITEMS:
            is_active = active_page == name
            st.button(
                f"{icon}   {name}",
                key=f"rail_nav_{name}",
                help=tooltip,
                type="primary" if is_active else "secondary",
                width="stretch",
                on_click=_rail_navigate,
                args=(name,),
            )

        # Quick-Jump Featured SKUs (inspired by TBOTicketMVP quick ticket list)
        st.markdown('<div class="ap-section-label" style="margin-top:0.85rem;">Quick-Jump SKUs</div>', unsafe_allow_html=True)
        q_r1 = st.columns(2)
        q_r2 = st.columns(2)
        for col, (sku, short_lbl) in zip([q_r1[0], q_r1[1], q_r2[0], q_r2[1]], QUICK_SKUS):
            is_cur = st.session_state["selected_sku"] == sku
            with col:
                st.button(
                    sku,
                    key=f"sb_quick_{sku}",
                    help=f"Switch to {sku} — {short_lbl}",
                    type="primary" if is_cur else "secondary",
                    width="stretch",
                    on_click=_select_quick_sku,
                    args=(sku,),
                )

        # Active Model Card
        _, _, metadata = get_model_artifacts()
        test_m = metadata["test_metrics"]["XGBoost"]
        st.markdown(
            f"""
            <div class="ap-card" style="margin-top:0.8rem; padding:0.75rem 0.85rem;">
              <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.35rem;">
                <span class="ap-section-label" style="margin:0;">Demand Model</span>
                <span class="ap-badge ap-badge-green">Cached</span>
              </div>
              <div style="font-size:0.85rem; font-weight:600; color:{COLORS['text_primary']};">
                {html.escape(str(metadata['selected_model_name']))} Tweedie
              </div>
              <div class="ap-compare-row" style="margin-top:0.3rem;"><span class="ap-compare-key">Features</span><span class="ap-compare-val">{len(metadata['feature_columns'])}</span></div>
              <div class="ap-compare-row"><span class="ap-compare-key">Test WAPE / Bias</span><span class="ap-compare-val">{test_m['wape_pct']:.1f}% · {test_m['bias_pct']:+.1f}%</span></div>
              <div class="ap-compare-row"><span class="ap-compare-key">Monotonicity</span><span class="ap-compare-val" style="color:{COLORS['accent_green']};">Enforced (-1)</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Catalog & Guardrail Telemetry Card (eliminates dead bottom whitespace)
        st.markdown(
            f"""
            <div class="ap-card" style="margin-top:0.6rem; padding:0.75rem 0.85rem;">
              <div class="ap-section-label" style="margin-bottom:0.3rem;">Catalog Telemetry</div>
              <div class="ap-compare-row"><span class="ap-compare-key">Active Catalog</span><span class="ap-compare-val">4,730 SKUs</span></div>
              <div class="ap-compare-row"><span class="ap-compare-key">Cleaned Sales</span><span class="ap-compare-val">1,003,352 rows</span></div>
              <div class="ap-compare-row"><span class="ap-compare-key">Price Guardrail</span><span class="ap-compare-val">±{int(st.session_state['price_range_pct']*100)}% (max ±30%)</span></div>
              <div class="ap-compare-row"><span class="ap-compare-key">Sim. Avg Margin</span><span class="ap-compare-val">{int(config.SIM_GROSS_MARGIN_MEAN*100)}%</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="ap-disclaimer" style="margin-top:0.65rem; font-size:0.71rem;">
              Simulated cost &amp; inventory. Observational demand model; expected profit is a scenario estimate.
            </div>
            """,
            unsafe_allow_html=True,
        )
    return active_page


# ---------------------------------------------------------------------------
# Page 1 — Price Optimiser (3-Section Unified Workspace)
# ---------------------------------------------------------------------------
def render_price_optimiser_page() -> None:
    """Three-pane pricing workspace with staged skeleton loaders & streaming synthesis."""
    catalog = get_product_catalog()
    sku_list = catalog["stock_code"].tolist()
    label_map = dict(zip(catalog["stock_code"], catalog["display_label"]))

    hdr_col, sel_col = st.columns([1.75, 1.25], vertical_alignment="bottom")
    with hdr_col:
        st.markdown(
            """
            <div class="ap-header">
              <h1 class="ap-title">AdaptPrice: the price that maximises your profit</h1>
              <div class="ap-subtitle-pill">
                <span class="ap-subtitle-dot"></span>
                Real sales data + simulated cost and inventory
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with sel_col:
        if "optimiser_sku_select" not in st.session_state or st.session_state["optimiser_sku_select"] not in sku_list:
            st.session_state["optimiser_sku_select"] = (
                st.session_state["selected_sku"] if st.session_state["selected_sku"] in sku_list else sku_list[0]
            )
        chosen_sku = st.selectbox(
            "Select Product (SKU)",
            options=sku_list,
            format_func=lambda s: label_map.get(s, s),
            key="optimiser_sku_select",
        )
        if chosen_sku != st.session_state["selected_sku"]:
            st.session_state["selected_sku"] = chosen_sku
            st.session_state.pop("what_if_price_slider", None)

    override_cost = st.session_state.get("_override_cost_val") if st.session_state.get("chk_override_cost", False) else None
    override_inv = st.session_state.get("_override_inv_val") if st.session_state.get("chk_override_inv", False) else None

    active_event = st.session_state["market_event"]
    base_sim = run_product_pricing_analysis(
        stock_code=chosen_sku,
        event_name=active_event,
        price_range_pct=st.session_state["price_range_pct"],
        override_unit_cost=override_cost,
        override_inventory=override_inv,
    )
    opt = base_sim["optimization"]
    summary = opt["summary"]
    curve_df = opt["curve_df"]
    snapshot = base_sim["snapshot"]

    # --- Top 4 KPI Strip (Shimmer Loaders -> One-by-One Sequential Reveal) ---
    ref_p = summary["reference_price"]
    rec_p = summary["recommended_price"]
    uplift_abs = summary["profit_uplift_abs"]
    uplift_pct = summary["profit_uplift_pct"]
    sim_inv = float(summary["sim_available_inventory"]) if pd.notna(summary["sim_available_inventory"]) else 0.0

    if summary["is_profitable"] and pd.notna(rec_p):
        rec_units = float(summary["recommended_expected_units"])
        stock_left = max(0.0, sim_inv - rec_units)
        rec_delta = summary["price_change_vs_ref_pct"]
        rec_card = {
            "label": "Recommended Price",
            "value_text": f"£{rec_p:,.2f}",
            "numeric_value": rec_p,
            "prefix": "£",
            "suffix": "",
            "decimals": 2,
            "subtitle": f"{rec_delta:+.1f}% vs ref · profit-max",
            "tone": "green",
            "highlight": True,
        }
        if pd.notna(uplift_abs):
            u_tone = "green" if uplift_abs > 0.005 else ("red" if uplift_abs < -0.005 else "default")
            u_prefix = "+£" if uplift_abs >= 0 else "-£"
            u_sub = (
                f"{uplift_pct:+.1f}% vs current expected profit"
                if pd.notna(uplift_pct)
                else "Baseline profit ≤ £0 (% omitted)"
            )
            uplift_card = {
                "label": "Profit Uplift (Sim.)",
                "value_text": f"{u_prefix}{abs(uplift_abs):,.2f}",
                "numeric_value": abs(uplift_abs),
                "prefix": u_prefix,
                "suffix": "",
                "decimals": 2,
                "subtitle": u_sub,
                "tone": u_tone,
                "highlight": False,
            }
        else:
            uplift_card = {
                "label": "Profit Uplift (Sim.)",
                "value_text": "N/A",
                "numeric_value": None,
                "subtitle": "Not available",
                "tone": "default",
                "highlight": False,
            }
    else:
        rec_units = float(summary["current_expected_units"]) if pd.notna(summary["current_expected_units"]) else 0.0
        stock_left = max(0.0, sim_inv - rec_units)
        rec_card = {
            "label": "Recommended Price",
            "value_text": "None",
            "numeric_value": None,
            "subtitle": "No profitable price in guardrail",
            "tone": "red",
            "highlight": False,
        }
        uplift_card = {
            "label": "Profit Uplift (Sim.)",
            "value_text": "£0.00",
            "numeric_value": None,
            "subtitle": "Unprofitable under current inputs",
            "tone": "red",
            "highlight": False,
        }

    stock_tone = "red" if (sim_inv <= 0 or stock_left <= 0.5) else ("amber" if stock_left < max(20.0, sim_inv * 0.25) else "default")
    kpi_cards = [
        {
            "label": "Current Price",
            "value_text": f"£{ref_p:,.2f}" if pd.notna(ref_p) else "N/A",
            "numeric_value": float(ref_p) if pd.notna(ref_p) else None,
            "prefix": "£",
            "suffix": "",
            "decimals": 2,
            "subtitle": f"Ref price · Sim. cost £{summary['sim_unit_cost']:.2f}",
            "tone": "default",
            "highlight": False,
        },
        rec_card,
        uplift_card,
        {
            "label": "Stock Left (Sim.)",
            "value_text": f"{stock_left:,.0f} units",
            "numeric_value": stock_left,
            "prefix": "",
            "suffix": " units",
            "decimals": 0,
            "subtitle": f"Of {sim_inv:,.0f} stock ({rec_units:,.1f} sold)",
            "tone": stock_tone,
            "highlight": False,
        },
    ]

    anim_key = f"{chosen_sku}-{active_event}-{st.session_state['price_range_pct']}-{override_cost}-{override_inv}-{st.session_state['stream_nonce']}"
    render_kpi_row_animated(kpi_cards, animation_key=anim_key)

    if summary["warnings"]:
        if summary["status"] in ("no_profitable_price", "invalid_inputs"):
            st.error(summary["warnings"])
        else:
            st.info(summary["warnings"])

    # ===================================================================
    # 3-SECTION MULTI-PANE WORKSPACE
    # ===================================================================
    sec_left, sec_mid, sec_right = st.columns([1.05, 1.65, 1.05], gap="medium")

    slider_key = f"what_if_slider_{chosen_sku}_{st.session_state['price_range_pct']}"
    has_curve = (not curve_df.empty) and pd.notna(summary["guardrail_min_price"])
    if has_curve:
        p_min = float(summary["guardrail_min_price"])
        p_max = float(summary["guardrail_max_price"])
        default_slider = float(rec_p) if (summary["is_profitable"] and pd.notna(rec_p)) else float(ref_p)
        default_slider = min(max(default_slider, p_min), p_max)
        if slider_key not in st.session_state:
            st.session_state[slider_key] = round(default_slider, 2)
        else:
            st.session_state[slider_key] = round(min(max(float(st.session_state[slider_key]), p_min), p_max), 2)
        current_slider_val = float(st.session_state[slider_key])
    else:
        p_min, p_max, current_slider_val = 0.0, 0.0, None

    # -------------------------------------------------------------------
    # SECTION 1 (LEFT PANE): Market Events, What-If Simulator & Before/After
    # -------------------------------------------------------------------
    with sec_left:
        st.markdown(
            """
            <div class="ap-pane-header">
              <span class="ap-pane-title"><span class="ap-live-dot"></span>01 · Scenario Controls</span>
              <span class="ap-badge ap-badge-muted">Simulated</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        ev_r1c1, ev_r1c2 = st.columns(2)
        ev_r2c1, ev_r2c2 = st.columns(2)
        for col, ev_name in [
            (ev_r1c1, "Base Case"),
            (ev_r1c2, "Festival Sale"),
            (ev_r2c1, "Low Stock"),
            (ev_r2c2, "Demand Drop"),
        ]:
            is_active = st.session_state["market_event"] == ev_name
            with col:
                st.button(
                    ev_name,
                    key=f"btn_ev_{ev_name}",
                    type="primary" if is_active else "secondary",
                    width="stretch",
                    on_click=_set_market_event,
                    args=(ev_name,),
                )

        preset = base_sim["event_preset"]
        st.markdown(
            f"<div class='ap-muted' style='font-size:0.75rem; margin:0.15rem 0 0.65rem 0;'>"
            f"<b>{html.escape(str(preset['label']))}</b>: {html.escape(str(preset['description']))}"
            f"</div>",
            unsafe_allow_html=True,
        )

        # What-If Price Slider + Staggered Shimmer Reveal Readout
        if has_curve:
            st.markdown('<div class="ap-section-label">What-If Price Simulator</div>', unsafe_allow_html=True)
            step = max(0.01, round((p_max - p_min) / 40.0, 2))
            slider_price = st.slider(
                "Candidate price (£)",
                min_value=round(p_min, 2),
                max_value=round(p_max, 2),
                step=step,
                format="£%.2f",
                key=slider_key,
                label_visibility="collapsed",
            )
            current_slider_val = slider_price

            what_if_res = run_product_pricing_analysis(
                stock_code=chosen_sku,
                event_name=active_event,
                custom_price=slider_price,
                price_range_pct=st.session_state["price_range_pct"],
                override_unit_cost=override_cost,
                override_inventory=override_inv,
            )
            ce = what_if_res["custom_price_eval"]
            if ce is not None:
                diff_p = float(ce["profit_vs_current"])
                diff_color = COLORS["accent_green"] if diff_p >= 0 else COLORS["danger_red"]
                diff_sign = "+£" if diff_p >= 0 else "-£"
                st.markdown(
                    f"""
                    <div class="ap-card" style="padding:0.75rem 0.85rem; margin-bottom:0.7rem;">
                      <div style="display:grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap:8px; font-variant-numeric:tabular-nums;">
                        <div>
                          <div class="ap-kpi-label">Scenario Price</div>
                          <div class="ap-reveal ap-d1" style="font-size:1.02rem; font-weight:700;">£{ce['custom_price']:,.2f}</div>
                        </div>
                        <div>
                          <div class="ap-kpi-label">Expected Units</div>
                          <div class="ap-reveal ap-d2" style="font-size:1.02rem; font-weight:700;">{ce['expected_units_sold']:,.1f}</div>
                        </div>
                        <div>
                          <div class="ap-kpi-label">Revenue / Profit</div>
                          <div class="ap-reveal ap-d3" style="font-size:0.93rem; font-weight:600;">£{ce['expected_revenue']:,.1f} / £{ce['expected_profit']:,.2f}</div>
                        </div>
                        <div>
                          <div class="ap-kpi-label">Diff vs Current</div>
                          <div class="ap-reveal ap-d4" style="font-size:1.02rem; font-weight:700; color:{diff_color};">{diff_sign}{abs(diff_p):,.2f}</div>
                        </div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # Before vs After Comparison (with Staged One-by-One Loading Card!)
        st.markdown('<div class="ap-section-label">Before vs After Pricing</div>', unsafe_allow_html=True)
        if "before_after_view_radio" not in st.session_state:
            st.session_state["before_after_view_radio"] = st.session_state["before_after_view"]
        ba_mode = st.radio(
            "Comparison view",
            options=["Side by Side", "Before (Current)", "After (Recommended)"],
            horizontal=True,
            label_visibility="collapsed",
            key="before_after_view_radio",
        )
        st.session_state["before_after_view"] = ba_mode

        cur_price_s = f"£{summary['reference_price']:,.2f}" if pd.notna(summary["reference_price"]) else "N/A"
        cur_units_s = f"{summary['current_expected_units']:,.1f}" if pd.notna(summary["current_expected_units"]) else "N/A"
        cur_rev_s = f"£{summary['current_expected_revenue']:,.2f}" if pd.notna(summary["current_expected_revenue"]) else "N/A"
        cur_prof_s = f"£{summary['current_expected_profit']:,.2f}" if pd.notna(summary["current_expected_profit"]) else "N/A"

        if summary["is_profitable"]:
            rec_price_s = f"£{summary['recommended_price']:,.2f}"
            rec_units_s = f"{summary['recommended_expected_units']:,.1f}"
            rec_rev_s = f"£{summary['recommended_expected_revenue']:,.2f}"
            rec_prof_s = f"£{summary['recommended_expected_profit']:,.2f}"
            rec_tone = "green"
        else:
            rec_price_s, rec_units_s, rec_rev_s, rec_prof_s = "None", "—", "—", "—"
            rec_tone = "red"

        if ba_mode == "Side by Side":
            ba_rows = [
                ("Price", f"{cur_price_s} → {rec_price_s}", rec_tone),
                ("Units Sold", f"{cur_units_s} → {rec_units_s}", "default"),
                ("Revenue", f"{cur_rev_s} → {rec_rev_s}", "default"),
                ("Profit (Sim.)", f"{cur_prof_s} → {rec_prof_s}", rec_tone),
            ]
            render_staged_kv_card("Before → After", "Comparison", "muted", ba_rows, f"ba-{anim_key}-{ba_mode}", height=180)
        elif ba_mode == "Before (Current)":
            ba_rows = [
                ("Current Price", cur_price_s, "default"),
                ("Expected Units", cur_units_s, "default"),
                ("Expected Revenue", cur_rev_s, "default"),
                ("Expected Profit", cur_prof_s, "default"),
            ]
            render_staged_kv_card("Before — Current", "Baseline", "muted", ba_rows, f"ba-{anim_key}-{ba_mode}", height=180)
        else:
            ba_rows = [
                ("Recommended Price", rec_price_s, rec_tone),
                ("Expected Units", rec_units_s, "default"),
                ("Expected Revenue", rec_rev_s, "default"),
                ("Expected Profit", rec_prof_s, rec_tone),
            ]
            render_staged_kv_card(
                "After — Recommended",
                "Optimised" if summary["is_profitable"] else "Unprofitable",
                rec_tone,
                ba_rows,
                f"ba-{anim_key}-{ba_mode}",
                accent=bool(summary["is_profitable"]),
                height=180,
            )

        with st.expander("Guardrail & Cost/Stock Overrides", expanded=False):
            new_guardrail = st.slider(
                "Price Guardrail (±%)",
                min_value=10,
                max_value=int(config.MAX_PRICE_RANGE_PCT * 100),
                value=int(st.session_state["price_range_pct"] * 100),
                step=5,
            ) / 100.0
            if abs(new_guardrail - st.session_state["price_range_pct"]) > 1e-6:
                st.session_state["price_range_pct"] = new_guardrail
                st.rerun()

            use_custom_cost = st.checkbox("Override simulated unit cost", key="chk_override_cost")
            if use_custom_cost:
                c_val = st.number_input("Custom Unit Cost (£)", min_value=0.0, value=float(st.session_state.get("_override_cost_val", 2.50)), step=0.10, format="%.2f")
                if c_val != st.session_state.get("_override_cost_val"):
                    st.session_state["_override_cost_val"] = c_val
                    st.rerun()

            use_custom_inv = st.checkbox("Override simulated inventory", key="chk_override_inv")
            if use_custom_inv:
                i_val = st.number_input("Custom Inventory (units)", min_value=0, value=int(st.session_state.get("_override_inv_val", 50)), step=5)
                if i_val != st.session_state.get("_override_inv_val"):
                    st.session_state["_override_inv_val"] = i_val
                    st.rerun()

    # -------------------------------------------------------------------
    # SECTION 2 (CENTER PANE): Price Curve & Streaming Engine Synthesis
    # -------------------------------------------------------------------
    with sec_mid:
        st.markdown(
            """
            <div class="ap-pane-header">
              <span class="ap-pane-title"><span class="ap-live-dot"></span>02 · Profit Curve &amp; Engine Synthesis</span>
              <span class="ap-badge ap-badge-green">XGBoost Monotonic</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        c_hdr, c_tog = st.columns([1.2, 1.0], vertical_alignment="center")
        with c_hdr:
            st.markdown(
                f"<div class='ap-section-title' style='margin:0;'>{html.escape(str(summary['product_name'])[:42])}</div>",
                unsafe_allow_html=True,
            )
        with c_tog:
            if "curve_metric_mode_radio" not in st.session_state:
                st.session_state["curve_metric_mode_radio"] = st.session_state["chart_metric_mode"]
            metric_mode = st.radio(
                "Curve view",
                options=["Profit", "Revenue", "Both"],
                horizontal=True,
                label_visibility="collapsed",
                key="curve_metric_mode_radio",
            )
            st.session_state["chart_metric_mode"] = metric_mode

        fig_opt = build_price_optimization_chart(
            curve_df=curve_df,
            summary=summary,
            metric_mode=metric_mode,
            custom_price=current_slider_val,
            height=330,
        )
        st.plotly_chart(fig_opt, width="stretch", config={"displayModeBar": False})

        # Streaming "Why This Price?" Brief (Skeleton -> Staged Thinking -> Word-by-Word Stream)
        if summary["is_profitable"] and pd.notna(rec_p):
            inv_note = (
                "Inventory is binding at this price, so higher margins capture maximum value from scarce stock."
                if summary["is_inventory_constrained_at_recommended"]
                else "Available inventory covers predicted volume, balancing unit margin against demand response."
            )
            narrative = (
                f"Across {config.DEFAULT_PRICE_GRID_POINTS} guarded candidate prices "
                f"(£{summary['guardrail_min_price']:.2f}–£{summary['guardrail_max_price']:.2f}), "
                f"£{rec_p:.2f} ({summary['price_change_vs_ref_pct']:+.1f}% vs reference) maximises simulated daily profit "
                f"at £{summary['recommended_expected_profit']:,.2f} on {summary['recommended_expected_units']:,.1f} expected units. "
                f"{inv_note}"
            )
            bullets = [
                f"Profit vs Revenue: Profit-max £{rec_p:.2f} vs Revenue-max £{summary['revenue_maximising_price']:.2f} (margin £{rec_p - summary['sim_unit_cost']:.2f}/unit).",
                "Global Drivers: Price change %, historical average demand, selling price, sales frequency, and day of week.",
                "Transparency: Global SHAP (right pane) summarises model-wide behaviour across 4,000 holdout rows, not local per-SKU attribution.",
            ]
        else:
            narrative = (
                f"No candidate price within the ±{int(st.session_state['price_range_pct']*100)}% guardrail "
                f"(£{summary['guardrail_min_price']:.2f}–£{summary['guardrail_max_price']:.2f}) produces positive expected profit "
                f"under simulated unit cost £{summary['sim_unit_cost']:.2f} and inventory {sim_inv:,.0f} units."
            )
            bullets = [
                "Action: Review unit cost override, expand guardrail up to ±30%, or replenish stock.",
                "Safeguard: Optimiser refuses to recommend loss-making prices or fabricate positive uplift.",
                "Transparency: Expected profit is a simulation based on assumed costs and observational demand.",
            ]

        render_streaming_pricing_brief(
            title="Why This Price? — Live Engine Synthesis",
            stages=[
                "Reading past SKU snapshot...",
                f"Scoring {config.DEFAULT_PRICE_GRID_POINTS} candidate prices...",
                "Applying inventory & margin bounds...",
            ],
            narrative=narrative,
            bullets=bullets,
            stream_key=anim_key,
            height=330,
        )

    # -------------------------------------------------------------------
    # SECTION 3 (RIGHT PANE): Elasticity, Inventory Meter, Staged Params & SHAP
    # -------------------------------------------------------------------
    with sec_right:
        st.markdown(
            """
            <div class="ap-pane-header">
              <span class="ap-pane-title"><span class="ap-live-dot"></span>03 · Diagnostics &amp; SHAP</span>
              <span class="ap-badge ap-badge-muted">Model Intel</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Price Elasticity Card (shimmer + staggered reveal)
        el_status = str(summary.get("elasticity_status", "insufficient_data"))
        el_val = summary.get("elasticity_all")
        el_ret = summary.get("elasticity_retail")
        el_tier = str(snapshot.get("elasticity_quality_tier", "insufficient_data"))

        if el_status == "estimated" and pd.notna(el_val):
            tier_map = {
                "high_confidence": ("High Confidence", "ap-badge-green"),
                "moderate_confidence": ("Moderate", "ap-badge-amber"),
                "low_confidence": ("Low Confidence", "ap-badge-muted"),
            }
            tier_label, tier_cls = tier_map.get(el_tier, ("Estimated", "ap-badge-muted"))
            ret_note = f"Retail-only: {float(el_ret):.2f}" if pd.notna(el_ret) else "Retail-only unavailable"
            st.markdown(
                f"""
                <div class="ap-card" style="padding:0.75rem 0.88rem;">
                  <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.25rem;">
                    <span class="ap-section-label" style="margin:0;">Price Elasticity</span>
                    <span class="ap-badge {tier_cls}">{tier_label}</span>
                  </div>
                  <div class="ap-kpi-value ap-reveal ap-d1" style="font-size:1.36rem;">{float(el_val):.2f} <span style="font-size:0.75rem; color:{COLORS['text_secondary']}; font-weight:500;">({ret_note})</span></div>
                  <div class="ap-reveal ap-d2" style="font-size:0.72rem; color:{COLORS['text_muted']}; margin-top:0.28rem;">
                    Observational log-log slope (diagnostic only).
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="ap-card" style="padding:0.75rem 0.88rem;">
                  <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.25rem;">
                    <span class="ap-section-label" style="margin:0;">Price Elasticity</span>
                    <span class="ap-badge ap-badge-muted">Insufficient Data</span>
                  </div>
                  <div class="ap-reveal ap-d1" style="font-size:0.98rem; font-weight:600; color:{COLORS['text_secondary']}; margin:0.2rem 0;">
                    Not estimated
                  </div>
                  <div class="ap-reveal ap-d2" style="font-size:0.72rem; color:{COLORS['text_muted']}; line-height:1.4;">
                    Insufficient historical price variation; XGBoost uses global features safely.
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Animated Inventory Status Meter
        disp_units = float(summary["recommended_expected_units"]) if summary["is_profitable"] and pd.notna(summary["recommended_expected_units"]) else (
            float(summary["current_expected_units"]) if pd.notna(summary["current_expected_units"]) else 0.0
        )
        disp_demand = float(summary["recommended_predicted_demand"]) if summary["is_profitable"] and pd.notna(summary["recommended_predicted_demand"]) else (
            float(summary["current_predicted_demand"]) if pd.notna(summary["current_predicted_demand"]) else 0.0
        )
        render_inventory_meter(sim_inv, disp_units, disp_demand)

        # Staged Loading Active Parameters Card
        st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
        param_rows = [
            ("Sim. Unit Cost", f"£{summary['sim_unit_cost']:,.2f}", "default"),
            ("Guardrail Band", f"£{summary['guardrail_min_price']:,.2f}–£{summary['guardrail_max_price']:,.2f}", "default"),
            ("Demand Multiplier", f"{summary['demand_multiplier']:.2f}x", "default"),
            ("Rev-Max Price", f"£{summary['revenue_maximising_price']:,.2f}", "amber"),
        ]
        render_staged_kv_card("Active Parameters", "Simulated", "muted", param_rows, f"pm-{anim_key}", height=180)

        # Crisp Global SHAP Bar Chart
        st.markdown('<div class="ap-section-label" style="margin-top:0.35rem;">Global Model Drivers (SHAP)</div>', unsafe_allow_html=True)
        eval_summary = get_phase3_evaluation_summary()
        shap_df = pd.DataFrame(eval_summary["shap_top15"])
        st.plotly_chart(build_shap_importance_chart(shap_df, max_features=6, height=275), width="stretch", config={"displayModeBar": False})


# ---------------------------------------------------------------------------
# Page 2 — Demand Forecast (2-Section Split + Play Forecast & Streaming)
# ---------------------------------------------------------------------------
def render_demand_forecast_page() -> None:
    """Two-pane holdout forecasting view with staged KPI loaders & streaming notes."""
    catalog = get_product_catalog()
    holdout_catalog = catalog[catalog["has_holdout_test"]].reset_index(drop=True)
    holdout_skus = holdout_catalog["stock_code"].tolist()
    label_map = dict(zip(holdout_catalog["stock_code"], holdout_catalog["display_label"]))

    default_sku = st.session_state["selected_sku"] if st.session_state["selected_sku"] in holdout_skus else holdout_skus[0]

    top_l, top_sel, top_b1, top_b2 = st.columns([1.6, 1.3, 0.55, 0.55], vertical_alignment="bottom")
    with top_l:
        st.markdown(
            """
            <div class="ap-header">
              <h1 class="ap-title">Demand Forecast</h1>
              <div class="ap-subtitle-pill">
                <span class="ap-subtitle-dot"></span>
                Chronological holdout (Sep–Dec 2011) · Saved XGBoost Tweedie model
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with top_sel:
        forecast_sku = st.selectbox(
            "Select Product",
            options=holdout_skus,
            index=holdout_skus.index(default_sku),
            format_func=lambda s: label_map.get(s, s),
            key="forecast_sku_select",
        )
    with top_b1:
        play_clicked = st.button("▶ Play Forecast", type="primary", width="stretch", key="btn_play_forecast")
    with top_b2:
        reset_clicked = st.button("Full Holdout", width="stretch", key="btn_reset_forecast")

    hist_df, holdout_df, sku_metrics = get_sku_forecast_series(forecast_sku)
    comp_df = get_model_comparison_table()
    xgb_global = comp_df[(comp_df["split"] == "test") & (comp_df["model"] == "XGBoost")].iloc[0]

    m_cards = [
        {"label": "Model Test MAE", "value_text": f"{xgb_global['mae']:.2f}", "numeric_value": float(xgb_global["mae"]), "decimals": 2, "subtitle": f"Selected SKU MAE: {sku_metrics.get('mae', float('nan')):.2f}", "tone": "default", "highlight": False},
        {"label": "Model Test RMSE", "value_text": f"{xgb_global['rmse']:.2f}", "numeric_value": float(xgb_global["rmse"]), "decimals": 2, "subtitle": f"Selected SKU RMSE: {sku_metrics.get('rmse', float('nan')):.2f}", "tone": "default", "highlight": False},
        {"label": "Model Test WAPE", "value_text": f"{xgb_global['wape_pct']:.1f}%", "numeric_value": float(xgb_global["wape_pct"]), "suffix": "%", "decimals": 1, "subtitle": f"Selected SKU WAPE: {sku_metrics.get('wape_pct', float('nan')):.1f}%", "tone": "green", "highlight": True},
        {"label": "Model Test R²", "value_text": f"{xgb_global['r2']:.3f}", "numeric_value": float(xgb_global["r2"]), "decimals": 3, "subtitle": f"Holdout days: {sku_metrics.get('n_holdout_days', 0)}", "tone": "default", "highlight": False},
    ]
    render_kpi_row_animated(m_cards, animation_key=f"fc-{forecast_sku}")

    f_left, f_right = st.columns([1.55, 1.0], gap="medium")

    with f_left:
        st.markdown(
            """
            <div class="ap-pane-header">
              <span class="ap-pane-title"><span class="ap-live-dot"></span>01 · Historical Actuals vs Holdout Predictions</span>
              <span class="ap-badge ap-badge-green">Out-of-Sample</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        chart_placeholder = st.empty()
        if play_clicked and not holdout_df.empty and not reset_clicked:
            n_total = len(holdout_df)
            step = max(1, n_total // 22)
            frames = list(range(step, n_total, step)) + [n_total]
            for k in frames:
                fig = build_demand_forecast_chart(hist_df, holdout_df, reveal_n=k, height=380)
                chart_placeholder.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
                time.sleep(0.11)
        else:
            fig = build_demand_forecast_chart(hist_df, holdout_df, reveal_n=None, height=380)
            chart_placeholder.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

        render_streaming_text_card(
            label="Methodological Transparency",
            text=(
                "The saved XGBoost model uses strictly past-only rolling demand lags and does not fabricate "
                "unobserved future calendar dates past 2011-12-09. Pre-split historical actuals (grey) are "
                "separated from untouched holdout actuals (white) and out-of-sample predictions (sage green)."
            ),
            stream_key=f"fc-note-{forecast_sku}",
            height=136,
        )

    with f_right:
        st.markdown(
            """
            <div class="ap-pane-header">
              <span class="ap-pane-title"><span class="ap-live-dot"></span>02 · Holdout Diagnostics &amp; Feature Drivers</span>
              <span class="ap-badge ap-badge-muted">3-Model Benchmark</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        fc_narrative = (
            f"Over {sku_metrics.get('n_holdout_days', 0)} holdout trading days for {forecast_sku}, "
            f"actual demand totalled {sku_metrics.get('total_actual_units', 0):,} units versus "
            f"{sku_metrics.get('total_pred_units', 0):,.1f} predicted by XGBoost "
            f"(SKU WAPE {sku_metrics.get('wape_pct', 0.0):.1f}%, bias {sku_metrics.get('bias_pct', 0.0):+.1f}%)."
        )
        render_streaming_pricing_brief(
            title="Forecast Evaluation Stream",
            stages=["Loading holdout slice...", "Comparing Baseline vs RF vs XGBoost..."],
            narrative=fc_narrative,
            bullets=[
                f"Global Holdout: XGBoost WAPE {xgb_global['wape_pct']:.1f}% beats Baseline (97.2%) & Random Forest (94.1%).",
                "Aggregate Bias: XGBoost -3.8% vs Baseline -18.7% during Q4 surge.",
            ],
            stream_key=f"fc-stream-{forecast_sku}",
            height=262,
        )

        test_bench = comp_df[comp_df["split"] == "test"][["model", "mae", "rmse", "wape_pct", "r2"]].copy()
        test_bench.columns = ["Model", "MAE", "RMSE", "WAPE %", "R²"]
        st.dataframe(test_bench, width="stretch", hide_index=True, height=142)

        eval_summary = get_phase3_evaluation_summary()
        shap_df = pd.DataFrame(eval_summary["shap_top15"])
        st.plotly_chart(build_shap_importance_chart(shap_df, max_features=6, height=265), width="stretch", config={"displayModeBar": False})


# ---------------------------------------------------------------------------
# Page 3 — Insights (2x2 Dense Analytics Grid + Streaming Insights Brief)
# ---------------------------------------------------------------------------
def render_insights_page() -> None:
    """Two-by-two split view with staged KPI reveals and streaming market insights."""
    st.markdown(
        """
        <div class="ap-header">
          <h1 class="ap-title">Pricing &amp; Market Insights</h1>
          <div class="ap-subtitle-pill">
            <span class="ap-subtitle-dot"></span>
            Price × weekday heatmap · Q4 seasonality · Product elasticity rankings
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    catalog = get_product_catalog()
    sku_list = catalog["stock_code"].tolist()
    label_map = dict(zip(catalog["stock_code"], catalog["display_label"]))
    eda_metrics = get_phase1_eda_metrics()
    seas = eda_metrics["seasonality"]
    el_df = get_elasticity_table()
    est_df = el_df[el_df["elasticity_status"] == "estimated"].copy()
    insuff_df = el_df[el_df["elasticity_status"] == "insufficient_data"].copy()

    # Staged top 4 Insights KPI cards (shimmer -> one-by-one reveal)
    ins_kpis = [
        {"label": "Peak Month (2010)", "value_text": f"£{seas['peak_full_month_2010_rev']:,.0f}", "numeric_value": float(seas["peak_full_month_2010_rev"]), "prefix": "£", "decimals": 0, "subtitle": f"{seas['peak_full_month_2010']} 2010 · Q4 peak", "tone": "default", "highlight": False},
        {"label": "Peak Month (2011)", "value_text": f"£{seas['peak_full_month_2011_rev']:,.0f}", "numeric_value": float(seas["peak_full_month_2011_rev"]), "prefix": "£", "decimals": 0, "subtitle": f"{seas['peak_full_month_2011']} 2011 · +1.5% YoY", "tone": "green", "highlight": True},
        {"label": "Estimated Elastic SKUs", "value_text": f"{len(est_df):,}", "numeric_value": float(len(est_df)), "decimals": 0, "subtitle": f"{100*len(est_df)/len(el_df):.1f}% of catalog (median -1.44)", "tone": "default", "highlight": False},
        {"label": "Insufficient Data SKUs", "value_text": f"{len(insuff_df):,}", "numeric_value": float(len(insuff_df)), "decimals": 0, "subtitle": f"{100*len(insuff_df)/len(el_df):.1f}% flagged honestly", "tone": "amber", "highlight": False},
    ]
    render_kpi_row_animated(ins_kpis, animation_key="insights-kpis")

    # Row 1: 2-Section Split — Price-Profit Heatmap | Monthly Seasonality
    r1_left, r1_right = st.columns([1.05, 1.0], gap="medium")

    with r1_left:
        st.markdown(
            """
            <div class="ap-pane-header">
              <span class="ap-pane-title"><span class="ap-live-dot"></span>A · Price–Profit Weekday Heatmap</span>
              <span class="ap-badge ap-badge-muted">Simulated Cost &amp; Stock</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        hm_default = sku_list.index(st.session_state["selected_sku"]) if st.session_state["selected_sku"] in sku_list else 0
        hm_sku = st.selectbox(
            "Product for Heatmap",
            options=sku_list,
            index=hm_default,
            format_func=lambda s: label_map.get(s, s),
            key="insights_hm_sku",
            label_visibility="collapsed",
        )
        hm_df, hm_summary = compute_weekday_profit_heatmap(hm_sku, price_range_pct=config.DEFAULT_PRICE_RANGE_PCT)
        fig_hm = build_price_profit_heatmap(
            hm_df,
            ref_price=float(hm_summary["reference_price"]),
            rec_price=hm_summary["recommended_price"],
            height=320,
        )
        st.plotly_chart(fig_hm, width="stretch", config={"displayModeBar": False})

    with r1_right:
        st.markdown(
            """
            <div class="ap-pane-header">
              <span class="ap-pane-title"><span class="ap-live-dot"></span>B · Historical Revenue Seasonality</span>
              <span class="ap-badge ap-badge-green">Q4 Peak Pattern</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        best_hm_row = hm_df.loc[hm_df["expected_profit"].idxmax()]
        render_streaming_text_card(
            label="Live Market Insights Stream",
            text=(
                f"For {hm_sku}, simulated daily profit peaks on {best_hm_row['weekday']} at £{best_hm_row['candidate_price']:.2f} "
                f"(£{best_hm_row['expected_profit']:,.2f}). Across the store, revenue surges in Q4 peaking in November "
                f"(£{seas['peak_full_month_2011_rev']:,.0f}), with strongest weekday volume on {seas['top_day_of_week']} at {seas['peak_hour']}:00."
            ),
            stream_key=f"ins-stream-{hm_sku}",
            height=130,
        )
        st.plotly_chart(build_seasonality_chart(eda_metrics["monthly_summary"], height=280), width="stretch", config={"displayModeBar": False})

    # Row 2: 2-Section Split — Elasticity Bar Chart | Estimated vs Insufficient Tables
    st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)
    r2_left, r2_right = st.columns([1.0, 1.15], gap="medium")

    with r2_left:
        st.markdown(
            """
            <div class="ap-pane-header">
              <span class="ap-pane-title"><span class="ap-live-dot"></span>C · Top Elastic Products</span>
              <span class="ap-badge ap-badge-muted">High Confidence</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.plotly_chart(build_elasticity_comparison_chart(el_df, top_n=10, height=340), width="stretch", config={"displayModeBar": False})

    with r2_right:
        st.markdown(
            f"""
            <div class="ap-pane-header">
              <span class="ap-pane-title"><span class="ap-live-dot"></span>Elasticity Registry</span>
              <span class="ap-badge ap-badge-muted">{len(est_df):,} Estimated · {len(insuff_df):,} Insufficient</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        tab_est, tab_insuff = st.tabs([f"Estimated High-Confidence ({len(est_df):,})", f"Insufficient Data ({len(insuff_df):,})"])
        with tab_est:
            hc_table = (
                est_df[(est_df["quality_tier"] == "high_confidence") & (est_df["total_revenue"] >= 5000)]
                .assign(abs_el=lambda d: d["elasticity"].abs())
                .nlargest(25, "abs_el")[
                    ["stock_code", "product_name", "elasticity", "elasticity_retail", "quality_tier", "n_observations"]
                ]
                .rename(
                    columns={
                        "stock_code": "SKU",
                        "product_name": "Product Name",
                        "elasticity": "Elasticity",
                        "elasticity_retail": "Retail-Only",
                        "quality_tier": "Confidence",
                        "n_observations": "Days",
                    }
                )
            )
            st.dataframe(hc_table, width="stretch", hide_index=True, height=295)
        with tab_insuff:
            insuff_table = (
                insuff_df.nlargest(25, "total_revenue")[["stock_code", "product_name", "insufficient_reason", "total_revenue"]]
                .rename(columns={"stock_code": "SKU", "product_name": "Product Name", "insufficient_reason": "Reason", "total_revenue": "Revenue (£)"})
            )
            st.dataframe(insuff_table, width="stretch", hide_index=True, height=295)


# ---------------------------------------------------------------------------
# Page 4 — About (Staged Cards + Streaming Problem & Disclaimer)
# ---------------------------------------------------------------------------
def render_about_page() -> None:
    """Clean pure-neutral overview with streaming narratives and staged detail cards."""
    st.markdown(
        """
        <div class="ap-header">
          <h1 class="ap-title">About AdaptPrice</h1>
          <div class="ap-subtitle-pill">
            <span class="ap-subtitle-dot"></span>
            End-to-end machine learning dynamic pricing system
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_streaming_text_card(
        label="Problem Statement",
        text=(
            "Retailers need to balance customer demand, pricing, stock availability, and profit. "
            "AdaptPrice uses historical sales data and machine learning to estimate demand and identify "
            "potentially profitable prices within disciplined pricing guardrails."
        ),
        stream_key="about-problem",
        height=124,
    )

    st.markdown('<div class="ap-section-label" style="margin-top:0.75rem;">System Pipeline</div>', unsafe_allow_html=True)
    render_pipeline_diagram()

    col_stack, col_data = st.columns(2, gap="medium")
    with col_stack:
        render_staged_kv_card(
            "Tech Stack",
            "Python 3.13",
            "muted",
            [
                ("Data Processing", "Pandas & NumPy", "default"),
                ("Machine Learning", "Scikit-learn & XGBoost (Tweedie)", "green"),
                ("Explainability", "SHAP (TreeExplainer)", "default"),
                ("Frontend & Charts", "Streamlit & Plotly", "default"),
            ],
            card_key="about-stack",
            height=188,
        )

    with col_data:
        st.markdown(
            f"""
            <div class="ap-card" style="height:171px;">
              <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.45rem; padding-bottom:0.4rem; border-bottom:1px solid #2A2A2A;">
                <span class="ap-section-label" style="margin:0;">Dataset &amp; Project Links</span>
                <span class="ap-badge ap-badge-green">UCI Online Retail II</span>
              </div>
              <div class="ap-compare-row"><span class="ap-compare-key">Cleaned Sales</span><span class="ap-compare-val ap-reveal ap-d1">1,003,352 rows (4,730 SKUs)</span></div>
              <div class="ap-compare-row"><span class="ap-compare-key">Time Span</span><span class="ap-compare-val ap-reveal ap-d2">Dec 2009 – Dec 2011</span></div>
              <div class="ap-compare-row">
                <span class="ap-compare-key">Original Source</span>
                <span class="ap-compare-val ap-reveal ap-d3"><a href="{DATASET_SOURCE_URL}" target="_blank" style="color:{COLORS['accent_green']}; text-decoration:none;">UCI ML Repository &nearr;</a></span>
              </div>
              <div class="ap-compare-row">
                <span class="ap-compare-key">Repository</span>
                <span class="ap-compare-val ap-reveal ap-d4"><a href="{GITHUB_REPO_URL}" target="_blank" style="color:{COLORS['accent_green']}; text-decoration:none;">Zyrus-47/AdaptPrice &nearr;</a></span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
    render_streaming_text_card(
        label="Important Disclaimer",
        text=(
            "Historical price-demand relationships are observational, not causal. Unit costs, inventory "
            "balances, and competitor reference prices are simulated assumptions configured in config.py. "
            "Expected profit is a scenario estimate, not realised business profit."
        ),
        stream_key="about-disclaimer",
        tone="warn",
        height=124,
    )


def main() -> None:
    _init_session_state()
    inject_global_styles(sidebar_collapsed=bool(st.session_state["sidebar_collapsed"]))
    page = render_sidebar()

    if page == "Price Optimiser":
        render_price_optimiser_page()
    elif page == "Demand Forecast":
        render_demand_forecast_page()
    elif page == "Insights":
        render_insights_page()
    elif page == "About":
        render_about_page()


if __name__ == "__main__":
    main()
