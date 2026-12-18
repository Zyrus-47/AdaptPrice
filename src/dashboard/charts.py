"""Interactive Plotly chart builders styled with TBOTicketMVP's pure neutral dark palette.

Zero blue tint:
  - Canvas: #171717 / #121212
  - Gridlines: #242424 | Axis borders: #2A2A2A
  - Primary text: #ECECEC | Secondary: #9B9B9B
  - Sage green accent (#7DB38A) for recommended prices, expected profit & positive drivers
  - Neutral crisp light-grey (#ECECEC / #9B9B9B) for reference baselines & actuals
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.dashboard.styles import COLORS

BASE_LAYOUT = dict(
    paper_bgcolor=COLORS["surface"],
    plot_bgcolor="#121212",
    font=dict(family="Inter, system-ui, -apple-system, sans-serif", color=COLORS["text_primary"], size=11.5),
    hoverlabel=dict(
        bgcolor=COLORS["surface_alt"],
        bordercolor=COLORS["border_strong"],
        font=dict(color=COLORS["text_primary"], size=11.5),
    ),
    margin=dict(l=14, r=14, t=34, b=14),
    transition=dict(duration=650, easing="cubic-in-out"),
)


def _apply_dark_axes(fig: go.Figure, x_title: str = "", y_title: str = "") -> go.Figure:
    """Apply pure-neutral TBOTicketMVP gridline and typography defaults."""
    fig.update_xaxes(
        title=x_title,
        gridcolor="#222222",
        zerolinecolor="#2F2F2F",
        tickfont=dict(color=COLORS["text_secondary"], size=10.5),
        title_font=dict(color=COLORS["text_secondary"], size=11),
        showline=True,
        linecolor=COLORS["border"],
    )
    fig.update_yaxes(
        title=y_title,
        gridcolor="#222222",
        zerolinecolor="#2F2F2F",
        tickfont=dict(color=COLORS["text_secondary"], size=10.5),
        title_font=dict(color=COLORS["text_secondary"], size=11),
        showline=False,
    )
    return fig


def build_price_optimization_chart(
    curve_df: pd.DataFrame,
    summary: dict[str, object],
    metric_mode: str = "Profit",
    custom_price: float | None = None,
    height: int = 335,
) -> go.Figure:
    """Interactive Plotly curve of Expected Profit (or Revenue / Both) vs Candidate Price."""
    fig = go.Figure()

    if curve_df.empty:
        fig.update_layout(**BASE_LAYOUT, height=height, title="No candidate curve available for current inputs")
        return fig

    customdata = np.stack(
        [
            curve_df["predicted_demand"].to_numpy(),
            curve_df["expected_units_sold"].to_numpy(),
            curve_df["expected_revenue"].to_numpy(),
            curve_df["expected_profit"].to_numpy(),
        ],
        axis=-1,
    )

    hover_tpl = (
        "<b>Candidate Price: £%{x:.2f}</b><br>"
        "Predicted Demand: %{customdata[0]:,.1f} units<br>"
        "Expected Units Sold: %{customdata[1]:,.1f} units<br>"
        "Expected Revenue: £%{customdata[2]:,.2f}<br>"
        "Expected Profit: £%{customdata[3]:,.2f}"
        "<extra></extra>"
    )

    if metric_mode in ("Profit", "Both"):
        fig.add_trace(
            go.Scatter(
                x=curve_df["candidate_price"],
                y=curve_df["expected_profit"],
                mode="lines",
                name="Expected Profit (Sim.)",
                line=dict(color=COLORS["accent_green"], width=2.6),
                fill="tozeroy" if metric_mode == "Profit" else None,
                fillcolor="rgba(125, 179, 138, 0.11)",
                customdata=customdata,
                hovertemplate=hover_tpl,
            )
        )

    if metric_mode in ("Revenue", "Both"):
        fig.add_trace(
            go.Scatter(
                x=curve_df["candidate_price"],
                y=curve_df["expected_revenue"],
                mode="lines",
                name="Expected Revenue",
                line=dict(color="#D4D4D4" if metric_mode == "Both" else "#B5B5B5", width=2.1, dash="dot" if metric_mode == "Both" else "solid"),
                fill="tozeroy" if metric_mode == "Revenue" else None,
                fillcolor="rgba(181, 181, 181, 0.08)",
                customdata=customdata,
                hovertemplate=hover_tpl,
            )
        )

    ref_p = summary.get("reference_price")
    rec_p = summary.get("recommended_price")
    y_col = "expected_revenue" if metric_mode == "Revenue" else "expected_profit"

    if pd.notna(ref_p):
        ref_idx = int(np.argmin(np.abs(curve_df["candidate_price"].to_numpy() - float(ref_p))))
        ref_y = float(curve_df.iloc[ref_idx][y_col])
        fig.add_vline(x=float(ref_p), line_width=1.2, line_dash="dash", line_color="#6E6E6E")
        fig.add_trace(
            go.Scatter(
                x=[float(ref_p)],
                y=[ref_y],
                mode="markers+text",
                name=f"Current (£{float(ref_p):.2f})",
                marker=dict(size=8, color="#9B9B9B", line=dict(width=1.5, color="#0D0D0D")),
                text=[f"Ref £{float(ref_p):.2f}"],
                textposition="bottom center",
                textfont=dict(size=10, color=COLORS["text_secondary"]),
                hovertemplate=f"<b>Reference Price: £{float(ref_p):.2f}</b><br>{y_col.replace('_', ' ').title()}: £{ref_y:,.2f}<extra></extra>",
            )
        )

    if pd.notna(rec_p) and summary.get("is_profitable"):
        rec_idx = int(np.argmin(np.abs(curve_df["candidate_price"].to_numpy() - float(rec_p))))
        rec_y = float(curve_df.iloc[rec_idx][y_col])
        fig.add_vline(x=float(rec_p), line_width=1.6, line_dash="solid", line_color=COLORS["accent_green"])
        fig.add_trace(
            go.Scatter(
                x=[float(rec_p)],
                y=[rec_y],
                mode="markers+text",
                name=f"Recommended (£{float(rec_p):.2f})",
                marker=dict(size=11, color=COLORS["accent_green"], line=dict(width=2, color="#0D0D0D")),
                text=[f"Rec £{float(rec_p):.2f}"],
                textposition="top center",
                textfont=dict(size=10.5, color=COLORS["accent_green"]),
                hovertemplate=(
                    f"<b>Recommended Price: £{float(rec_p):.2f}</b><br>"
                    f"Expected Profit: £{float(summary['recommended_expected_profit']):,.2f}<br>"
                    f"Expected Revenue: £{float(summary['recommended_expected_revenue']):,.2f}<extra></extra>"
                ),
            )
        )

    if custom_price is not None and pd.notna(custom_price):
        fig.add_vline(
            x=float(custom_price),
            line_width=1.2,
            line_dash="dot",
            line_color="#ECECEC",
            annotation_text=f"What-If £{float(custom_price):.2f}",
            annotation_position="top right",
            annotation_font=dict(size=9.5, color="#D4D4D4"),
        )

    y_title = "Expected Profit (£, Sim.)" if metric_mode == "Profit" else (
        "Expected Revenue (£)" if metric_mode == "Revenue" else "Expected Value (£)"
    )

    fig.update_layout(
        **BASE_LAYOUT,
        height=height,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=dict(size=10.5, color=COLORS["text_secondary"])),
    )
    _apply_dark_axes(fig, x_title="Candidate Price (£)", y_title=y_title)
    fig.update_xaxes(tickprefix="£")
    fig.update_yaxes(tickprefix="£")
    return fig


def build_shap_importance_chart(shap_top_df: pd.DataFrame, max_features: int = 6, height: int = 270) -> go.Figure:
    """Crisp horizontal SHAP global feature importance bar chart sized cleanly for narrow panes."""
    df = shap_top_df.head(max_features).copy().iloc[::-1]
    pretty_names = {
        "price_change_pct": "Price Change %",
        "hist_avg_demand": "Hist. Avg Demand",
        "avg_price": "Selling Price",
        "prev_avg_price": "Prev. Price",
        "product_sales_frequency": "Sales Freq.",
        "day_of_week": "Day of Week",
        "sim_available_inventory": "Inventory (Sim.)",
        "hist_median_price": "Hist. Median",
        "month": "Month",
        "sim_unit_cost": "Unit Cost",
        "days_since_prev_sale": "Days Since Sale",
        "sim_competitor_price": "Competitor Price",
        "rolling_avg_14d": "14d Rolling Avg",
        "year": "Year",
        "hist_total_revenue": "Hist. Revenue",
    }
    df["label"] = df["feature"].map(lambda c: pretty_names.get(c, c))
    bar_colors = [COLORS["accent_green"] if c >= 0 else "#757575" for c in df["feature_shap_corr"]]
    dir_text = ["Positive demand effect" if c >= 0 else "Negative (higher value lowers demand)" for c in df["feature_shap_corr"]]

    fig = go.Figure(
        go.Bar(
            x=df["mean_abs_shap"],
            y=df["label"],
            orientation="h",
            marker=dict(color=bar_colors, line=dict(width=0)),
            text=[f" {s:.1f}%" for s in df["share_pct"]],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=10, color=COLORS["text_secondary"]),
            customdata=np.stack([df["share_pct"], df["feature_shap_corr"], dir_text], axis=-1),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Mean |SHAP| (log-demand margin): %{x:.3f}<br>"
                "Global Share: %{customdata[0]:.1f}%<br>"
                "Direction: %{customdata[2]}<extra></extra>"
            ),
        )
    )
    shap_layout = {
        **BASE_LAYOUT,
        "margin": dict(l=10, r=48, t=12, b=38),
        "height": height,
        "showlegend": False,
        "bargap": 0.32,
    }
    fig.update_layout(**shap_layout)
    _apply_dark_axes(fig, x_title="Mean |SHAP|", y_title="")
    fig.update_xaxes(
        range=[0, float(df["mean_abs_shap"].max()) * 1.34],
        automargin=True,
        nticks=4,
    )
    fig.update_yaxes(
        automargin=True,
        tickfont=dict(color=COLORS["text_primary"], size=10.5),
    )
    return fig


def build_demand_forecast_chart(
    hist_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    reveal_n: int | None = None,
    height: int = 385,
) -> go.Figure:
    """Line chart distinguishing historical actuals, holdout actuals, and XGBoost predictions."""
    fig = go.Figure()

    if not hist_df.empty:
        fig.add_trace(
            go.Scatter(
                x=hist_df["date"],
                y=hist_df["daily_quantity"],
                mode="lines+markers",
                name="Historical Actual (Pre-Split)",
                line=dict(color="#6E6E6E", width=1.5),
                marker=dict(size=3.5, color="#6E6E6E"),
                hovertemplate="<b>%{x|%d %b %Y}</b><br>Historical Actual: %{y:,.0f} units<extra></extra>",
            )
        )

    if not holdout_df.empty:
        fig.add_trace(
            go.Scatter(
                x=holdout_df["date"],
                y=holdout_df["daily_quantity"],
                mode="lines",
                name="Holdout Actual (Sep–Dec 2011)",
                line=dict(color="#ECECEC", width=1.7),
                hovertemplate="<b>%{x|%d %b %Y}</b><br>Actual Demand: %{y:,.0f} units<extra></extra>",
            )
        )

        pred_slice = holdout_df.iloc[:reveal_n] if reveal_n is not None else holdout_df
        fig.add_trace(
            go.Scatter(
                x=pred_slice["date"],
                y=pred_slice["pred_best"],
                mode="lines",
                name="XGBoost Holdout Prediction",
                line=dict(color=COLORS["accent_green"], width=2.3),
                hovertemplate="<b>%{x|%d %b %Y}</b><br>XGBoost Predicted: %{y:,.1f} units<extra></extra>",
            )
        )

        split_dt = pd.Timestamp("2011-09-01")
        fig.add_vline(
            x=split_dt.timestamp() * 1000,
            line_width=1.3,
            line_dash="dash",
            line_color="#525252",
            annotation_text="Holdout Split (2011-09-01)",
            annotation_position="top right",
            annotation_font=dict(size=10, color=COLORS["text_secondary"]),
        )

    fig.update_layout(
        **BASE_LAYOUT,
        height=height,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=dict(size=10.5, color=COLORS["text_secondary"])),
    )
    _apply_dark_axes(fig, x_title="Date", y_title="Daily Unit Demand")
    return fig


def build_price_profit_heatmap(
    hm_df: pd.DataFrame,
    ref_price: float,
    rec_price: float | None,
    height: int = 340,
) -> go.Figure:
    """Interactive Candidate Price x Weekday Expected Profit heatmap in pure neutral-to-sage palette."""
    weekday_order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    pivot_profit = hm_df.pivot(index="weekday", columns="candidate_price", values="expected_profit").reindex(weekday_order)
    pivot_demand = hm_df.pivot(index="weekday", columns="candidate_price", values="predicted_demand").reindex(weekday_order)

    x_labels = [f"£{p:.2f}" for p in pivot_profit.columns]
    customdata = pivot_demand.to_numpy()

    colorscale = [
        [0.0, "#141414"],
        [0.35, "#1E2A21"],
        [0.70, "#3E6B4B"],
        [1.0, "#7DB38A"],
    ]

    fig = go.Figure(
        go.Heatmap(
            z=pivot_profit.to_numpy(),
            x=x_labels,
            y=weekday_order,
            colorscale=colorscale,
            customdata=customdata,
            colorbar=dict(
                title=dict(text="Profit (£)", font=dict(color=COLORS["text_secondary"], size=10.5)),
                tickprefix="£",
                tickfont=dict(color=COLORS["text_secondary"], size=10),
                thickness=12,
            ),
            hovertemplate=(
                "<b>%{y} · Price %{x}</b><br>"
                "Expected Profit: £%{z:,.2f}<br>"
                "Predicted Demand: %{customdata:,.1f} units<extra></extra>"
            ),
        )
    )

    title_note = f"Ref £{ref_price:.2f}"
    if rec_price is not None and pd.notna(rec_price):
        title_note += f" · Rec £{rec_price:.2f}"

    fig.update_layout(
        **BASE_LAYOUT,
        height=height,
        title=dict(text=f"Price × Weekday Expected Profit ({title_note})", font=dict(size=12, color=COLORS["text_secondary"]), x=0),
    )
    _apply_dark_axes(fig, x_title="Candidate Price (£)", y_title="Weekday")
    return fig


def build_seasonality_chart(monthly_records: list[dict[str, object]], height: int = 340) -> go.Figure:
    """Interactive monthly revenue trend highlighting Q4 peaks in muted sage green."""
    mdf = pd.DataFrame(monthly_records)
    bar_colors = []
    for m_str in mdf["month_str"]:
        if m_str in ("2010-10", "2010-11", "2011-10", "2011-11"):
            bar_colors.append(COLORS["accent_green"])
        elif m_str == "2011-12":
            bar_colors.append("#2F2F2F")
        else:
            bar_colors.append("#525252")

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=mdf["month_str"],
            y=mdf["revenue"],
            name="Monthly Revenue (£)",
            marker=dict(color=bar_colors, line=dict(width=0)),
            customdata=np.stack([mdf["invoices"], mdf["quantity"]], axis=-1),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Revenue: £%{y:,.0f}<br>"
                "Unique Invoices: %{customdata[0]:,}<br>"
                "Units Sold: %{customdata[1]:,}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        **BASE_LAYOUT,
        height=height,
        showlegend=False,
        title=dict(text="Monthly Revenue Seasonality (Sage = Q4 Peak · Dec 2011 Partial)", font=dict(size=12, color=COLORS["text_secondary"]), x=0),
    )
    _apply_dark_axes(fig, x_title="Month", y_title="Revenue (GBP)")
    fig.update_yaxes(tickprefix="£")
    fig.update_xaxes(tickangle=-40)
    return fig


def build_elasticity_comparison_chart(elasticity_df: pd.DataFrame, top_n: int = 10, height: int = 345) -> go.Figure:
    """Horizontal bar chart of Top high-confidence products by absolute price elasticity."""
    hc = elasticity_df[
        (elasticity_df["quality_tier"] == "high_confidence")
        & (elasticity_df["elasticity"] < 0)
        & (elasticity_df["total_revenue"] >= 5000)
    ].copy()
    hc["abs_elasticity"] = hc["elasticity"].abs()
    top = hc.nlargest(top_n, "abs_elasticity").iloc[::-1].copy()
    top["label"] = top["product_name"].str.slice(0, 28) + " (" + top["stock_code"] + ")"

    fig = go.Figure(
        go.Bar(
            x=top["abs_elasticity"],
            y=top["label"],
            orientation="h",
            marker=dict(color=COLORS["accent_green"], opacity=0.9),
            text=[f" {e:.2f}" for e in top["elasticity"]],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=10, color=COLORS["text_secondary"]),
            customdata=np.stack([top["elasticity"], top["elasticity_retail"].fillna(np.nan), top["n_observations"], top["total_revenue"]], axis=-1),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "All-Days Elasticity: %{customdata[0]:.2f}<br>"
                "Retail-Only Elasticity: %{customdata[1]:.2f}<br>"
                "Active Days: %{customdata[2]:,.0f}<br>"
                "Historical Revenue: £%{customdata[3]:,.0f}<extra></extra>"
            ),
        )
    )
    el_layout = {
        **BASE_LAYOUT,
        "margin": dict(l=10, r=46, t=38, b=38),
        "height": height,
        "showlegend": False,
        "title": dict(text=f"Top {top_n} Price-Sensitive SKUs (High-Confidence, Rev ≥ £5k)", font=dict(size=12, color=COLORS["text_secondary"]), x=0),
    }
    fig.update_layout(**el_layout)
    _apply_dark_axes(fig, x_title="|Price Elasticity|", y_title="")
    fig.update_xaxes(range=[0, float(top["abs_elasticity"].max()) * 1.24], automargin=True)
    fig.update_yaxes(automargin=True)
    return fig
