"""AdaptPrice Phase 1: Exploratory Data Analysis & Chart Generation.

Reads the cleaned dataset and cleaning summary produced by `src/data_cleaning.py`,
computes all Phase 1 EDA metrics, saves visualisations to `reports/phase1_eda/`,
and writes a structured JSON metrics summary and Markdown findings report.

Usage:
    python src/eda.py
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns


# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEANED_DATA_PATH = PROJECT_ROOT / "Data" / "processed" / "cleaned_retail_data.csv"
CLEANING_SUMMARY_PATH = PROJECT_ROOT / "Data" / "processed" / "cleaning_summary.csv"
REPORT_DIR = PROJECT_ROOT / "reports" / "phase1_eda"

# Clean, readable global plotting style
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "font.family": "sans-serif",
    }
)

PRIMARY_COLOR = "#1f5a96"
ACCENT_COLOR = "#d95f02"
TEAL_COLOR = "#1b9e77"
MUTED_COLOR = "#6c757d"


def load_cleaned_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the cleaned sales dataset and step-by-step cleaning summary."""
    if not CLEANED_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned data not found at {CLEANED_DATA_PATH}. "
            "Run `python src/data_cleaning.py` first."
        )
    df = pd.read_csv(
        CLEANED_DATA_PATH,
        parse_dates=["invoice_date"],
        dtype={"invoice_no": str, "stock_code": str, "description": str, "country": str},
    )
    df["customer_id"] = pd.to_numeric(df["customer_id"], errors="coerce").astype("Int64")
    summary_df = pd.read_csv(CLEANING_SUMMARY_PATH)
    return df, summary_df


def build_product_name_lookup(df: pd.DataFrame) -> pd.Series:
    """Map each stock_code to its most frequent cleaned description for clear chart labels."""
    return (
        df.groupby("stock_code")["description"]
        .agg(lambda s: s.value_counts().index[0])
    )


def plot_cleaning_funnel(summary_df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot rows retained after each cleaning step."""
    steps = summary_df[summary_df["step_number"] <= 8].copy()
    short_labels = [
        "Raw Combined",
        "After Deduplication",
        "Valid Dates",
        "Exclude Cancelled (C)",
        "Quantity > 0",
        "Unit Price > 0",
        "Exclude Non-Products",
        "Valid Descriptions",
        "Remove 3 Error Orders",
    ]
    steps["short_label"] = short_labels[: len(steps)]

    fig, ax = plt.subplots(figsize=(10, 5.2))
    y_pos = np.arange(len(steps))
    bars = ax.barh(y_pos, steps["rows_after"], color=PRIMARY_COLOR, alpha=0.9)
    ax.invert_yaxis()
    ax.set_yticks(y_pos)
    ax.set_yticklabels(steps["short_label"])
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x / 1e6:.2f}M"))
    ax.set_xlabel("Rows Remaining")
    ax.set_title("Phase 1 Data Cleaning Funnel (Online Retail II)")
    ax.set_xlim(0, steps["rows_after"].max() * 1.24)

    for bar, (_, row) in zip(bars, steps.iterrows()):
        removed = int(row["rows_removed"])
        label = f"{int(row['rows_after']):,}"
        if removed > 0:
            label += f"  (-{removed:,})"
        ax.text(
            bar.get_width() + steps["rows_after"].max() * 0.012,
            bar.get_y() + bar.get_height() / 2,
            label,
            va="center",
            fontsize=9,
            color="#222222",
        )

    plt.tight_layout()
    out_path = out_dir / "01_cleaning_funnel.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_top10_products(df: pd.DataFrame, prod_names: pd.Series, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    """Generate side-by-side charts for Top 10 products by Quantity and Revenue."""
    prod_agg = (
        df.groupby("stock_code")
        .agg(
            total_quantity=("quantity", "sum"),
            total_revenue=("revenue", "sum"),
            transactions=("invoice_no", "size"),
            median_price=("unit_price", "median"),
        )
        .join(prod_names.rename("product_name"))
        .reset_index()
    )
    prod_agg["label"] = prod_agg["product_name"].str.slice(0, 34) + " (" + prod_agg["stock_code"] + ")"

    top_qty = prod_agg.nlargest(10, "total_quantity").copy()
    top_rev = prod_agg.nlargest(10, "total_revenue").copy()

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2))

    # Top 10 by Quantity
    ax = axes[0]
    bars0 = ax.barh(top_qty["label"], top_qty["total_quantity"], color=PRIMARY_COLOR, alpha=0.9)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
    ax.set_xlabel("Total Units Sold")
    ax.set_title("Top 10 Products by Quantity Sold")
    ax.set_xlim(0, top_qty["total_quantity"].max() * 1.18)
    for bar, val in zip(bars0, top_qty["total_quantity"]):
        ax.text(val + top_qty["total_quantity"].max() * 0.015, bar.get_y() + bar.get_height() / 2, f"{int(val):,}", va="center", fontsize=8.5)

    # Top 10 by Revenue
    ax = axes[1]
    bars1 = ax.barh(top_rev["label"], top_rev["total_revenue"], color=TEAL_COLOR, alpha=0.9)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"£{x / 1000:.0f}k"))
    ax.set_xlabel("Total Revenue (GBP)")
    ax.set_title("Top 10 Products by Revenue")
    ax.set_xlim(0, top_rev["total_revenue"].max() * 1.2)
    for bar, val in zip(bars1, top_rev["total_revenue"]):
        ax.text(val + top_rev["total_revenue"].max() * 0.015, bar.get_y() + bar.get_height() / 2, f"£{val:,.0f}", va="center", fontsize=8.5)

    plt.tight_layout()
    out_path = out_dir / "02_top10_products_quantity_and_revenue.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return top_qty, top_rev, out_path


def plot_daily_and_monthly_trends(df: pd.DataFrame, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    """Plot daily sales trend (with 7-day moving average) and monthly revenue/invoices."""
    daily = (
        df.set_index("invoice_date")
        .resample("D")
        .agg(revenue=("revenue", "sum"), quantity=("quantity", "sum"), invoices=("invoice_no", "nunique"))
        .reset_index()
    )
    daily["rev_7d_ma"] = daily["revenue"].rolling(window=7, min_periods=1).mean()

    monthly = (
        df.assign(year_month=df["invoice_date"].dt.to_period("M"))
        .groupby("year_month")
        .agg(revenue=("revenue", "sum"), quantity=("quantity", "sum"), invoices=("invoice_no", "nunique"))
        .reset_index()
    )
    monthly["month_str"] = monthly["year_month"].astype(str)

    fig, axes = plt.subplots(2, 1, figsize=(14, 9))

    # Panel 1: Daily revenue
    ax = axes[0]
    ax.plot(daily["invoice_date"], daily["revenue"], color=PRIMARY_COLOR, alpha=0.35, linewidth=1.0, label="Daily Revenue")
    ax.plot(daily["invoice_date"], daily["rev_7d_ma"], color=ACCENT_COLOR, linewidth=2.0, label="7-Day Rolling Average")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"£{x / 1000:.0f}k"))
    ax.set_title("Daily Revenue Trend (Dec 2009 – Dec 2011)")
    ax.set_ylabel("Revenue (GBP)")
    ax.set_xlabel("")
    ax.legend(frameon=True)

    # Panel 2: Monthly revenue & invoice count
    ax = axes[1]
    x = np.arange(len(monthly))
    bars = ax.bar(x, monthly["revenue"], color=PRIMARY_COLOR, alpha=0.85, label="Monthly Revenue (GBP)")
    # Highlight partial final month (Dec 2011 has only 9 days)
    bars[-1].set_color("#9ecae1")
    bars[-1].set_hatch("//")
    ax.set_xticks(x)
    ax.set_xticklabels(monthly["month_str"], rotation=45, ha="right")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"£{v / 1e6:.2f}M"))
    ax.set_ylabel("Monthly Revenue (GBP)", color=PRIMARY_COLOR)
    ax.set_title("Monthly Revenue & Unique Invoices (*2011-12 is partial: Dec 1–9 only)")

    ax2 = ax.twinx()
    ax2.plot(x, monthly["invoices"], color=ACCENT_COLOR, marker="o", linewidth=2.0, markersize=4.5, label="Unique Invoices")
    ax2.set_ylabel("Unique Invoices", color=ACCENT_COLOR)
    ax2.grid(False)

    # Combined legend
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True)

    plt.tight_layout()
    out_path = out_dir / "03_daily_and_monthly_sales_trends.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return daily, monthly, out_path


def plot_country_revenue(df: pd.DataFrame, out_dir: Path) -> tuple[pd.DataFrame, Path]:
    """Plot UK vs International share and Top 10 international markets by revenue."""
    country_agg = (
        df.groupby("country")
        .agg(
            revenue=("revenue", "sum"),
            quantity=("quantity", "sum"),
            invoices=("invoice_no", "nunique"),
            transactions=("invoice_no", "size"),
        )
        .sort_values("revenue", ascending=False)
        .reset_index()
    )
    total_rev = country_agg["revenue"].sum()
    country_agg["revenue_share_pct"] = (country_agg["revenue"] / total_rev) * 100

    uk_rev = country_agg.loc[country_agg["country"] == "United Kingdom", "revenue"].sum()
    intl_rev = total_rev - uk_rev
    top10_intl = country_agg[country_agg["country"] != "United Kingdom"].head(10).copy()

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6), gridspec_kw={"width_ratios": [1, 1.8]})

    # Left: UK vs International
    ax = axes[0]
    share_labels = ["United Kingdom", "International\n(42 Markets)"]
    share_vals = [uk_rev, intl_rev]
    colors = [PRIMARY_COLOR, TEAL_COLOR]
    wedges, texts, autotexts = ax.pie(
        share_vals,
        labels=share_labels,
        autopct="%1.1f%%",
        pctdistance=0.77,
        startangle=140,
        colors=colors,
        wedgeprops={"width": 0.45, "edgecolor": "white"},
        textprops={"fontsize": 10.5},
    )
    for autotext in autotexts:
        autotext.set_color("white")
        autotext.set_weight("bold")
    ax.set_title("Revenue Split: UK vs International")

    # Right: Top 10 Non-UK Countries
    ax = axes[1]
    bars = ax.barh(top10_intl["country"], top10_intl["revenue"], color=TEAL_COLOR, alpha=0.9)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"£{x / 1000:.0f}k"))
    ax.set_xlabel("Total Revenue (GBP)")
    ax.set_title("Top 10 International Markets by Revenue (Excl. UK)")
    ax.set_xlim(0, top10_intl["revenue"].max() * 1.24)
    for bar, (_, row) in zip(bars, top10_intl.iterrows()):
        ax.text(
            row["revenue"] + top10_intl["revenue"].max() * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"£{row['revenue']:,.0f} ({row['revenue_share_pct']:.2f}%)",
            va="center",
            fontsize=8.5,
        )

    plt.tight_layout()
    out_path = out_dir / "04_country_revenue_distribution.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return country_agg, out_path


def plot_price_distribution(df: pd.DataFrame, out_dir: Path) -> tuple[pd.DataFrame, Path]:
    """Plot product-level selling price distribution (focused range + log10 full range)."""
    prod_prices = (
        df.groupby("stock_code")
        .agg(
            median_price=("unit_price", "median"),
            mean_price=("unit_price", "mean"),
            min_price=("unit_price", "min"),
            max_price=("unit_price", "max"),
            n_distinct_prices=("unit_price", "nunique"),
            total_qty=("quantity", "sum"),
            total_rev=("revenue", "sum"),
        )
        .reset_index()
    )

    p99 = prod_prices["median_price"].quantile(0.99)
    med = prod_prices["median_price"].median()
    mean = prod_prices["median_price"].mean()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Left: Focused 0-25 GBP histogram
    ax = axes[0]
    focused = prod_prices.loc[prod_prices["median_price"] <= 25, "median_price"]
    sns.histplot(focused, bins=50, kde=True, color=PRIMARY_COLOR, ax=ax)
    ax.axvline(med, color=ACCENT_COLOR, linestyle="--", linewidth=1.8, label=f"Median: £{med:.2f}")
    ax.axvline(mean, color=TEAL_COLOR, linestyle=":", linewidth=1.8, label=f"Mean: £{mean:.2f}")
    ax.set_xlabel("Product Median Selling Price (GBP)")
    ax.set_ylabel("Number of Unique Products")
    ax.set_title(f"Product-Level Median Price (≤ £25; {100 * len(focused) / len(prod_prices):.1f}% of SKUs)")
    ax.legend()

    # Right: Log10 full distribution
    ax = axes[1]
    log_p = np.log10(prod_prices["median_price"])
    sns.histplot(log_p, bins=45, kde=True, color=TEAL_COLOR, ax=ax)
    ax.axvline(np.log10(med), color=ACCENT_COLOR, linestyle="--", linewidth=1.8, label=f"Median: £{med:.2f}")
    ax.axvline(np.log10(p99), color="#c0392b", linestyle="--", linewidth=1.6, label=f"99th Pct: £{p99:.2f}")
    ax.set_xlabel("log10(Product Median Selling Price in GBP)")
    ax.set_ylabel("Number of Unique Products")
    ax.set_title("Full Product-Level Price Distribution (Log10 Scale)")
    tick_vals = [0.1, 0.5, 1, 2, 5, 10, 25, 100, 300]
    ax.set_xticks([np.log10(v) for v in tick_vals])
    ax.set_xticklabels([f"£{v:g}" for v in tick_vals], rotation=30)
    ax.set_xlim(np.log10(0.04), np.log10(400))
    ax.legend()

    plt.tight_layout()
    out_path = out_dir / "05_product_price_distribution.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return prod_prices, out_path


def plot_quantity_distribution(df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot line-item quantity distribution (retail range + log10 full range with IQR threshold)."""
    q1, q3 = df["quantity"].quantile([0.25, 0.75])
    iqr_upper = q3 + 1.5 * (q3 - q1)
    med = df["quantity"].median()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Left: Quantity <= 50
    ax = axes[0]
    focused_q = df.loc[df["quantity"] <= 50, "quantity"]
    sns.histplot(focused_q, bins=50, color=PRIMARY_COLOR, ax=ax)
    ax.axvline(med, color=ACCENT_COLOR, linestyle="--", linewidth=1.8, label=f"Median: {med:.0f} units")
    ax.axvline(iqr_upper, color="#c0392b", linestyle="--", linewidth=1.6, label=f"IQR Upper Bound: {iqr_upper:.1f}")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
    ax.set_xlabel("Line-Item Quantity Sold")
    ax.set_ylabel("Number of Transactions")
    ax.set_title(f"Quantity Distribution (1–50 Units; {100 * len(focused_q) / len(df):.1f}% of rows)")
    ax.legend()

    # Right: Log10 full distribution
    ax = axes[1]
    log_q = np.log10(df["quantity"])
    sns.histplot(log_q, bins=40, color=TEAL_COLOR, ax=ax)
    ax.axvline(np.log10(iqr_upper), color="#c0392b", linestyle="--", linewidth=1.6, label=f"IQR Bound ({iqr_upper:.1f})")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
    tick_vals = [1, 2, 5, 12, 24, 50, 100, 500, 2000, 10000]
    ax.set_xticks([np.log10(v) for v in tick_vals])
    ax.set_xticklabels([f"{v:,}" for v in tick_vals], rotation=35)
    ax.set_xlabel("Quantity Sold (Log10 Scale)")
    ax.set_ylabel("Number of Transactions")
    ax.set_title("Full Quantity Distribution Showing Wholesale Right Tail")
    ax.legend()

    plt.tight_layout()
    out_path = out_dir / "06_quantity_distribution.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_seasonality(df: pd.DataFrame, out_dir: Path) -> tuple[dict[str, object], Path]:
    """Plot monthly (Year 1 vs Year 2), day-of-week, and hour-of-day sales seasonality."""
    tmp = df.assign(
        year=df["invoice_date"].dt.year,
        month=df["invoice_date"].dt.month,
        dow=df["invoice_date"].dt.dayofweek,
        hour=df["invoice_date"].dt.hour,
    )

    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    # Exclude partial Dec 2011 from Dec comparison or mark it explicitly
    m2010 = tmp[tmp["year"] == 2010].groupby("month")["revenue"].sum().reindex(range(1, 13))
    m2011 = tmp[tmp["year"] == 2011].groupby("month")["revenue"].sum().reindex(range(1, 13))
    dow_rev = tmp.groupby("dow")["revenue"].sum().reindex(range(7), fill_value=0)
    hour_rev = tmp.groupby("hour")["revenue"].sum().sort_index()

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    # Panel 1: Month-of-year seasonality (2010 vs 2011)
    ax = axes[0]
    x = np.arange(12)
    w = 0.38
    ax.bar(x - w / 2, m2010.values, width=w, color=PRIMARY_COLOR, alpha=0.9, label="2010 (Full Year)")
    bars_2011 = ax.bar(x + w / 2, m2011.values, width=w, color=ACCENT_COLOR, alpha=0.9, label="2011 (Dec partial: 9d)")
    bars_2011[-1].set_hatch("//")
    bars_2011[-1].set_alpha(0.55)
    ax.set_xticks(x)
    ax.set_xticklabels(month_names, rotation=45)
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"£{v / 1e6:.1f}M"))
    ax.set_ylabel("Revenue (GBP)")
    ax.set_title("Monthly Seasonality (2010 vs 2011)")
    ax.legend(fontsize=8.5)

    # Panel 2: Day of Week
    ax = axes[1]
    ax.bar(dow_names, dow_rev.values, color=TEAL_COLOR, alpha=0.9)
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"£{v / 1e6:.1f}M"))
    ax.set_ylabel("Total Revenue (GBP)")
    ax.set_title("Revenue by Day of Week")

    # Panel 3: Hour of Day
    ax = axes[2]
    ax.plot(hour_rev.index, hour_rev.values, marker="o", color=PRIMARY_COLOR, linewidth=2.2)
    ax.fill_between(hour_rev.index, hour_rev.values, color=PRIMARY_COLOR, alpha=0.12)
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"£{v / 1e6:.1f}M"))
    ax.set_xlabel("Hour of Day (24h)")
    ax.set_ylabel("Total Revenue (GBP)")
    ax.set_title("Revenue by Hour of Day")
    ax.set_xticks(hour_rev.index)

    plt.tight_layout()
    out_path = out_dir / "07_sales_seasonality.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    seasonality_stats = {
        "peak_full_month_2010": month_names[int(m2010.idxmax()) - 1],
        "peak_full_month_2010_rev": round(float(m2010.max()), 2),
        "peak_full_month_2011": month_names[int(m2011.iloc[:11].idxmax()) - 1],
        "peak_full_month_2011_rev": round(float(m2011.iloc[:11].max()), 2),
        "q4_oct_nov_share_2010_pct": round(float((m2010.loc[[10, 11]].sum() / m2010.sum()) * 100), 2),
        "top_day_of_week": dow_names[int(dow_rev.idxmax())],
        "lowest_day_of_week": dow_names[int(dow_rev.idxmin())],
        "peak_hour": int(hour_rev.idxmax()),
        "saturday_revenue": round(float(dow_rev.loc[5]), 2),
    }
    return seasonality_stats, out_path


def plot_price_vs_quantity(df: pd.DataFrame, out_dir: Path) -> tuple[dict[str, object], Path]:
    """Explore relationship between selling price and quantity sold (overall & price bands)."""
    # Compute correlations at transaction and product-aggregated levels
    log_p = np.log10(df["unit_price"])
    log_q = np.log10(df["quantity"])
    spearman_tx = float(df["unit_price"].corr(df["quantity"], method="spearman"))
    pearson_log_tx = float(log_p.corr(log_q, method="pearson"))

    prod_level = (
        df.groupby("stock_code")
        .agg(
            median_price=("unit_price", "median"),
            total_qty=("quantity", "sum"),
            avg_order_qty=("quantity", "mean"),
            n_distinct_prices=("unit_price", "nunique"),
            n_tx=("invoice_no", "size"),
        )
        .reset_index()
    )
    spearman_prod_avg = float(prod_level["median_price"].corr(prod_level["avg_order_qty"], method="spearman"))
    spearman_prod_tot = float(prod_level["median_price"].corr(prod_level["total_qty"], method="spearman"))

    # Price bands
    bins = [0, 1.0, 2.0, 5.0, 10.0, 25.0, np.inf]
    band_labels = ["≤ £1", "£1–£2", "£2–£5", "£5–£10", "£10–£25", "> £25"]
    band_df = (
        df.assign(price_band=pd.cut(df["unit_price"], bins=bins, labels=band_labels))
        .groupby("price_band", observed=False)
        .agg(
            transactions=("quantity", "size"),
            mean_qty=("quantity", "mean"),
            median_qty=("quantity", "median"),
            total_revenue=("revenue", "sum"),
        )
        .reset_index()
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))

    # Left: Product-level log-log scatter with linear fit (one point per SKU)
    ax = axes[0]
    x_val = np.log10(prod_level["median_price"])
    y_val = np.log10(prod_level["avg_order_qty"])
    hb = ax.hexbin(x_val, y_val, gridsize=38, cmap="Blues", mincnt=1, bins="log")
    fig.colorbar(hb, ax=ax, label="log10(Product Count)")

    # Fit OLS slope in log-log space (cross-sectional elasticity illustration)
    valid_mask = np.isfinite(x_val) & np.isfinite(y_val)
    slope, intercept = np.polyfit(x_val[valid_mask], y_val[valid_mask], 1)
    x_line = np.linspace(x_val[valid_mask].quantile(0.01), x_val[valid_mask].quantile(0.99), 100)
    ax.plot(
        x_line,
        slope * x_line + intercept,
        color=ACCENT_COLOR,
        linewidth=2.2,
        label=f"Log-Log Fit (slope = {slope:.2f})\nSpearman r = {spearman_prod_avg:.2f}",
    )
    tick_p = [0.1, 0.5, 1, 2, 5, 10, 25, 100]
    ax.set_xticks([np.log10(v) for v in tick_p])
    ax.set_xticklabels([f"£{v:g}" for v in tick_p])
    ax.set_xlim(np.log10(0.04), np.log10(350))
    tick_q = [1, 2, 5, 10, 25, 100, 500]
    ax.set_yticks([np.log10(v) for v in tick_q])
    ax.set_yticklabels([f"{v:g}" for v in tick_q])
    ax.set_xlabel("Product Median Selling Price (Log10 Scale)")
    ax.set_ylabel("Average Quantity per Transaction (Log10 Scale)")
    ax.set_title("Product Price vs Average Quantity Sold (All SKUs)")
    ax.legend(loc="upper right", frameon=True)

    # Right: Mean & Median Quantity by Price Band
    ax = axes[1]
    x_b = np.arange(len(band_df))
    bars = ax.bar(x_b, band_df["mean_qty"], color=PRIMARY_COLOR, alpha=0.88, label="Mean Quantity / Line")
    ax.plot(x_b, band_df["median_qty"], color=ACCENT_COLOR, marker="o", linewidth=2.2, label="Median Quantity / Line")
    ax.set_xticks(x_b)
    ax.set_xticklabels(band_df["price_band"])
    ax.set_xlabel("Selling Price Band")
    ax.set_ylabel("Quantity per Line Item")
    ax.set_title("Order Quantity Drops Sharply as Unit Price Increases")
    ax.set_ylim(0, band_df["mean_qty"].max() * 1.18)
    for bar, val in zip(bars, band_df["mean_qty"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + band_df["mean_qty"].max() * 0.025, f"{val:.1f}", ha="center", fontsize=9)
    ax.legend(frameon=True)

    plt.tight_layout()
    out_path = out_dir / "08_price_vs_quantity_relationship.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    # Dynamic pricing readiness check: how many SKUs have observed historical price variation?
    multi_price_skus = int((prod_level["n_distinct_prices"] >= 2).sum())
    rich_price_skus = int(((prod_level["n_distinct_prices"] >= 3) & (prod_level["n_tx"] >= 50)).sum())

    stats = {
        "tx_spearman_price_qty": round(spearman_tx, 4),
        "tx_pearson_log_price_log_qty": round(pearson_log_tx, 4),
        "prod_spearman_price_avg_qty": round(spearman_prod_avg, 4),
        "prod_spearman_price_total_qty": round(spearman_prod_tot, 4),
        "prod_log_log_slope": round(float(slope), 4),
        "skus_with_2plus_prices": multi_price_skus,
        "skus_with_2plus_prices_pct": round(100 * multi_price_skus / len(prod_level), 2),
        "skus_with_3plus_prices_and_50plus_tx": rich_price_skus,
        "price_bands": band_df.to_dict(orient="records"),
    }
    return stats, out_path


def write_findings_markdown(metrics: dict[str, object], summary_df: pd.DataFrame, out_path: Path) -> None:
    """Write a clear, structured Phase 1 EDA findings report to reports/phase1_eda/."""
    lines = [
        "# AdaptPrice — Phase 1: Data Cleaning & Exploratory Data Analysis Findings",
        "",
        "## 1. Executive Summary",
        f"- **Raw records (both worksheets combined):** {metrics['raw_rows']:,}",
        f"- **Final cleaned valid product sales:** {metrics['cleaned_rows']:,} ({metrics['retained_pct']:.2f}% retained)",
        f"- **Total rows removed:** {metrics['total_removed']:,} ({100 - metrics['retained_pct']:.2f}%)",
        f"- **Date coverage:** {metrics['date_min']} to {metrics['date_max']}",
        f"- **Total valid sales revenue:** £{metrics['total_revenue']:,.2f}",
        f"- **Total units sold:** {metrics['total_units_sold']:,}",
        f"- **Unique valid invoices (orders):** {metrics['unique_invoices']:,}",
        f"- **Unique products (standardised `stock_code`):** {metrics['unique_products']:,}",
        f"- **Unique registered customers (`customer_id`):** {metrics['unique_customers']:,}",
        f"- **Guest / unregistered transactions (missing `customer_id`):** {metrics['missing_customer_id_rows']:,} rows ({metrics['missing_customer_id_pct']:.2f}% of sales, {metrics['missing_customer_id_rev_pct']:.2f}% of revenue)",
        f"- **Countries / markets:** {metrics['unique_countries']:,} (UK accounts for {metrics['uk_revenue_share_pct']:.2f}% of revenue)",
        "",
        "## 2. Step-by-Step Cleaning Audit",
        "",
        "| Step | Operation | Rows Before | Rows Removed | Rows After | % of Raw |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for _, row in summary_df.iterrows():
        lines.append(
            f"| {int(row['step_number'])} | {row['step_name']} | "
            f"{int(row['rows_before']):,} | {int(row['rows_removed']):,} | "
            f"{int(row['rows_after']):,} | {row['pct_removed_of_raw']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 3. Top 10 Products by Quantity Sold",
            "",
            "| Rank | Stock Code | Product Description | Total Units | Total Revenue (£) | Median Price (£) |",
            "|---:|---|---|---:|---:|---:|",
        ]
    )
    for idx, r in enumerate(metrics["top10_by_quantity"], start=1):
        lines.append(
            f"| {idx} | `{r['stock_code']}` | {r['product_name']} | "
            f"{int(r['total_quantity']):,} | £{r['total_revenue']:,.2f} | £{r['median_price']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Top 10 Products by Revenue",
            "",
            "| Rank | Stock Code | Product Description | Total Revenue (£) | Total Units | Median Price (£) |",
            "|---:|---|---|---:|---:|---:|",
        ]
    )
    for idx, r in enumerate(metrics["top10_by_revenue"], start=1):
        lines.append(
            f"| {idx} | `{r['stock_code']}` | {r['product_name']} | "
            f"£{r['total_revenue']:,.2f} | {int(r['total_quantity']):,} | £{r['median_price']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 5. Key Distributional & Pricing Insights",
            f"- **Product-level median selling price:** Median £{metrics['price_stats']['product_median_price_median']:.2f}, "
            f"Mean £{metrics['price_stats']['product_median_price_mean']:.2f}, "
            f"IQR £{metrics['price_stats']['product_median_price_q1']:.2f}–£{metrics['price_stats']['product_median_price_q3']:.2f}, "
            f"99th percentile £{metrics['price_stats']['product_median_price_p99']:.2f}.",
            f"- **Line-item quantity:** Median {metrics['quantity_stats']['median']:.0f} units, "
            f"Mean {metrics['quantity_stats']['mean']:.2f} units, IQR {metrics['quantity_stats']['q1']:.0f}–{metrics['quantity_stats']['q3']:.0f}, "
            f"IQR upper flag threshold {metrics['quantity_stats']['iqr_upper']:.1f} units "
            f"({metrics['quantity_stats']['iqr_outlier_rows']:,} bulk/wholesale rows flagged & preserved).",
            f"- **Price–quantity relationship:** Negative monotonic association — "
            f"transaction-level Spearman r = {metrics['price_qty_stats']['tx_spearman_price_qty']:.3f} "
            f"(product-level price vs avg order qty Spearman r = {metrics['price_qty_stats']['prod_spearman_price_avg_qty']:.3f}, "
            f"log-log slope = {metrics['price_qty_stats']['prod_log_log_slope']:.2f}).",
            f"- **Dynamic pricing readiness:** {metrics['price_qty_stats']['skus_with_2plus_prices']:,} products "
            f"({metrics['price_qty_stats']['skus_with_2plus_prices_pct']:.1f}% of SKUs) have at least 2 distinct observed historical prices, "
            f"and {metrics['price_qty_stats']['skus_with_3plus_prices_and_50plus_tx']:,} active products have 3+ distinct price points with 50+ transactions.",
            f"- **Seasonality:** Strong Q4 pre-Christmas surge (Nov 2010 peak: £{metrics['seasonality']['peak_full_month_2010_rev']:,.0f}; "
            f"Nov 2011 peak: £{metrics['seasonality']['peak_full_month_2011_rev']:,.0f}). "
            f"Highest weekday revenue on **{metrics['seasonality']['top_day_of_week']}**, "
            f"peak hour at **{metrics['seasonality']['peak_hour']}:00**, and virtually no Saturday sales "
            f"(£{metrics['seasonality']['saturday_revenue']:,.2f}) reflecting B2B/wholesale operating patterns.",
            "",
            "## 6. Generated Charts",
            "- `01_cleaning_funnel.png`",
            "- `02_top10_products_quantity_and_revenue.png`",
            "- `03_daily_and_monthly_sales_trends.png`",
            "- `04_country_revenue_distribution.png`",
            "- `05_product_price_distribution.png`",
            "- `06_quantity_distribution.png`",
            "- `07_sales_seasonality.png`",
            "- `08_price_vs_quantity_relationship.png`",
        ]
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_eda() -> dict[str, object]:
    """Execute all Phase 1 EDA computations and save charts and summary artifacts."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    df, summary_df = load_cleaned_data()
    prod_names = build_product_name_lookup(df)

    print(f"[AdaptPrice EDA] Loaded cleaned dataset: {len(df):,} rows")

    plot_cleaning_funnel(summary_df, REPORT_DIR)
    top_qty, top_rev, _ = plot_top10_products(df, prod_names, REPORT_DIR)
    daily, monthly, _ = plot_daily_and_monthly_trends(df, REPORT_DIR)
    country_agg, _ = plot_country_revenue(df, REPORT_DIR)
    prod_prices, _ = plot_price_distribution(df, REPORT_DIR)
    plot_quantity_distribution(df, REPORT_DIR)
    seasonality_stats, _ = plot_seasonality(df, REPORT_DIR)
    price_qty_stats, _ = plot_price_vs_quantity(df, REPORT_DIR)

    raw_rows = int(summary_df.loc[summary_df["step_number"] == 0, "rows_before"].iloc[0])
    cleaned_rows = len(df)
    total_rev = float(df["revenue"].sum())
    uk_rev = float(country_agg.loc[country_agg["country"] == "United Kingdom", "revenue"].sum())
    missing_cust_mask = ~df["has_customer_id"]

    q1_q, q3_q = df["quantity"].quantile([0.25, 0.75])
    iqr_q = q3_q - q1_q
    q1_p, q3_p = df["unit_price"].quantile([0.25, 0.75])
    iqr_p = q3_p - q1_p

    metrics = {
        "raw_rows": raw_rows,
        "cleaned_rows": cleaned_rows,
        "total_removed": raw_rows - cleaned_rows,
        "retained_pct": round(100 * cleaned_rows / raw_rows, 2),
        "date_min": str(df["invoice_date"].min()),
        "date_max": str(df["invoice_date"].max()),
        "total_revenue": round(total_rev, 2),
        "total_units_sold": int(df["quantity"].sum()),
        "unique_invoices": int(df["invoice_no"].nunique()),
        "unique_products": int(df["stock_code"].nunique()),
        "unique_customers": int(df["customer_id"].dropna().nunique()),
        "unique_countries": int(df["country"].nunique()),
        "avg_order_value": round(total_rev / df["invoice_no"].nunique(), 2),
        "avg_line_revenue": round(float(df["revenue"].mean()), 2),
        "missing_customer_id_rows": int(missing_cust_mask.sum()),
        "missing_customer_id_pct": round(float(missing_cust_mask.mean() * 100), 2),
        "missing_customer_id_rev_pct": round(float(df.loc[missing_cust_mask, "revenue"].sum() / total_rev * 100), 2),
        "uk_revenue": round(uk_rev, 2),
        "uk_revenue_share_pct": round(100 * uk_rev / total_rev, 2),
        "top5_countries": country_agg.head(5).to_dict(orient="records"),
        "top10_by_quantity": top_qty[["stock_code", "product_name", "total_quantity", "total_revenue", "median_price"]].to_dict(orient="records"),
        "top10_by_revenue": top_rev[["stock_code", "product_name", "total_revenue", "total_quantity", "median_price"]].to_dict(orient="records"),
        "price_stats": {
            "tx_min": round(float(df["unit_price"].min()), 4),
            "tx_q1": round(float(q1_p), 2),
            "tx_median": round(float(df["unit_price"].median()), 2),
            "tx_mean": round(float(df["unit_price"].mean()), 2),
            "tx_q3": round(float(q3_p), 2),
            "tx_p99": round(float(df["unit_price"].quantile(0.99)), 2),
            "tx_max": round(float(df["unit_price"].max()), 2),
            "tx_iqr_upper": round(float(q3_p + 1.5 * iqr_p), 2),
            "tx_iqr_outlier_rows": int(df["is_price_outlier_iqr"].sum()),
            "product_median_price_q1": round(float(prod_prices["median_price"].quantile(0.25)), 2),
            "product_median_price_median": round(float(prod_prices["median_price"].median()), 2),
            "product_median_price_mean": round(float(prod_prices["median_price"].mean()), 2),
            "product_median_price_q3": round(float(prod_prices["median_price"].quantile(0.75)), 2),
            "product_median_price_p99": round(float(prod_prices["median_price"].quantile(0.99)), 2),
        },
        "quantity_stats": {
            "min": int(df["quantity"].min()),
            "q1": round(float(q1_q), 2),
            "median": round(float(df["quantity"].median()), 2),
            "mean": round(float(df["quantity"].mean()), 2),
            "q3": round(float(q3_q), 2),
            "p99": round(float(df["quantity"].quantile(0.99)), 2),
            "max": int(df["quantity"].max()),
            "iqr_upper": round(float(q3_q + 1.5 * iqr_q), 2),
            "iqr_outlier_rows": int(df["is_qty_outlier_iqr"].sum()),
        },
        "seasonality": seasonality_stats,
        "price_qty_stats": price_qty_stats,
        "monthly_summary": monthly[["month_str", "revenue", "quantity", "invoices"]].to_dict(orient="records"),
        "daily_avg_revenue": round(float(daily["revenue"].mean()), 2),
        "daily_max_revenue": round(float(daily["revenue"].max()), 2),
        "daily_max_date": str(daily.loc[daily["revenue"].idxmax(), "invoice_date"].date()),
    }

    metrics_path = REPORT_DIR / "eda_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    findings_path = REPORT_DIR / "eda_findings.md"
    write_findings_markdown(metrics, summary_df, findings_path)

    print(f"[AdaptPrice EDA] Saved 8 charts, {metrics_path.name}, and {findings_path.name} -> {REPORT_DIR}")
    return metrics


if __name__ == "__main__":
    run_eda()
