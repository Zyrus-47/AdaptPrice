"""AdaptPrice Phase 2: Product-Level Price Elasticity Estimation.

Estimates within-product price elasticity using log-log OLS regression:

    log(daily_quantity) = intercept + elasticity * log(avg_price) + error

Key methodological safeguards:
1. Strictly within-product variation (grouped by `stock_code`, never cross-product).
2. Explicit eligibility filters (`ELASTICITY_MIN_OBSERVATIONS`,
   `ELASTICITY_MIN_DISTINCT_PRICES`, `ELASTICITY_MIN_PRICE_CV` in `config.py`).
3. Full uncertainty and goodness-of-fit diagnostics (standard error, 95% CI,
   t-statistic, p-value, R-squared, quality tier).
4. Wholesale / quantity-discount sensitivity check (`elasticity_retail` computed
   excluding wholesale bulk-outlier days) plus a training-period-only estimate
   (`elasticity_train`) to prevent leakage into Phase 3 evaluation.
5. Observational caveat: observational log-log regressions measure historical
   price-demand co-movement and do NOT prove causal price effects (confounders
   include seasonality, promotions, and volume discounts).

Outputs:
  - Data/processed/price_elasticity.csv
  - reports/phase2/01_elasticity_distribution.png
  - reports/phase2/02_most_and_least_price_sensitive.png
  - reports/phase2/03_wholesale_discount_bias_check.png
  - reports/phase2/elasticity_summary.json

Usage:
    python src/price_elasticity.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
    }
)

PRIMARY_COLOR = "#1f5a96"
TEAL_COLOR = "#1b9e77"
ACCENT_COLOR = "#d95f02"
MUTED_COLOR = "#7f8c8d"


def fit_log_log_ols(
    prices: np.ndarray,
    quantities: np.ndarray,
    confidence_level: float = config.ELASTICITY_CONFIDENCE_LEVEL,
) -> dict[str, float]:
    """Fit OLS regression log(quantity) = intercept + elasticity * log(price).

    Uses closed-form OLS formulas and Student's t critical value for the
    slope confidence interval and two-sided p-value.
    """
    mask = np.isfinite(prices) & np.isfinite(quantities) & (prices > 0) & (quantities > 0)
    x = np.log(prices[mask])
    y = np.log(quantities[mask])
    n = len(x)

    if n < 3 or np.allclose(x, x[0]):
        return {
            "elasticity": np.nan,
            "intercept": np.nan,
            "std_error": np.nan,
            "ci_lower_95": np.nan,
            "ci_upper_95": np.nan,
            "t_stat": np.nan,
            "p_value": np.nan,
            "r_squared": np.nan,
        }

    x_mean = x.mean()
    y_mean = y.mean()
    dx = x - x_mean
    dy = y - y_mean
    sxx = float(np.dot(dx, dx))
    syy = float(np.dot(dy, dy))
    sxy = float(np.dot(dx, dy))

    if sxx <= 1e-12:
        return {
            "elasticity": np.nan,
            "intercept": np.nan,
            "std_error": np.nan,
            "ci_lower_95": np.nan,
            "ci_upper_95": np.nan,
            "t_stat": np.nan,
            "p_value": np.nan,
            "r_squared": np.nan,
        }

    slope = sxy / sxx
    intercept = float(y_mean - slope * x_mean)
    residuals = y - (intercept + slope * x)
    sse = float(np.dot(residuals, residuals))
    dof = n - 2

    mse = sse / dof if dof > 0 else np.nan
    std_err = float(np.sqrt(mse / sxx)) if np.isfinite(mse) and mse >= 0 else np.nan

    if np.isfinite(std_err) and std_err > 1e-12:
        t_stat = float(slope / std_err)
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=dof))
        alpha = 1.0 - confidence_level
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=dof))
        ci_low = float(slope - t_crit * std_err)
        ci_high = float(slope + t_crit * std_err)
    else:
        t_stat = np.nan
        p_val = np.nan
        ci_low = np.nan
        ci_high = np.nan

    r_squared = float(1.0 - (sse / syy)) if syy > 1e-12 else 0.0
    r_squared = max(0.0, min(1.0, r_squared))

    return {
        "elasticity": round(float(slope), 4),
        "intercept": round(intercept, 4),
        "std_error": round(std_err, 4) if np.isfinite(std_err) else np.nan,
        "ci_lower_95": round(ci_low, 4) if np.isfinite(ci_low) else np.nan,
        "ci_upper_95": round(ci_high, 4) if np.isfinite(ci_high) else np.nan,
        "t_stat": round(t_stat, 4) if np.isfinite(t_stat) else np.nan,
        "p_value": round(p_val, 6) if np.isfinite(p_val) else np.nan,
        "r_squared": round(r_squared, 4),
    }


def classify_quality_tier(row: dict[str, object]) -> str:
    """Assign transparent reliability tier to an elasticity estimate."""
    if row["elasticity_status"] != "estimated" or pd.isna(row["elasticity"]):
        return "insufficient_data"

    n_obs = int(row["n_observations"])
    p_val = row["p_value"]
    r2 = row["r_squared"]
    se = row["std_error"]
    elast = row["elasticity"]

    # High confidence: ample observations, statistically significant (p < 0.05),
    # non-trivial explanatory power, and reasonable standard error
    if (
        n_obs >= config.ELASTICITY_HIGH_CONF_MIN_OBS
        and pd.notna(p_val)
        and p_val < config.ELASTICITY_HIGH_CONF_PVALUE
        and pd.notna(r2)
        and r2 >= config.ELASTICITY_HIGH_CONF_MIN_R2
        and pd.notna(se)
        and se < 1.0
        and -10.0 <= elast <= 5.0
    ):
        return "high_confidence"

    if pd.notna(p_val) and p_val < 0.10 and pd.notna(se) and se < 2.0 and -10.0 <= elast <= 5.0:
        return "moderate_confidence"

    return "low_confidence"


def classify_sensitivity(elasticity: float, status: str) -> str:
    """Categorise economic price sensitivity while flagging positive/confounded slopes."""
    if status != "estimated" or pd.isna(elasticity):
        return "insufficient_data"
    if elasticity < -1.5:
        return "highly_elastic (< -1.5)"
    if elasticity < -1.0:
        return "elastic (-1.5 to -1.0)"
    if elasticity < 0.0:
        return "inelastic (-1.0 to 0.0)"
    return "positive_or_confounded (>= 0.0)"


def load_product_names(cleaned_path: Path = config.CLEANED_DATA_PATH) -> pd.Series:
    """Get canonical display description (mode) per stock_code for reporting only."""
    df = pd.read_csv(cleaned_path, usecols=["stock_code", "description"], dtype=str)
    return df.groupby("stock_code")["description"].agg(lambda s: s.value_counts().index[0])


def estimate_all_product_elasticities(
    daily_df: pd.DataFrame,
    product_names: pd.Series | None = None,
) -> pd.DataFrame:
    """Estimate product-level price elasticity for every SKU in the product-day table."""
    records: list[dict[str, object]] = []

    for stock_code, group in daily_df.groupby("stock_code", sort=True):
        prices = group["avg_price"].to_numpy(dtype=float)
        quantities = group["daily_quantity"].to_numpy(dtype=float)
        n_obs = len(group)
        n_distinct_prices = int(np.unique(np.round(prices, 2)).size)
        price_mean = float(np.mean(prices))
        price_std = float(np.std(prices, ddof=1)) if n_obs > 1 else 0.0
        price_cv = float(price_std / price_mean) if price_mean > 0 else 0.0
        wholesale_share = float(group["has_wholesale_order"].mean())

        # Check eligibility criteria
        reasons: list[str] = []
        if n_obs < config.ELASTICITY_MIN_OBSERVATIONS:
            reasons.append(f"n_obs<{config.ELASTICITY_MIN_OBSERVATIONS}")
        if n_distinct_prices < config.ELASTICITY_MIN_DISTINCT_PRICES:
            reasons.append(f"distinct_prices<{config.ELASTICITY_MIN_DISTINCT_PRICES}")
        if price_cv < config.ELASTICITY_MIN_PRICE_CV:
            reasons.append(f"price_cv<{config.ELASTICITY_MIN_PRICE_CV:.2f}")

        if reasons:
            status = "insufficient_data"
            insufficient_reason = "; ".join(reasons)
            ols_all = {
                "elasticity": np.nan,
                "intercept": np.nan,
                "std_error": np.nan,
                "ci_lower_95": np.nan,
                "ci_upper_95": np.nan,
                "t_stat": np.nan,
                "p_value": np.nan,
                "r_squared": np.nan,
            }
        else:
            status = "estimated"
            insufficient_reason = ""
            ols_all = fit_log_log_ols(prices, quantities)

        # Sensitivity check 1: Retail-only days (excluding wholesale bulk-outlier days)
        retail_sub = group[~group["has_wholesale_order"]]
        n_retail_obs = len(retail_sub)
        n_retail_prices = int(np.unique(np.round(retail_sub["avg_price"].to_numpy(dtype=float), 2)).size) if n_retail_obs > 0 else 0
        retail_cv = (
            float(retail_sub["avg_price"].std(ddof=1) / retail_sub["avg_price"].mean())
            if n_retail_obs > 1 and retail_sub["avg_price"].mean() > 0
            else 0.0
        )
        if (
            n_retail_obs >= config.ELASTICITY_MIN_RETAIL_OBS
            and n_retail_prices >= config.ELASTICITY_MIN_DISTINCT_PRICES
            and retail_cv >= config.ELASTICITY_MIN_PRICE_CV
        ):
            ols_retail = fit_log_log_ols(
                retail_sub["avg_price"].to_numpy(dtype=float),
                retail_sub["daily_quantity"].to_numpy(dtype=float),
            )
            elasticity_retail = ols_retail["elasticity"]
            r2_retail = ols_retail["r_squared"]
        else:
            elasticity_retail = np.nan
            r2_retail = np.nan

        # Sensitivity check 2: Training-period-only elasticity (strictly < TRAIN_TEST_SPLIT_DATE)
        train_sub = group[group["dataset_split"] == "train"]
        n_train_obs = len(train_sub)
        n_train_prices = int(np.unique(np.round(train_sub["avg_price"].to_numpy(dtype=float), 2)).size) if n_train_obs > 0 else 0
        train_cv = (
            float(train_sub["avg_price"].std(ddof=1) / train_sub["avg_price"].mean())
            if n_train_obs > 1 and train_sub["avg_price"].mean() > 0
            else 0.0
        )
        if (
            n_train_obs >= config.ELASTICITY_MIN_OBSERVATIONS
            and n_train_prices >= config.ELASTICITY_MIN_DISTINCT_PRICES
            and train_cv >= config.ELASTICITY_MIN_PRICE_CV
        ):
            ols_train = fit_log_log_ols(
                train_sub["avg_price"].to_numpy(dtype=float),
                train_sub["daily_quantity"].to_numpy(dtype=float),
            )
            elasticity_train = ols_train["elasticity"]
        else:
            elasticity_train = np.nan

        wholesale_bias_shift = (
            round(float(ols_all["elasticity"] - elasticity_retail), 4)
            if pd.notna(ols_all["elasticity"]) and pd.notna(elasticity_retail)
            else np.nan
        )

        record = {
            "stock_code": stock_code,
            "product_name": product_names.get(stock_code, "") if product_names is not None else "",
            "elasticity_status": status,
            "insufficient_reason": insufficient_reason,
            "n_observations": n_obs,
            "n_distinct_prices": n_distinct_prices,
            "price_min": round(float(np.min(prices)), 4),
            "price_median": round(float(np.median(prices)), 4),
            "price_max": round(float(np.max(prices)), 4),
            "price_cv": round(price_cv, 4),
            "total_quantity": int(group["daily_quantity"].sum()),
            "total_revenue": round(float(group["daily_revenue"].sum()), 2),
            "wholesale_day_share": round(wholesale_share, 4),
            "elasticity": ols_all["elasticity"],
            "intercept": ols_all["intercept"],
            "std_error": ols_all["std_error"],
            "ci_lower_95": ols_all["ci_lower_95"],
            "ci_upper_95": ols_all["ci_upper_95"],
            "t_stat": ols_all["t_stat"],
            "p_value": ols_all["p_value"],
            "r_squared": ols_all["r_squared"],
            "n_retail_obs": n_retail_obs,
            "elasticity_retail": elasticity_retail,
            "r_squared_retail": r2_retail,
            "wholesale_bias_shift": wholesale_bias_shift,
            "n_train_obs": n_train_obs,
            "elasticity_train": elasticity_train,
        }
        record["quality_tier"] = classify_quality_tier(record)
        record["sensitivity_category"] = classify_sensitivity(record["elasticity"], status)
        records.append(record)

    result_df = pd.DataFrame(records)
    return result_df.sort_values(["quality_tier", "total_revenue"], ascending=[True, False]).reset_index(drop=True)


def generate_elasticity_charts(elast_df: pd.DataFrame, out_dir: Path) -> None:
    """Create Phase 2 visualisations of elasticity distributions and wholesale sensitivity."""
    out_dir.mkdir(parents=True, exist_ok=True)
    est = elast_df[elast_df["elasticity_status"] == "estimated"].copy()

    # ------------------------------------------------------------------
    # Chart 1: Elasticity Distribution & Sensitivity Breakdown
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))

    ax = axes[0]
    e_all_clip = est["elasticity"].clip(-5, 3)
    e_ret_clip = est["elasticity_retail"].dropna().clip(-5, 3)
    sns.histplot(e_all_clip, bins=45, kde=True, color=PRIMARY_COLOR, alpha=0.55, label=f"All Days (median={est['elasticity'].median():.2f})", ax=ax)
    sns.histplot(e_ret_clip, bins=45, kde=True, color=TEAL_COLOR, alpha=0.45, label=f"Retail-Only (median={est['elasticity_retail'].median():.2f})", ax=ax)
    ax.axvline(-1.0, color="#c0392b", linestyle="--", linewidth=1.6, label="Unit Elasticity (-1.0)")
    ax.axvline(0.0, color="#222222", linestyle=":", linewidth=1.4, label="Zero Elasticity (0.0)")
    ax.set_xlabel("Estimated Price Elasticity (clipped to [-5, 3] for display)")
    ax.set_ylabel("Number of Products")
    ax.set_title(f"Distribution of Within-Product Price Elasticity (n = {len(est):,} SKUs)")
    ax.legend(fontsize=8.5)

    ax = axes[1]
    cat_order = [
        "highly_elastic (< -1.5)",
        "elastic (-1.5 to -1.0)",
        "inelastic (-1.0 to 0.0)",
        "positive_or_confounded (>= 0.0)",
        "insufficient_data",
    ]
    cat_counts = elast_df["sensitivity_category"].value_counts().reindex(cat_order, fill_value=0)
    palette = ["#c0392b", ACCENT_COLOR, PRIMARY_COLOR, "#9b59b6", MUTED_COLOR]
    bars = ax.barh(cat_counts.index, cat_counts.values, color=palette, alpha=0.9)
    ax.invert_yaxis()
    ax.set_xlabel("Number of Products (SKUs)")
    ax.set_title("SKU Classification by Price Sensitivity & Data Sufficiency")
    ax.set_xlim(0, cat_counts.max() * 1.24)
    for bar, val in zip(bars, cat_counts.values):
        ax.text(
            val + cat_counts.max() * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{int(val):,} ({100 * val / len(elast_df):.1f}%)",
            va="center",
            fontsize=9,
        )

    plt.tight_layout()
    fig.savefig(out_dir / "01_elasticity_distribution.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Chart 2: Most vs Least Price-Sensitive High-Confidence Products
    # ------------------------------------------------------------------
    hc = elast_df[(elast_df["quality_tier"] == "high_confidence") & (elast_df["elasticity"] < 0)].copy()
    hc_focus = hc[hc["total_revenue"] >= 5000].copy()
    if len(hc_focus) < 20:
        hc_focus = hc.copy()

    most_sens = hc_focus.nsmallest(10, "elasticity").copy()
    least_sens = hc_focus.nlargest(10, "elasticity").copy()

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.0))

    # Left: Most price-sensitive (most negative elasticity)
    ax = axes[0]
    labels_m = most_sens["product_name"].str.slice(0, 30) + " (" + most_sens["stock_code"] + ")"
    err_m = 1.96 * most_sens["std_error"]
    ax.barh(labels_m, most_sens["elasticity"], xerr=err_m, color="#c0392b", alpha=0.88, capsize=3)
    ax.invert_yaxis()
    ax.axvline(-1.0, color="#222222", linestyle="--", linewidth=1.2)
    ax.set_xlabel("Estimated Price Elasticity (± 95% CI)")
    ax.set_title("Top 10 Most Price-Sensitive Products\n(High-Confidence, Revenue ≥ £5k)")

    # Right: Least price-sensitive (negative elasticity closest to 0)
    ax = axes[1]
    labels_l = least_sens["product_name"].str.slice(0, 30) + " (" + least_sens["stock_code"] + ")"
    err_l = 1.96 * least_sens["std_error"]
    ax.barh(labels_l, least_sens["elasticity"], xerr=err_l, color=TEAL_COLOR, alpha=0.88, capsize=3)
    ax.invert_yaxis()
    ax.axvline(-1.0, color="#222222", linestyle="--", linewidth=1.2)
    ax.set_xlabel("Estimated Price Elasticity (± 95% CI)")
    ax.set_title("Top 10 Least Price-Sensitive (Inelastic) Products\n(High-Confidence, Revenue ≥ £5k)")

    plt.tight_layout()
    fig.savefig(out_dir / "02_most_and_least_price_sensitive.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Chart 3: Quantity-Discount / Wholesale Bias Check
    # ------------------------------------------------------------------
    both = est.dropna(subset=["elasticity", "elasticity_retail"]).copy()
    both = both[both["elasticity"].between(-5, 3) & both["elasticity_retail"].between(-5, 3)]

    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    sc = ax.scatter(
        both["elasticity_retail"],
        both["elasticity"],
        c=both["wholesale_day_share"] * 100,
        cmap="viridis",
        alpha=0.55,
        s=22,
        edgecolors="none",
    )
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("% of Active Days with Wholesale Bulk Orders")
    ax.plot([-5, 3], [-5, 3], color="#c0392b", linestyle="--", linewidth=1.6, label="45° Parity Line (No Wholesale Shift)")
    ax.axhline(0, color="#888888", linewidth=0.8, linestyle=":")
    ax.axvline(0, color="#888888", linewidth=0.8, linestyle=":")
    ax.set_xlim(-5, 3)
    ax.set_ylim(-5, 3)
    ax.set_xlabel("Retail-Only Elasticity (Excluding Wholesale Bulk-Outlier Days)")
    ax.set_ylabel("All-Days Elasticity (Includes Wholesale Quantity Discounts)")
    ax.set_title("Impact of Wholesale Quantity Discounts on Observational Elasticity")
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig.savefig(out_dir / "03_wholesale_discount_bias_check.png", bbox_inches="tight")
    plt.close(fig)


def run_price_elasticity(
    features_path: Path = config.PRODUCT_DAILY_FEATURES_PATH,
    output_path: Path = config.PRICE_ELASTICITY_PATH,
    report_dir: Path = config.PHASE2_REPORT_DIR,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Run product-level price elasticity estimation, save CSV, JSON metrics, and charts."""
    if not features_path.exists():
        raise FileNotFoundError(
            f"Product-day feature dataset not found at {features_path}. "
            "Run `python src/feature_engineering.py` first."
        )

    print(f"[AdaptPrice Phase 2] Loading product-day dataset: {features_path}")
    daily_df = pd.read_csv(features_path, parse_dates=["date"], dtype={"stock_code": str})
    product_names = load_product_names(config.CLEANED_DATA_PATH)

    print("[AdaptPrice Phase 2] Estimating within-product log-log price elasticity...")
    elast_df = estimate_all_product_elasticities(daily_df, product_names=product_names)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    elast_df.to_csv(output_path, index=False)

    generate_elasticity_charts(elast_df, report_dir)

    est = elast_df[elast_df["elasticity_status"] == "estimated"]
    hc = elast_df[(elast_df["quality_tier"] == "high_confidence") & (elast_df["elasticity"] < 0)]
    hc_rev5k = hc[hc["total_revenue"] >= 5000]
    both_ret = est.dropna(subset=["elasticity", "elasticity_retail"])

    summary = {
        "total_skus": int(len(elast_df)),
        "estimated_skus": int(len(est)),
        "estimated_pct": round(100 * len(est) / len(elast_df), 2),
        "insufficient_data_skus": int((elast_df["elasticity_status"] == "insufficient_data").sum()),
        "insufficient_data_pct": round(100 * (elast_df["elasticity_status"] == "insufficient_data").mean(), 2),
        "quality_tier_counts": elast_df["quality_tier"].value_counts().to_dict(),
        "sensitivity_category_counts": elast_df["sensitivity_category"].value_counts().to_dict(),
        "elasticity_all_stats": {
            "median": round(float(est["elasticity"].median()), 4),
            "mean": round(float(est["elasticity"].mean()), 4),
            "q25": round(float(est["elasticity"].quantile(0.25)), 4),
            "q75": round(float(est["elasticity"].quantile(0.75)), 4),
            "p10": round(float(est["elasticity"].quantile(0.10)), 4),
            "p90": round(float(est["elasticity"].quantile(0.90)), 4),
            "median_r_squared": round(float(est["r_squared"].median()), 4),
        },
        "elasticity_retail_stats": {
            "n_compared": int(len(both_ret)),
            "median_all_days": round(float(both_ret["elasticity"].median()), 4),
            "median_retail_only": round(float(both_ret["elasticity_retail"].median()), 4),
            "median_wholesale_shift": round(float(both_ret["wholesale_bias_shift"].median()), 4),
            "pct_more_negative_with_wholesale": round(
                float((both_ret["elasticity"] < both_ret["elasticity_retail"]).mean() * 100), 2
            ),
        },
        "top10_most_sensitive_hc": hc_rev5k.nsmallest(10, "elasticity")[
            ["stock_code", "product_name", "elasticity", "elasticity_retail", "std_error", "r_squared", "n_observations", "total_revenue"]
        ].to_dict(orient="records"),
        "top10_least_sensitive_hc": hc_rev5k.nlargest(10, "elasticity")[
            ["stock_code", "product_name", "elasticity", "elasticity_retail", "std_error", "r_squared", "n_observations", "total_revenue"]
        ].to_dict(orient="records"),
    }

    summary_json_path = report_dir / "elasticity_summary.json"
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n[AdaptPrice Phase 2] Saved elasticity table -> {output_path} ({len(elast_df):,} SKUs)")
    print(f"  - Estimated SKUs       : {summary['estimated_skus']:,} ({summary['estimated_pct']}%)")
    print(f"  - Insufficient data    : {summary['insufficient_data_skus']:,} ({summary['insufficient_data_pct']}%)")
    print(f"  - Quality tiers        : {summary['quality_tier_counts']}")
    print(f"  - Median elasticity    : {summary['elasticity_all_stats']['median']:.3f} (all days) vs {summary['elasticity_retail_stats']['median_retail_only']:.3f} (retail-only)")
    print(f"[AdaptPrice Phase 2] Saved 3 charts & elasticity_summary.json -> {report_dir}")

    return elast_df, summary


if __name__ == "__main__":
    run_price_elasticity()
