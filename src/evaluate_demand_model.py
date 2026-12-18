"""AdaptPrice Phase 3: Model Evaluation, Error Analysis & SHAP Explainability.

Loads the saved best model, preprocessor, metadata, and untouched holdout test
predictions (`reports/phase3/test_predictions.csv.gz`), then performs:
  1. Model comparison charts (MAE, RMSE, WAPE, R²).
  2. Actual vs predicted demand analysis and systematic bias diagnostics.
  3. Product-level error analysis (worst-predicted SKUs & high-demand top-100 slice).
  4. SHAP TreeExplainer analysis (beeswarm summary + importance bar chart).
  5. Detailed Markdown evaluation report (`reports/phase3/model_evaluation.md`).

Usage:
    python src/evaluate_demand_model.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import shap
import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.train_demand_model import compute_regression_metrics
from src.predict_demand import load_demand_artifacts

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


def load_product_names() -> pd.Series:
    """Load canonical display product name per stock_code from Phase 1 output."""
    df = pd.read_csv(config.CLEANED_DATA_PATH, usecols=["stock_code", "description"], dtype=str)
    return df.groupby("stock_code")["description"].agg(lambda s: s.value_counts().index[0])


def plot_model_comparison(comp_df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot side-by-side comparison of MAE, RMSE, WAPE, and R² on the test set."""
    test_comp = comp_df[comp_df["split"] == "test"].copy()
    models = test_comp["model"].tolist()
    colors = [MUTED_COLOR, PRIMARY_COLOR, TEAL_COLOR][: len(models)]

    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.4))
    metric_specs = [
        ("mae", "MAE (Lower is Better)", "{:.2f}"),
        ("rmse", "RMSE (Lower is Better)", "{:.2f}"),
        ("wape_pct", "WAPE % (Lower is Better)", "{:.1f}%"),
        ("r2", "R² (Higher is Better)", "{:.3f}"),
    ]

    for ax, (col, title, fmt) in zip(axes, metric_specs):
        vals = test_comp[col].to_numpy(dtype=float)
        bars = ax.bar(range(len(models)), vals, color=colors, alpha=0.9)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(["Baseline", "Random\nForest", "XGBoost"], fontsize=9.5)
        ax.set_title(title, fontsize=11)
        ymax = max(vals.max(), 0.05)
        ymin = min(0.0, vals.min() * 1.15)
        ax.set_ylim(ymin, ymax * 1.22)
        for bar, v in zip(bars, vals):
            offset = ymax * 0.03 if v >= 0 else -ymax * 0.06
            ax.text(bar.get_x() + bar.get_width() / 2, v + offset, fmt.format(v), ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    fig.suptitle("Phase 3 Holdout Test Set Performance Comparison (Sep–Dec 2011)", fontsize=13.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    out_path = out_dir / "01_model_comparison.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_actual_vs_predicted_and_bias(test_df: pd.DataFrame, best_name: str, out_dir: Path) -> Path:
    """Plot daily aggregate actual vs predicted demand and residual bias profile."""
    daily_agg = (
        test_df.groupby("date")
        .agg(
            actual=("daily_quantity", "sum"),
            pred_best=("pred_best", "sum"),
            pred_baseline=("pred_baseline", "sum"),
        )
        .reset_index()
    )

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2), gridspec_kw={"width_ratios": [1.55, 1]})

    # Left: Daily total unit demand actual vs predicted
    ax = axes[0]
    ax.plot(daily_agg["date"], daily_agg["actual"], color="#222222", linewidth=1.8, label="Actual Total Daily Units")
    ax.plot(daily_agg["date"], daily_agg["pred_best"], color=TEAL_COLOR, linewidth=1.8, alpha=0.9, label=f"{best_name} Predicted")
    ax.plot(daily_agg["date"], daily_agg["pred_baseline"], color=ACCENT_COLOR, linewidth=1.2, linestyle="--", alpha=0.75, label="Baseline (14d Rolling Avg)")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
    ax.set_title("Holdout Test Period: Total Daily Actual vs Predicted Demand")
    ax.set_ylabel("Total Units Sold Across All SKUs")
    ax.tick_params(axis="x", rotation=30)
    ax.legend(fontsize=8.8)

    # Right: Residual error distribution (pred - actual, clipped to [-40, 40])
    ax = axes[1]
    residuals = (test_df["pred_best"] - test_df["daily_quantity"]).clip(-40, 40)
    mean_bias = float((test_df["pred_best"] - test_df["daily_quantity"]).mean())
    sns.histplot(residuals, bins=50, color=PRIMARY_COLOR, alpha=0.82, ax=ax)
    ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.4, label="Zero Error")
    ax.axvline(mean_bias, color=ACCENT_COLOR, linestyle="-", linewidth=1.8, label=f"Mean Bias: {mean_bias:+.2f} units")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
    ax.set_xlabel("Forecast Error (Predicted − Actual, clipped [-40, 40])")
    ax.set_ylabel("Test Observations")
    ax.set_title(f"{best_name}: Residual Error & Bias Check")
    ax.legend(fontsize=8.8)

    plt.tight_layout()
    out_path = out_dir / "02_actual_vs_predicted_and_bias.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_product_error_analysis(
    prod_err_df: pd.DataFrame,
    slice_metrics: dict[str, dict[str, float]],
    out_dir: Path,
) -> Path:
    """Plot Top 10 highest-error products and WAPE across demand segments."""
    top10_err = prod_err_df.nlargest(10, "total_abs_error").copy()
    labels = top10_err["product_name"].str.slice(0, 28) + " (" + top10_err["stock_code"] + ")"

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4), gridspec_kw={"width_ratios": [1.45, 1]})

    ax = axes[0]
    bars = ax.barh(labels, top10_err["total_abs_error"], color="#c0392b", alpha=0.88)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x / 1000:.1f}k"))
    ax.set_xlabel("Total Absolute Unit Error (Test Period)")
    ax.set_title("Top 10 Products Contributing Most Absolute Forecast Error")
    ax.set_xlim(0, top10_err["total_abs_error"].max() * 1.24)
    for bar, (_, row) in zip(bars, top10_err.iterrows()):
        ax.text(
            row["total_abs_error"] + top10_err["total_abs_error"].max() * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{row['total_abs_error']:,.0f} (MAE={row['mae']:.1f})",
            va="center",
            fontsize=8.3,
        )

    ax = axes[1]
    seg_names = ["All Test\nRows", "Top-100 High\nDemand SKUs", "Active Sales\nDays Only", "Non-Wholesale\nDays Only"]
    seg_keys = ["all_test", "top100_high_demand", "active_days_only", "non_wholesale_days"]
    wapes = [slice_metrics[k]["wape_pct"] for k in seg_keys]
    seg_colors = [PRIMARY_COLOR, TEAL_COLOR, ACCENT_COLOR, "#6c5ce7"]
    bars2 = ax.bar(seg_names, wapes, color=seg_colors, alpha=0.9)
    ax.set_ylabel("WAPE (%) — Lower is Better")
    ax.set_title("Best Model WAPE Across Key Evaluation Segments")
    ax.set_ylim(0, max(wapes) * 1.2)
    for bar, v in zip(bars2, wapes):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(wapes) * 0.025, f"{v:.1f}%", ha="center", fontsize=9.5, fontweight="bold")

    plt.tight_layout()
    out_path = out_dir / "03_product_error_analysis.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_shap_analysis(
    model: object,
    preprocessor: object,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    out_dir: Path,
) -> pd.DataFrame:
    """Run TreeExplainer SHAP on a reproducible sample of test rows and save charts."""
    sample_n = min(config.SHAP_SAMPLE_SIZE, len(test_df))
    sample_df = test_df.sample(n=sample_n, random_state=config.MODEL_RANDOM_SEED).copy()
    X_sample_proc = preprocessor.transform(sample_df[feature_cols]).astype(np.float32)
    X_sample_named = pd.DataFrame(X_sample_proc, columns=feature_cols)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample_named)

    # Mean absolute SHAP importance + direction correlation with feature value
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    corrs = []
    for j in range(len(feature_cols)):
        fvals = X_sample_proc[:, j]
        svals = shap_values[:, j]
        if np.std(fvals) > 1e-12 and np.std(svals) > 1e-12:
            corrs.append(float(np.corrcoef(fvals, svals)[0, 1]))
        else:
            corrs.append(0.0)

    shap_imp_df = (
        pd.DataFrame(
            {
                "feature": feature_cols,
                "mean_abs_shap": np.round(mean_abs, 4),
                "feature_shap_corr": np.round(corrs, 4),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    shap_imp_df["share_pct"] = np.round(
        shap_imp_df["mean_abs_shap"] / shap_imp_df["mean_abs_shap"].sum() * 100.0, 2
    )

    # 1. SHAP Summary Beeswarm Plot (Top 15 features)
    plt.figure(figsize=(10.5, 6.8))
    shap.summary_plot(shap_values, X_sample_named, max_display=15, show=False)
    plt.title("SHAP Summary Plot — Impact on Log-Demand Margin (Top 15 Features)", fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(out_dir / "04_shap_summary_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close("all")

    # 2. Clean SHAP Feature Importance Bar Chart (Top 15 features)
    top15 = shap_imp_df.head(15).copy()
    fig, ax = plt.subplots(figsize=(10, 6.0))
    bar_colors = [TEAL_COLOR if c >= 0 else ACCENT_COLOR for c in top15["feature_shap_corr"]]
    bars = ax.barh(top15["feature"], top15["mean_abs_shap"], color=bar_colors, alpha=0.9)
    ax.invert_yaxis()
    ax.set_xlabel("Mean |SHAP Value| (Average Impact on Log-Demand Margin)")
    ax.set_title("SHAP Global Feature Importance (Teal = Positive Direction, Orange = Negative Direction)")
    ax.set_xlim(0, top15["mean_abs_shap"].max() * 1.24)
    for bar, (_, row) in zip(bars, top15.iterrows()):
        sign = "+" if row["feature_shap_corr"] >= 0 else "−"
        ax.text(
            row["mean_abs_shap"] + top15["mean_abs_shap"].max() * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{row['mean_abs_shap']:.3f} ({row['share_pct']:.1f}%, {sign})",
            va="center",
            fontsize=8.5,
        )
    plt.tight_layout()
    fig.savefig(out_dir / "05_shap_feature_importance_bar.png", bbox_inches="tight")
    plt.close(fig)

    return shap_imp_df


def write_evaluation_markdown(
    metadata: dict[str, object],
    comp_df: pd.DataFrame,
    panel_comp_df: pd.DataFrame,
    slice_metrics: dict[str, dict[str, float]],
    top10_err: pd.DataFrame,
    shap_imp_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Write comprehensive Phase 3 evaluation report (`reports/phase3/model_evaluation.md`)."""
    best_name = metadata["selected_model_name"]
    test_comp = comp_df[comp_df["split"] == "test"]
    val_comp = comp_df[comp_df["split"] == "internal_val"]

    lines = [
        "# AdaptPrice — Phase 3: Demand Forecasting Model Evaluation & Explainability",
        "",
        "## 1. Zero-Sales Panel Design & Comparison",
        "",
        "In Phase 2, `product_daily_features.csv` contained only **active-sales days** (`529,893` rows, `0%` zeros). "
        "Training a demand model exclusively on days where a sale occurred predicts **conditional demand** $\\mathbb{E}[Q \\mid Q > 0, X]$, "
        "which systematically **overpredicts** expected daily demand on an arbitrary future trading day.",
        "",
        f"To fix this **without** naively assuming closed days or long stockouts have zero demand, Phase 3 builds a **strictly causal complete panel** "
        f"(trailing `K = {config.ZERO_FILL_TRAILING_TRADING_DAYS}` store trading days):",
        "- Excludes all **135 closed non-trading days** (Saturdays and holidays with zero store-wide orders).",
        "- Excludes pre-launch periods, discontinued items, and extended stockouts/off-season gaps (`> 5` trading days without a sale).",
        "- Uses **strictly past evidence** (no peeking at `last_sale_date` or future sales), with standing shelf prices strictly forward-filled from prior active days.",
        "",
        "| Dataset | Total Rows | Train Rows | Test Rows | Zero-Sales Rows | Zero % | Mean Daily Qty | Median Daily Qty | Total Units |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in panel_comp_df.iterrows():
        lines.append(
            f"| {r['dataset']} | {int(r['total_rows']):,} | {int(r['train_rows']):,} | {int(r['test_rows']):,} | "
            f"{int(r['zero_sales_rows']):,} | {r['zero_sales_pct']:.1f}% | {r['mean_daily_quantity']:.2f} | "
            f"{r['median_daily_quantity']:.2f} | {int(r['total_units']):,} |"
        )

    lines.extend(
        [
            "",
            "## 2. Chronological Evaluation Results (All 3 Models)",
            "",
            "### Metric Definitions",
            "- **MAE (Mean Absolute Error):** Average absolute error in daily units ($\\frac{1}{n}\\sum |y_i - \\hat{y}_i|$). Easy to interpret directly in unit terms.",
            "- **RMSE (Root Mean Squared Error):** Square root of average squared error ($\\sqrt{\\frac{1}{n}\\sum (y_i - \\hat{y}_i)^2}$). Heavily penalizes large forecast misses (such as wholesale spikes).",
            "- **WAPE (Weighted Absolute Percentage Error):** Total absolute unit error divided by total actual units ($\\frac{\\sum |y_i - \\hat{y}_i|}{\\sum y_i} \\times 100\\%$). Unlike MAPE, WAPE is well-defined when true demand equals `0` and naturally weights high-volume SKUs by business impact.",
            "- **$R^2$ (Coefficient of Determination):** Share of variance in daily quantity explained by the model. Useful context, but sensitive to extreme wholesale outliers — never used alone for model selection.",
            "- **Forecast Bias (%):** $\\frac{\\sum(\\hat{y}_i - y_i)}{\\sum y_i} \\times 100\\%$. Negative values indicate systematic underprediction; positive values indicate systematic overprediction.",
            "",
            "### Internal Validation Set (`2011-07-01` → `2011-08-31`, used for model selection & early stopping)",
            "",
            "| Model | MAE | RMSE | WAPE (%) | R² | Mean Bias | Bias (%) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in val_comp.iterrows():
        lines.append(
            f"| {r['model']} | {r['mae']:.3f} | {r['rmse']:.3f} | {r['wape_pct']:.2f}% | {r['r2']:.4f} | {r['mean_bias']:+.3f} | {r['bias_pct']:+.2f}% |"
        )

    lines.extend(
        [
            "",
            "### Untouched Holdout Test Set (`2011-09-01` → `2011-12-09`, evaluated once)",
            "",
            "| Model | MAE | RMSE | WAPE (%) | R² | Mean Bias | Bias (%) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in test_comp.iterrows():
        lines.append(
            f"| **{r['model']}** | {r['mae']:.3f} | {r['rmse']:.3f} | {r['wape_pct']:.2f}% | {r['r2']:.4f} | {r['mean_bias']:+.3f} | {r['bias_pct']:+.2f}% |"
            if r["model"] == best_name
            else f"| {r['model']} | {r['mae']:.3f} | {r['rmse']:.3f} | {r['wape_pct']:.2f}% | {r['r2']:.4f} | {r['mean_bias']:+.3f} | {r['bias_pct']:+.2f}% |"
        )

    lines.extend(
        [
            "",
            f"**Selected Best Model:** **{best_name}** (chosen strictly on internal validation composite rank across WAPE, MAE, and RMSE — test period remained untouched during selection).",
            "",
            "## 3. Segment Performance & Bias Analysis (Best Model on Test Set)",
            "",
            "| Evaluation Segment | Rows | MAE | RMSE | WAPE (%) | R² | Mean Bias | Bias (%) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    seg_labels = {
        "all_test": "All Test Product-Days",
        "top100_high_demand": "Top-100 High-Demand SKUs (defined on Train)",
        "active_days_only": "Active Sales Days Only (y > 0)",
        "zero_days_only": "Zero-Sales Days Only (y = 0)",
        "non_wholesale_days": "Retail / Non-Wholesale Days Only",
    }
    for key, label in seg_labels.items():
        m = slice_metrics[key]
        wape_str = f"{m['wape_pct']:.2f}%" if pd.notna(m["wape_pct"]) else "N/A (sum y = 0)"
        bias_pct_str = f"{m['bias_pct']:+.2f}%" if pd.notna(m["bias_pct"]) else "N/A"
        lines.append(
            f"| {label} | {m['n_rows']:,} | {m['mae']:.3f} | {m['rmse']:.3f} | {wape_str} | {m['r2']:.4f} | {m['mean_bias']:+.3f} | {bias_pct_str} |"
        )

    lines.extend(
        [
            "",
            "## 4. Top 10 Products with Highest Forecast Error (Test Period)",
            "",
            "| Rank | Stock Code | Product Name | Test Days | Total Actual | Total Predicted | Total Abs Error | MAE | WAPE (%) | Mean Bias |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for idx, (_, r) in enumerate(top10_err.iterrows(), start=1):
        lines.append(
            f"| {idx} | `{r['stock_code']}` | {r['product_name']} | {int(r['n_days'])} | "
            f"{int(r['total_actual']):,} | {r['total_pred']:,.0f} | {r['total_abs_error']:,.0f} | "
            f"{r['mae']:.2f} | {r['wape_pct']:.1f}% | {r['mean_bias']:+.2f} |"
        )

    lines.extend(
        [
            "",
            "## 5. SHAP Global Feature Importance (Top 12 Features)",
            "",
            "*(Note: For Tweedie XGBoost with a log link, SHAP values measure additive impact on log-demand margin — e.g., a SHAP value of `+0.10` corresponds to roughly a `×1.11` (+10.5%) multiplicative increase in predicted daily demand.)*",
            "",
            "| Rank | Feature | Mean |SHAP| (Log-Margin) | Importance Share (%) | Feature–SHAP Correlation |",
            "|---:|---|---:|---:|---:|",
        ]
    )
    for idx, (_, r) in enumerate(shap_imp_df.head(12).iterrows(), start=1):
        lines.append(
            f"| {idx} | `{r['feature']}` | {r['mean_abs_shap']:.4f} | {r['share_pct']:.2f}% | {r['feature_shap_corr']:+.3f} |"
        )

    lines.extend(
        [
            "",
            "### How Key Drivers Influence Predicted Demand",
            "- **Historical Demand Momentum (`rolling_avg_14d`, `rolling_avg_7d`, `prev_14d_sales`, `hist_avg_demand`, `sales_lag_1`):** Dominate predictions with strong positive SHAP correlations — recent sales velocity is the primary anchor for next-day unit volume.",
            "- **Price Signals (`avg_price`, `hist_median_price`, `prev_avg_price`, `price_change_pct`, `sim_price_vs_competitor_ratio`):** Higher prices push predicted unit demand downward (negative SHAP correlation), confirming the model learns meaningful price-demand sensitivity compatible with candidate-price sweeps in Phase 4.",
            "- **Calendar & Seasonality (`day_of_week`, `month`, `is_weekend`, `day_of_month`):** Capture Q4 holiday demand lift (Sep–Nov) and weekday vs weekend trading swings.",
            "",
            "## 6. Saved Evaluation & Explainability Charts",
            "- `01_model_comparison.png`",
            "- `02_actual_vs_predicted_and_bias.png`",
            "- `03_product_error_analysis.png`",
            "- `04_shap_summary_beeswarm.png`",
            "- `05_shap_feature_importance_bar.png`",
        ]
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_evaluation() -> dict[str, object]:
    """Execute full Phase 3 evaluation, error diagnostics, SHAP explainability, and report generation."""
    model, preprocessor, metadata = load_demand_artifacts()
    comp_df = pd.read_csv(config.MODEL_COMPARISON_PATH)
    panel_comp_df = pd.read_csv(config.PANEL_COMPARISON_PATH)

    test_pred_path = config.PHASE3_REPORT_DIR / "test_predictions.csv.gz"
    if not test_pred_path.exists():
        raise FileNotFoundError(
            f"Test predictions cache not found at {test_pred_path}. "
            "Run `python src/train_demand_model.py` first."
        )

    print(f"[AdaptPrice Phase 3 Eval] Loading holdout test predictions: {test_pred_path}")
    test_df = pd.read_csv(test_pred_path, parse_dates=["date"], dtype={"stock_code": str})
    product_names = load_product_names()

    best_name = metadata["selected_model_name"]
    top100_skus = set(metadata["top100_train_demand_skus"])

    # Segment evaluations
    segments = {
        "all_test": test_df,
        "top100_high_demand": test_df[test_df["stock_code"].isin(top100_skus)],
        "active_days_only": test_df[~test_df["is_zero_sales_day"]],
        "zero_days_only": test_df[test_df["is_zero_sales_day"]],
        "non_wholesale_days": test_df[~test_df["has_wholesale_order"]],
    }
    slice_metrics: dict[str, dict[str, float]] = {}
    for seg_key, sub in segments.items():
        m = compute_regression_metrics(sub["daily_quantity"].to_numpy(), sub["pred_best"].to_numpy())
        m["n_rows"] = int(len(sub))
        slice_metrics[seg_key] = m

    # Product-level error analysis
    test_df["abs_err"] = np.abs(test_df["daily_quantity"] - test_df["pred_best"])
    test_df["err"] = test_df["pred_best"] - test_df["daily_quantity"]
    prod_err_df = (
        test_df.groupby("stock_code")
        .agg(
            n_days=("date", "size"),
            total_actual=("daily_quantity", "sum"),
            total_pred=("pred_best", "sum"),
            total_abs_error=("abs_err", "sum"),
            mae=("abs_err", "mean"),
            mean_bias=("err", "mean"),
        )
        .join(product_names.rename("product_name"))
        .reset_index()
    )
    prod_err_df["wape_pct"] = np.where(
        prod_err_df["total_actual"] > 0,
        (prod_err_df["total_abs_error"] / prod_err_df["total_actual"]) * 100.0,
        np.nan,
    )
    prod_err_df["product_name"] = prod_err_df["product_name"].fillna("")
    top10_err = prod_err_df.nlargest(10, "total_abs_error").copy()

    # Save charts
    plot_model_comparison(comp_df, config.PHASE3_REPORT_DIR)
    plot_actual_vs_predicted_and_bias(test_df, best_name, config.PHASE3_REPORT_DIR)
    plot_product_error_analysis(prod_err_df, slice_metrics, config.PHASE3_REPORT_DIR)

    print(f"[AdaptPrice Phase 3 Eval] Computing SHAP values for {best_name} (n={config.SHAP_SAMPLE_SIZE:,} test rows)...")
    shap_imp_df = run_shap_analysis(
        model=model,
        preprocessor=preprocessor,
        test_df=test_df,
        feature_cols=metadata["feature_columns"],
        out_dir=config.PHASE3_REPORT_DIR,
    )

    eval_summary = {
        "selected_model_name": best_name,
        "slice_metrics": slice_metrics,
        "top10_highest_error_products": top10_err[
            ["stock_code", "product_name", "n_days", "total_actual", "total_pred", "total_abs_error", "mae", "wape_pct", "mean_bias"]
        ].round(3).to_dict(orient="records"),
        "shap_top15": shap_imp_df.head(15).to_dict(orient="records"),
    }
    (config.PHASE3_REPORT_DIR / "evaluation_summary.json").write_text(
        json.dumps(eval_summary, indent=2), encoding="utf-8"
    )

    write_evaluation_markdown(
        metadata=metadata,
        comp_df=comp_df,
        panel_comp_df=panel_comp_df,
        slice_metrics=slice_metrics,
        top10_err=top10_err,
        shap_imp_df=shap_imp_df,
        out_path=config.MODEL_EVALUATION_REPORT_PATH,
    )

    print(f"[AdaptPrice Phase 3 Eval] Saved 5 charts, evaluation_summary.json, and {config.MODEL_EVALUATION_REPORT_PATH.name}")
    print("\nTop 8 SHAP Features:")
    print(shap_imp_df.head(8).to_string(index=False))
    return eval_summary


if __name__ == "__main__":
    run_evaluation()
