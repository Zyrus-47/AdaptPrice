"""AdaptPrice Phase 3: Demand Forecasting Training Pipeline.

Constructs a strictly causal product-date panel (including realistic zero-sales
trading days while excluding closed non-trading days, pre-launch dates, and
extended stockouts/off-seasons), trains and compares three models strictly on
approved `config.MODEL_FEATURE_COLUMNS` without peeking at the test set:

  1. Baseline (Historical 14-day Rolling Average)
  2. Random Forest Regressor
  3. XGBoost Regressor (early stopping via internal chronological validation)

Model selection is performed strictly on the internal chronological validation
slice (`2011-07-01` -> `2011-08-31`) using WAPE, MAE, and RMSE — never R² alone
and never touching the holdout test set (`>= 2011-09-01`). All three models are
then fit on the full training period (`< 2011-09-01`) and evaluated once on the
untouched chronological test period.

Outputs:
  - models/best_demand_model.joblib
  - models/demand_preprocessor.joblib
  - models/demand_model_metadata.json
  - reports/phase3/panel_comparison.csv
  - reports/phase3/model_comparison.csv
  - reports/phase3/test_predictions.csv.gz

Usage:
    python src/train_demand_model.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


# ---------------------------------------------------------------------------
# 1. Evaluation Metrics Helper
# ---------------------------------------------------------------------------
def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, WAPE (%), R², and Forecast Bias metrics."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    total_actual = float(np.sum(y_true))
    wape_pct = float((np.sum(np.abs(y_true - y_pred)) / total_actual) * 100.0) if total_actual > 0 else np.nan
    r2 = float(r2_score(y_true, y_pred))
    mean_bias = float(np.mean(y_pred - y_true))
    bias_pct = float(((np.sum(y_pred) - total_actual) / total_actual) * 100.0) if total_actual > 0 else np.nan

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "wape_pct": round(wape_pct, 2),
        "r2": round(r2, 4),
        "mean_bias": round(mean_bias, 4),
        "bias_pct": round(bias_pct, 2),
    }


# ---------------------------------------------------------------------------
# 2. Causal Complete Product-Date Panel (Handling Zero-Sales Days Properly)
# ---------------------------------------------------------------------------
def build_causal_complete_panel(
    active_df: pd.DataFrame,
    trailing_k: int = config.ZERO_FILL_TRAILING_TRADING_DAYS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Expand active-sales-day data into a causal product-date panel with zero-sales days.

    Why NOT a naive Cartesian product of all SKUs x all calendar days?
    1. Non-trading days (135 closed Saturdays/holidays) have zero store-wide
       activity and must not be treated as zero product demand.
    2. Pre-launch and discontinued dates should not generate false zeros.
    3. Long gaps without sales likely reflect stockouts or off-season periods.

    Causal active-carry rule (ZERO future leakage):
    - Only store trading days (dates with >= 1 store-wide sale) are considered.
    - After any positive sale of SKU `i` on trading day index `t_idx`, up to `K`
      subsequent trading days without a sale are included as `daily_quantity = 0`.
    - Standing shelf price (`avg_price`) on zero-sales days is strictly
      forward-filled from the most recent prior active day (never future prices).
    - All lag, rolling, expanding, and simulated features are recomputed strictly
      from past observations (`closed="left"` / `shift(1)`).
    """
    df = active_df.sort_values(["stock_code", "date"]).reset_index(drop=True)
    trading_dates = np.sort(df["date"].unique())
    n_trading = len(trading_dates)
    date_to_idx = pd.Series(np.arange(n_trading), index=trading_dates)

    # Identify how many trailing zero-sales trading days to append after each active sale
    t_idx = df["date"].map(date_to_idx).to_numpy(dtype=np.int32)
    next_t_idx = (
        pd.Series(t_idx)
        .groupby(df["stock_code"], sort=False)
        .shift(-1)
        .fillna(n_trading)
        .to_numpy(dtype=np.int32)
    )
    gap_trading_days = next_t_idx - t_idx - 1
    fill_counts = np.minimum(np.maximum(gap_trading_days, 0), trailing_k)

    # Vectorized creation of zero-sales trading-day rows
    pos_mask = fill_counts > 0
    src_skus = df.loc[pos_mask, "stock_code"].to_numpy()
    src_t_idx = t_idx[pos_mask]
    src_counts = fill_counts[pos_mask]

    rep_skus = np.repeat(src_skus, src_counts)
    rep_base_idx = np.repeat(src_t_idx, src_counts)

    # Intra-group offsets 1..fill_count for each expanded gap
    total_zeros = len(rep_skus)
    group_starts = np.cumsum(src_counts) - src_counts
    offsets = np.arange(total_zeros) - np.repeat(group_starts, src_counts) + 1
    zero_t_idx = rep_base_idx + offsets

    zero_df = pd.DataFrame(
        {
            "stock_code": rep_skus,
            "date": trading_dates[zero_t_idx],
            "daily_quantity": np.zeros(total_zeros, dtype=np.int32),
            "daily_revenue": np.zeros(total_zeros, dtype=np.float64),
            "avg_price": np.nan,
            "median_price": np.nan,
            "num_transactions": np.zeros(total_zeros, dtype=np.int32),
            "num_unique_customers": np.zeros(total_zeros, dtype=np.int32),
            "has_wholesale_order": np.zeros(total_zeros, dtype=bool),
            "sim_unit_cost": np.nan,
            "sim_assumed_margin": np.nan,
            "sim_available_inventory": np.nan,
            "sim_competitor_price": np.nan,
            "is_zero_sales_day": np.ones(total_zeros, dtype=bool),
        }
    )

    active_base = df[
        [
            "stock_code",
            "date",
            "daily_quantity",
            "daily_revenue",
            "avg_price",
            "median_price",
            "num_transactions",
            "num_unique_customers",
            "has_wholesale_order",
            "sim_unit_cost",
            "sim_assumed_margin",
            "sim_available_inventory",
            "sim_competitor_price",
        ]
    ].copy()
    active_base["is_zero_sales_day"] = False

    panel = pd.concat([active_base, zero_df], ignore_index=True)
    panel = panel.sort_values(["stock_code", "date"]).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Recompute all leak-free features consistently on the complete panel
    # ------------------------------------------------------------------
    dt = panel["date"]
    panel["day_of_week"] = dt.dt.dayofweek.astype(int)
    panel["day_of_month"] = dt.dt.day.astype(int)
    panel["month"] = dt.dt.month.astype(int)
    panel["quarter"] = dt.dt.quarter.astype(int)
    panel["year"] = dt.dt.year.astype(int)
    panel["is_weekend"] = (panel["day_of_week"] >= 5).astype(int)
    panel["is_month_end"] = dt.dt.is_month_end.astype(int)

    grouped = panel.groupby("stock_code", sort=False)

    # Standing shelf price on zero-sales days = strictly forward-filled last observed price
    obs_price = panel["avg_price"].copy()
    panel["avg_price"] = grouped["avg_price"].ffill().round(4)
    panel["prev_avg_price"] = grouped["avg_price"].shift(1).round(4)

    # Expanding historical median of observed active selling prices strictly before date t
    # (computed on active days via Phase 2 `hist_median_price` & forward-filled to zero-sales days!)
    active_hist_med = df[["stock_code", "date", "hist_median_price"]].copy()
    panel = panel.merge(active_hist_med, on=["stock_code", "date"], how="left")
    # For zero-sales days right after an active day `t-1`, the past observed median
    # includes `t-1`'s observed price. Compute cleanly via expanding median of shifted active prices:
    # Actually: shift(1) of observed active prices (NaN on zero-sales days) ignored by expanding().median()!
    shifted_obs_price = panel.groupby("stock_code", sort=False)["median_price"].shift(1)
    # Wait: use shifted `obs_price` (NaN on zero-sales days, real avg_price on active days)
    # Expanding median ignores NaNs and includes ONLY strictly past active-day prices!
    panel["_obs_price_prior"] = obs_price.groupby(panel["stock_code"], sort=False).shift(1)
    panel["hist_median_price"] = (
        panel.groupby("stock_code", sort=False)["_obs_price_prior"]
        .expanding()
        .median()
        .reset_index(level=0, drop=True)
        .round(4)
    )
    panel.drop(columns=["_obs_price_prior"], inplace=True)

    # Anchor `price_change_pct` to strictly past `hist_median_price` on the complete panel
    # (rather than `prev_avg_price`, which would equal `avg_price` on 100% of forward-filled
    # zero-sales days and leak active-vs-zero day status to unconstrained tree models).
    panel["price_change_pct"] = np.where(
        panel["hist_median_price"].notna() & (panel["hist_median_price"] > 0),
        ((panel["avg_price"] - panel["hist_median_price"]) / panel["hist_median_price"]) * 100.0,
        np.nan,
    )
    panel["price_change_pct"] = panel["price_change_pct"].round(4)

    # Strictly past demand lags & calendar-time rolling windows
    grouped = panel.groupby("stock_code", sort=False)
    panel["sales_lag_1"] = grouped["daily_quantity"].shift(1)

    # Exact calendar days since the previous POSITIVE sale strictly before `date`
    last_pos_date = panel["date"].where(~panel["is_zero_sales_day"])
    last_pos_prior = last_pos_date.groupby(panel["stock_code"], sort=False).ffill().groupby(panel["stock_code"], sort=False).shift(1)
    panel["days_since_prev_sale"] = (panel["date"] - last_pos_prior).dt.days

    first_date = grouped["date"].transform("first")
    elapsed_days = (panel["date"] - first_date).dt.days

    indexed = panel.set_index("date")
    for window in config.ROLLING_WINDOWS_DAYS:
        roll_sum = (
            indexed.groupby("stock_code", sort=False)["daily_quantity"]
            .rolling(f"{window}D", closed="left")
            .sum()
            .reset_index(level=0, drop=True)
            .to_numpy()
        )
        roll_sum_clean = np.where(elapsed_days == 0, np.nan, np.nan_to_num(roll_sum, nan=0.0))
        denom = np.where(elapsed_days == 0, np.nan, np.minimum(elapsed_days, window))
        panel[f"prev_{window}d_sales"] = np.round(roll_sum_clean, 4)
        panel[f"rolling_avg_{window}d"] = np.round(roll_sum_clean / denom, 4)

    # Strictly past expanding product historical features
    past_panel_days = grouped.cumcount()
    has_history = past_panel_days > 0

    cum_qty_prior = grouped["daily_quantity"].cumsum() - panel["daily_quantity"]
    cum_rev_prior = grouped["daily_revenue"].cumsum() - panel["daily_revenue"]
    cum_tx_prior = grouped["num_transactions"].cumsum() - panel["num_transactions"]
    is_active_int = (~panel["is_zero_sales_day"]).astype(int)
    cum_active_prior = is_active_int.groupby(panel["stock_code"], sort=False).cumsum() - is_active_int

    panel["hist_avg_demand"] = np.round(
        np.where(has_history, cum_qty_prior / np.where(has_history, past_panel_days, 1), np.nan), 4
    )
    panel["hist_total_revenue"] = np.round(np.where(has_history, cum_rev_prior, np.nan), 4)
    panel["hist_num_transactions"] = np.where(has_history, cum_tx_prior, np.nan)
    panel["product_sales_frequency"] = np.round(
        np.where(elapsed_days > 0, cum_active_prior / np.where(elapsed_days > 0, elapsed_days, 1), np.nan), 4
    )

    # Simulated business variables on zero-sales days (reproducible, zero leakage)
    panel["sim_unit_cost"] = panel.groupby("stock_code", sort=False)["sim_unit_cost"].ffill()
    panel["sim_assumed_margin"] = panel.groupby("stock_code", sort=False)["sim_assumed_margin"].ffill()

    rng = np.random.default_rng(config.SIMULATION_RANDOM_SEED + 100)
    zero_mask = panel["is_zero_sales_day"].to_numpy()
    n_zero_rows = int(zero_mask.sum())

    past_demand_proxy = np.where(
        panel.loc[zero_mask, "rolling_avg_14d"].notna() & (panel.loc[zero_mask, "rolling_avg_14d"] > 0),
        panel.loc[zero_mask, "rolling_avg_14d"],
        np.where(
            panel.loc[zero_mask, "hist_avg_demand"].notna() & (panel.loc[zero_mask, "hist_avg_demand"] > 0),
            panel.loc[zero_mask, "hist_avg_demand"],
            config.SIM_INVENTORY_DEFAULT_DEMAND,
        ),
    )
    days_cover = rng.uniform(config.SIM_INVENTORY_DAYS_COVER_MIN, config.SIM_INVENTORY_DAYS_COVER_MAX, size=n_zero_rows)
    panel.loc[zero_mask, "sim_available_inventory"] = np.maximum(
        config.SIM_INVENTORY_MIN_UNITS, np.round(past_demand_proxy * days_cover)
    )
    panel["sim_available_inventory"] = panel["sim_available_inventory"].astype(int)

    ref_price_zero = np.where(
        panel.loc[zero_mask, "hist_median_price"].notna(),
        panel.loc[zero_mask, "hist_median_price"],
        panel.loc[zero_mask, "avg_price"],
    )
    comp_ratio = np.clip(
        rng.normal(config.SIM_COMPETITOR_RATIO_MEAN, config.SIM_COMPETITOR_RATIO_STD, size=n_zero_rows),
        config.SIM_COMPETITOR_RATIO_MIN,
        config.SIM_COMPETITOR_RATIO_MAX,
    )
    panel.loc[zero_mask, "sim_competitor_price"] = np.round(np.maximum(0.01, ref_price_zero * comp_ratio), 4)
    panel["sim_price_vs_competitor_ratio"] = np.round(panel["avg_price"] / panel["sim_competitor_price"], 4)

    # Chronological train/test split
    cutoff = pd.Timestamp(config.TRAIN_TEST_SPLIT_DATE)
    panel["dataset_split"] = np.where(panel["date"] < cutoff, "train", "test")

    # Build comparison table: Active-Sales-Day Dataset vs Causal Complete Panel
    comparison_df = pd.DataFrame(
        [
            {
                "dataset": "Phase 2 Active-Sales-Day Dataset",
                "total_rows": int(len(active_df)),
                "train_rows": int((active_df["dataset_split"] == "train").sum()),
                "test_rows": int((active_df["dataset_split"] == "test").sum()),
                "zero_sales_rows": 0,
                "zero_sales_pct": 0.0,
                "mean_daily_quantity": round(float(active_df["daily_quantity"].mean()), 2),
                "median_daily_quantity": round(float(active_df["daily_quantity"].median()), 2),
                "total_units": int(active_df["daily_quantity"].sum()),
            },
            {
                "dataset": f"Phase 3 Causal Complete Panel (K={trailing_k} trading days)",
                "total_rows": int(len(panel)),
                "train_rows": int((panel["dataset_split"] == "train").sum()),
                "test_rows": int((panel["dataset_split"] == "test").sum()),
                "zero_sales_rows": int(panel["is_zero_sales_day"].sum()),
                "zero_sales_pct": round(float(panel["is_zero_sales_day"].mean() * 100.0), 2),
                "mean_daily_quantity": round(float(panel["daily_quantity"].mean()), 2),
                "median_daily_quantity": round(float(panel["daily_quantity"].median()), 2),
                "total_units": int(panel["daily_quantity"].sum()),
            },
        ]
    )

    return panel, comparison_df


# ---------------------------------------------------------------------------
# 3. Baseline Model & Preprocessor
# ---------------------------------------------------------------------------
def predict_baseline(df: pd.DataFrame, train_global_mean: float) -> np.ndarray:
    """Model 1 (Baseline): Strictly past 14-day rolling average with safe fallbacks."""
    preds = np.where(
        df["rolling_avg_14d"].notna(),
        df["rolling_avg_14d"].to_numpy(dtype=float),
        np.where(
            df["hist_avg_demand"].notna(),
            df["hist_avg_demand"].to_numpy(dtype=float),
            train_global_mean,
        ),
    )
    return np.clip(preds, 0.0, None)


def build_preprocessor() -> Pipeline:
    """Create reusable scikit-learn preprocessing pipeline (fit strictly on train)."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )


# ---------------------------------------------------------------------------
# 4. Main Training & Model Selection Pipeline
# ---------------------------------------------------------------------------
def train_and_select_models() -> dict[str, object]:
    """Run full Phase 3 training, internal validation selection, and holdout test evaluation."""
    t0 = time.time()
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.PHASE3_REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[AdaptPrice Phase 3] Loading Phase 2 active-sales-day data: {config.PRODUCT_DAILY_FEATURES_PATH}")
    active_df = pd.read_csv(
        config.PRODUCT_DAILY_FEATURES_PATH,
        parse_dates=["date"],
        dtype={"stock_code": str, "dataset_split": str},
    )

    print(
        f"[AdaptPrice Phase 3] Constructing causal complete panel "
        f"(trailing K={config.ZERO_FILL_TRAILING_TRADING_DAYS} trading days)..."
    )
    panel_df, panel_comp_df = build_causal_complete_panel(active_df)
    panel_comp_df.to_csv(config.PANEL_COMPARISON_PATH, index=False)
    print(panel_comp_df.to_string(index=False))

    feature_cols = list(config.MODEL_FEATURE_COLUMNS)
    target_col = config.TARGET_COLUMN

    # Strict chronological train/test separation (test is NEVER used for tuning/selection)
    train_df = panel_df[panel_df["dataset_split"] == "train"].copy()
    test_df = panel_df[panel_df["dataset_split"] == "test"].copy()

    assert train_df["date"].max() < test_df["date"].min(), "Chronological leakage between train and test!"

    # Internal chronological validation split strictly inside train
    val_cutoff = pd.Timestamp(config.TRAIN_VAL_SPLIT_DATE)
    train_core_df = train_df[train_df["date"] < val_cutoff].copy()
    val_df = train_df[train_df["date"] >= val_cutoff].copy()
    assert train_core_df["date"].max() < val_df["date"].min() < test_df["date"].min()

    print(
        f"\n[AdaptPrice Phase 3] Chronological splits:\n"
        f"  - Train core (< {config.TRAIN_VAL_SPLIT_DATE}) : {len(train_core_df):,} rows\n"
        f"  - Internal val ({config.TRAIN_VAL_SPLIT_DATE} -> {train_df['date'].max().date()}) : {len(val_df):,} rows\n"
        f"  - Full train (< {config.TRAIN_TEST_SPLIT_DATE})  : {len(train_df):,} rows ({100*len(train_df)/len(panel_df):.1f}%)\n"
        f"  - Untouched test (>= {config.TRAIN_TEST_SPLIT_DATE}): {len(test_df):,} rows ({100*len(test_df)/len(panel_df):.1f}%)"
    )

    # ------------------------------------------------------------------
    # Stage A: Internal Validation Comparison (Model Selection WITHOUT test!)
    # ------------------------------------------------------------------
    print("\n[AdaptPrice Phase 3] Stage A: Internal validation (test untouched)...")
    val_preprocessor = build_preprocessor()
    X_core = val_preprocessor.fit_transform(train_core_df[feature_cols]).astype(np.float32)
    y_core = train_core_df[target_col].to_numpy(dtype=np.float32)
    X_val = val_preprocessor.transform(val_df[feature_cols]).astype(np.float32)
    y_val = val_df[target_col].to_numpy(dtype=np.float32)

    # Baseline on internal val
    core_mean = float(y_core.mean())
    val_pred_base = predict_baseline(val_df, core_mean)
    val_metrics_base = compute_regression_metrics(y_val, val_pred_base)
    print(f"  [Val] Baseline      -> MAE={val_metrics_base['mae']:.3f}, RMSE={val_metrics_base['rmse']:.3f}, WAPE={val_metrics_base['wape_pct']:.2f}%, R2={val_metrics_base['r2']:.4f}")

    # Random Forest on internal val
    rf_params = dict(
        n_estimators=80,
        max_depth=14,
        min_samples_leaf=20,
        max_samples=0.4,
        max_features="sqrt",
        random_state=config.MODEL_RANDOM_SEED,
        n_jobs=-1,
    )
    rf_val_model = RandomForestRegressor(**rf_params)
    rf_val_model.fit(X_core, y_core)
    val_pred_rf = np.clip(rf_val_model.predict(X_val), 0.0, None)
    val_metrics_rf = compute_regression_metrics(y_val, val_pred_rf)
    print(f"  [Val] Random Forest -> MAE={val_metrics_rf['mae']:.3f}, RMSE={val_metrics_rf['rmse']:.3f}, WAPE={val_metrics_rf['wape_pct']:.2f}%, R2={val_metrics_rf['r2']:.4f}")

    # XGBoost on internal val with early stopping (strictly on internal val, NEVER test!)
    # Enforce economic non-increasing monotonicity (-1) on candidate-price features
    # (`avg_price`, `price_change_pct`, `sim_price_vs_competitor_ratio`) so higher
    # candidate prices never produce spurious upward demand jumps and cannot exploit
    # `price_change_pct > 0` as a zero-sales-day shortcut.
    price_monotone_cols = {
        config.CANDIDATE_PRICE_COLUMN,
        *config.PRICE_DEPENDENT_DERIVED_COLUMNS,
    }
    monotone_constraints = tuple(-1 if col in price_monotone_cols else 0 for col in feature_cols)

    xgb_base_params = dict(
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=25,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=10.0,
        monotone_constraints=monotone_constraints,
        tree_method="hist",
        objective="reg:tweedie",
        tweedie_variance_power=1.3,
        random_state=config.MODEL_RANDOM_SEED,
        n_jobs=-1,
    )
    xgb_val_model = XGBRegressor(n_estimators=500, early_stopping_rounds=30, **xgb_base_params)
    xgb_val_model.fit(X_core, y_core, eval_set=[(X_val, y_val)], verbose=False)
    best_xgb_trees = int(xgb_val_model.best_iteration + 1)
    val_pred_xgb = np.clip(xgb_val_model.predict(X_val), 0.0, None)
    val_metrics_xgb = compute_regression_metrics(y_val, val_pred_xgb)
    print(f"  [Val] XGBoost ({best_xgb_trees} trees) -> MAE={val_metrics_xgb['mae']:.3f}, RMSE={val_metrics_xgb['rmse']:.3f}, WAPE={val_metrics_xgb['wape_pct']:.2f}%, R2={val_metrics_xgb['r2']:.4f}")

    # Select winning trainable ML model strictly on internal validation using
    # composite rank across WAPE, MAE, and RMSE (never R² alone, never test set)
    val_results = {
        "Baseline (14d Rolling Avg)": val_metrics_base,
        "Random Forest": val_metrics_rf,
        "XGBoost": val_metrics_xgb,
    }
    ml_val_scores = pd.DataFrame(
        {"Random Forest": val_metrics_rf, "XGBoost": val_metrics_xgb}
    ).T
    ml_val_scores["composite_rank"] = (
        ml_val_scores["wape_pct"].rank()
        + ml_val_scores["mae"].rank()
        + ml_val_scores["rmse"].rank()
    )
    selected_model_name = str(ml_val_scores["composite_rank"].idxmin())
    print(f"\n[AdaptPrice Phase 3] Selected best model (strictly via internal validation WAPE/MAE/RMSE): {selected_model_name}")

    # ------------------------------------------------------------------
    # Stage B: Fit Final Models on Full Train (< 2011-09-01) & Evaluate ONCE on Test
    # ------------------------------------------------------------------
    print("\n[AdaptPrice Phase 3] Stage B: Fitting final models on full train & evaluating on untouched test...")
    final_preprocessor = build_preprocessor()
    X_train = final_preprocessor.fit_transform(train_df[feature_cols]).astype(np.float32)
    y_train = train_df[target_col].to_numpy(dtype=np.float32)
    X_test = final_preprocessor.transform(test_df[feature_cols]).astype(np.float32)
    y_test = test_df[target_col].to_numpy(dtype=np.float32)

    train_global_mean = float(y_train.mean())
    test_pred_base = predict_baseline(test_df, train_global_mean)
    test_metrics_base = compute_regression_metrics(y_test, test_pred_base)

    rf_final = RandomForestRegressor(**rf_params)
    rf_final.fit(X_train, y_train)
    test_pred_rf = np.clip(rf_final.predict(X_test), 0.0, None)
    test_metrics_rf = compute_regression_metrics(y_test, test_pred_rf)

    xgb_final = XGBRegressor(n_estimators=best_xgb_trees, **xgb_base_params)
    xgb_final.fit(X_train, y_train, verbose=False)
    test_pred_xgb = np.clip(xgb_final.predict(X_test), 0.0, None)
    test_metrics_xgb = compute_regression_metrics(y_test, test_pred_xgb)

    comparison_rows = [
        {"model": "Baseline (14d Rolling Avg)", "split": "internal_val", **val_metrics_base},
        {"model": "Random Forest", "split": "internal_val", **val_metrics_rf},
        {"model": "XGBoost", "split": "internal_val", **val_metrics_xgb},
        {"model": "Baseline (14d Rolling Avg)", "split": "test", **test_metrics_base},
        {"model": "Random Forest", "split": "test", **test_metrics_rf},
        {"model": "XGBoost", "split": "test", **test_metrics_xgb},
    ]
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(config.MODEL_COMPARISON_PATH, index=False)

    print("\n[AdaptPrice Phase 3] Model Comparison (Holdout Test Set):")
    print(comparison_df[comparison_df["split"] == "test"].to_string(index=False))

    # Save best model artifact + preprocessor + metadata
    trained_models = {
        "Random Forest": rf_final,
        "XGBoost": xgb_final,
    }
    best_model = trained_models.get(selected_model_name, xgb_final)
    joblib.dump(best_model, config.BEST_DEMAND_MODEL_PATH, compress=3)
    joblib.dump(final_preprocessor, config.DEMAND_PREPROCESSOR_PATH, compress=3)

    # Save test predictions + key test features for standalone evaluation & SHAP script
    test_eval_df = test_df[
        ["stock_code", "date", "daily_quantity", "is_zero_sales_day", "has_wholesale_order"]
        + feature_cols
    ].copy()
    test_eval_df["pred_baseline"] = np.round(test_pred_base, 4)
    test_eval_df["pred_random_forest"] = np.round(test_pred_rf, 4)
    test_eval_df["pred_xgboost"] = np.round(test_pred_xgb, 4)
    best_pred_col = "pred_xgboost" if selected_model_name == "XGBoost" else "pred_random_forest"
    test_eval_df["pred_best"] = test_eval_df[best_pred_col]

    test_pred_path = config.PHASE3_REPORT_DIR / "test_predictions.csv.gz"
    test_eval_df.to_csv(test_pred_path, index=False, compression="gzip")

    # Save top-100 high-demand SKU list strictly from training volume (no test leakage!)
    top100_train_skus = (
        train_df.groupby("stock_code")["daily_quantity"]
        .sum()
        .nlargest(100)
        .index.tolist()
    )

    metadata = {
        "selected_model_name": selected_model_name,
        "selection_criterion": "Lowest composite rank across WAPE, MAE, and RMSE on internal chronological validation (2011-07-01 to 2011-08-31); test set untouched.",
        "model_class": type(best_model).__name__,
        "xgb_best_n_estimators": best_xgb_trees,
        "rf_params": rf_params,
        "xgb_params": {**xgb_base_params, "n_estimators": best_xgb_trees},
        "target_column": target_col,
        "feature_columns": feature_cols,
        "candidate_price_column": config.CANDIDATE_PRICE_COLUMN,
        "price_dependent_derived_columns": config.PRICE_DEPENDENT_DERIVED_COLUMNS,
        "zero_sales_panel_rule": f"Causal trailing K={config.ZERO_FILL_TRAILING_TRADING_DAYS} store trading days after any positive sale (excludes 135 closed non-trading days, pre-launch dates, and gaps > K trading days).",
        "train_val_split_date": config.TRAIN_VAL_SPLIT_DATE,
        "train_test_split_date": config.TRAIN_TEST_SPLIT_DATE,
        "row_counts": {
            "active_sales_rows": int(len(active_df)),
            "complete_panel_rows": int(len(panel_df)),
            "zero_sales_rows": int(panel_df["is_zero_sales_day"].sum()),
            "train_core_rows": int(len(train_core_df)),
            "internal_val_rows": int(len(val_df)),
            "full_train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
        },
        "train_global_mean_demand": round(train_global_mean, 4),
        "validation_metrics": val_results,
        "test_metrics": {
            "Baseline (14d Rolling Avg)": test_metrics_base,
            "Random Forest": test_metrics_rf,
            "XGBoost": test_metrics_xgb,
        },
        "top100_train_demand_skus": top100_train_skus,
        "artifacts": {
            "best_model": str(config.BEST_DEMAND_MODEL_PATH),
            "preprocessor": str(config.DEMAND_PREPROCESSOR_PATH),
            "metadata": str(config.DEMAND_MODEL_METADATA_PATH),
        },
        "training_runtime_seconds": round(time.time() - t0, 2),
    }
    config.DEMAND_MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"\n[AdaptPrice Phase 3] Saved model artifacts -> {config.MODELS_DIR}")
    print(f"[AdaptPrice Phase 3] Saved model_comparison.csv & test_predictions.csv.gz -> {config.PHASE3_REPORT_DIR}")
    print(f"[AdaptPrice Phase 3] Total runtime: {metadata['training_runtime_seconds']:.1f}s")
    return metadata


if __name__ == "__main__":
    train_and_select_models()
