"""AdaptPrice — Central Configuration File.

Stores project paths, feature-engineering parameters, chronological split
boundaries, price-elasticity eligibility thresholds, and clearly labelled
assumptions for simulated business variables (cost, inventory, competitor price).

All simulated assumptions live here so they can be modified in one place
without touching pipeline code.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Project & File Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent

RAW_DATA_PATH = PROJECT_ROOT / "Data" / "online_retail_II.xlsx"
PROCESSED_DIR = PROJECT_ROOT / "Data" / "processed"

CLEANED_DATA_PATH = PROCESSED_DIR / "cleaned_retail_data.csv"
CLEANING_SUMMARY_PATH = PROCESSED_DIR / "cleaning_summary.csv"
PRODUCT_DAILY_FEATURES_PATH = PROCESSED_DIR / "product_daily_features.csv"
PRICE_ELASTICITY_PATH = PROCESSED_DIR / "price_elasticity.csv"

PHASE2_REPORT_DIR = PROJECT_ROOT / "reports" / "phase2"
FEATURE_SUMMARY_PATH = PHASE2_REPORT_DIR / "feature_summary.md"

# Phase 3: Demand Forecasting Paths
MODELS_DIR = PROJECT_ROOT / "models"
BEST_DEMAND_MODEL_PATH = MODELS_DIR / "best_demand_model.joblib"
DEMAND_PREPROCESSOR_PATH = MODELS_DIR / "demand_preprocessor.joblib"
DEMAND_MODEL_METADATA_PATH = MODELS_DIR / "demand_model_metadata.json"

PHASE3_REPORT_DIR = PROJECT_ROOT / "reports" / "phase3"
MODEL_COMPARISON_PATH = PHASE3_REPORT_DIR / "model_comparison.csv"
MODEL_EVALUATION_REPORT_PATH = PHASE3_REPORT_DIR / "model_evaluation.md"
PANEL_COMPARISON_PATH = PHASE3_REPORT_DIR / "panel_comparison.csv"

# Phase 4: Dynamic Pricing & Profit Optimisation Paths
PHASE4_REPORT_DIR = PROJECT_ROOT / "reports" / "phase4"
PRICE_OPTIMIZATION_RESULTS_PATH = PHASE4_REPORT_DIR / "price_optimization_results.csv"
OPTIMIZATION_EVALUATION_PATH = PHASE4_REPORT_DIR / "optimization_evaluation.md"

# ---------------------------------------------------------------------------
# 2. Feature Engineering & Chronological Train-Test Split Parameters
# ---------------------------------------------------------------------------
# Chronological cutoff separating historical training data from future test data.
# Cutoff 2011-09-01 yields ~81.3% training rows (Dec 2009 – Aug 2011) and
# ~18.7% test rows (Sep 2011 – Dec 2011), capturing Q4 seasonality in evaluation.
TRAIN_TEST_SPLIT_DATE = "2011-09-01"

# Internal chronological validation cutoff strictly inside the training period
# (used ONLY for XGBoost early stopping; the test set remains 100% untouched).
TRAIN_VAL_SPLIT_DATE = "2011-07-01"

# Causal zero-sales panel setting:
# On store trading days (days with >= 1 store-wide sale), a product is included
# as a zero-sales observation ONLY if it had a positive sale within the past K
# store trading days. This excludes non-trading days (Saturdays/holidays),
# pre-launch periods, discontinued items, and extended stockouts/off-seasons
# WITHOUT peeking at future sales.
ZERO_FILL_TRAILING_TRADING_DAYS = 5

# Calendar-day rolling windows (strictly past-only: [t - W days, t - 1 day])
ROLLING_WINDOWS_DAYS = (7, 14)

# Phase 3 model random seed & SHAP sample size
MODEL_RANDOM_SEED = 42
SHAP_SAMPLE_SIZE = 4000

# ---------------------------------------------------------------------------
# 3. Price Elasticity Estimation Thresholds
# ---------------------------------------------------------------------------
# Minimum active sales days required to fit a product-level log-log regression
ELASTICITY_MIN_OBSERVATIONS = 20

# Minimum distinct daily average prices (rounded to 2 decimals) so elasticity
# is estimated from real within-product price variation rather than 2 noisy points
ELASTICITY_MIN_DISTINCT_PRICES = 3

# Minimum coefficient of variation (std / mean) of daily price (2%)
ELASTICITY_MIN_PRICE_CV = 0.02

# Minimum retail-only (non-wholesale-outlier) days for wholesale-adjusted check
ELASTICITY_MIN_RETAIL_OBS = 15

# Confidence interval level for OLS slope uncertainty
ELASTICITY_CONFIDENCE_LEVEL = 0.95

# Quality tier thresholds (for transparent reporting of estimate reliability)
ELASTICITY_HIGH_CONF_MIN_OBS = 50
ELASTICITY_HIGH_CONF_PVALUE = 0.05
ELASTICITY_HIGH_CONF_MIN_R2 = 0.05

# ---------------------------------------------------------------------------
# 4. Simulated Business Variable Assumptions (NOT Historical Facts!)
# ---------------------------------------------------------------------------
# The UCI Online Retail II dataset does NOT contain unit costs, stock levels,
# or competitor prices. The parameters below control reproducible simulations
# prefixed with `sim_` so simulated variables are always clearly distinguished
# from observed historical data.
SIMULATION_RANDOM_SEED = 42

# 4a. Simulated Unit Cost (`sim_unit_cost`)
# Assumed average gross margin (e.g., 0.40 => average cost is 60% of base price).
# Base price is computed strictly from training-period median price (falling
# back to a cold-start product's first observed price) to avoid future leakage.
SIM_GROSS_MARGIN_MEAN = 0.40
SIM_GROSS_MARGIN_STD = 0.05      # Reproducible per-SKU margin variation
SIM_GROSS_MARGIN_MIN = 0.25      # Floor gross margin (max cost ratio = 0.75)
SIM_GROSS_MARGIN_MAX = 0.55      # Ceiling gross margin (min cost ratio = 0.45)

# 4b. Simulated Available Inventory (`sim_available_inventory`)
# Simulated daily opening stock expressed as a reproducible number of days of
# cover relative to past average daily demand (strictly past-only demand).
SIM_INVENTORY_DAYS_COVER_MIN = 7
SIM_INVENTORY_DAYS_COVER_MAX = 45
SIM_INVENTORY_DEFAULT_DEMAND = 10.0  # Fallback demand for day-1 cold-start SKUs
SIM_INVENTORY_MIN_UNITS = 5          # Minimum positive stock level

# 4c. Simulated Competitor Reference Price (`sim_competitor_price`)
# Competitor price simulated around the product's historical reference price
# (strictly past `hist_median_price`, falling back to `avg_price` on day 1).
SIM_COMPETITOR_RATIO_MEAN = 1.00  # Centered at parity with reference price
SIM_COMPETITOR_RATIO_STD = 0.06   # ±6% typical market spread
SIM_COMPETITOR_RATIO_MIN = 0.85   # Max 15% below reference
SIM_COMPETITOR_RATIO_MAX = 1.15   # Max 15% above reference

# ---------------------------------------------------------------------------
# 5. Explicit Column Schema for Phase 3 Demand Forecasting
# ---------------------------------------------------------------------------
IDENTIFIER_COLUMNS = ["stock_code", "date", "dataset_split"]

TARGET_COLUMN = "daily_quantity"

# Contemporaneous observed columns (occur simultaneously with daily_quantity
# and MUST NOT be used as model input features to prevent target leakage)
NON_FEATURE_OBSERVED_COLUMNS = [
    "daily_revenue",
    "median_price",
    "num_transactions",
    "num_unique_customers",
    "has_wholesale_order",
]

CALENDAR_FEATURE_COLUMNS = [
    "day_of_week",
    "day_of_month",
    "month",
    "quarter",
    "year",
    "is_weekend",
    "is_month_end",
]

HISTORICAL_DEMAND_FEATURE_COLUMNS = [
    "sales_lag_1",
    "days_since_prev_sale",
    "prev_7d_sales",
    "prev_14d_sales",
    "rolling_avg_7d",
    "rolling_avg_14d",
]

PRICE_FEATURE_COLUMNS = [
    "avg_price",
    "prev_avg_price",
    "hist_median_price",
    "price_change_pct",
]

PRODUCT_FEATURE_COLUMNS = [
    "hist_avg_demand",
    "hist_total_revenue",
    "hist_num_transactions",
    "product_sales_frequency",
]

SIMULATED_BUSINESS_COLUMNS = [
    "sim_unit_cost",
    "sim_assumed_margin",
    "sim_available_inventory",
    "sim_competitor_price",
    "sim_price_vs_competitor_ratio",
]

MODEL_FEATURE_COLUMNS = (
    CALENDAR_FEATURE_COLUMNS
    + HISTORICAL_DEMAND_FEATURE_COLUMNS
    + PRICE_FEATURE_COLUMNS
    + PRODUCT_FEATURE_COLUMNS
    + SIMULATED_BUSINESS_COLUMNS
)

# Candidate-price compatibility schema for prediction & Phase 4 optimisation:
# When evaluating an alternative candidate price `p` at prediction time,
# `CANDIDATE_PRICE_COLUMN` is set to `p` and `PRICE_DEPENDENT_DERIVED_COLUMNS`
# are dynamically recomputed from strictly past references (`hist_median_price`,
# `sim_competitor_price`) so alternative pricing scenarios stay consistent.
CANDIDATE_PRICE_COLUMN = "avg_price"
PRICE_DEPENDENT_DERIVED_COLUMNS = [
    "price_change_pct",
    "sim_price_vs_competitor_ratio",
]

# ---------------------------------------------------------------------------
# 6. Phase 4: Dynamic Pricing & Profit Optimisation Guardrails
# ---------------------------------------------------------------------------
# Candidate price search range around each product's reference price
DEFAULT_PRICE_RANGE_PCT = 0.20   # ±20% default guardrail
MAX_PRICE_RANGE_PCT = 0.30       # ±30% maximum allowed guardrail
DEFAULT_PRICE_GRID_POINTS = 41   # Odd count ensures exact reference price sits at midpoint
MIN_CANDIDATE_PRICE = 0.01       # Strict positive price floor (GBP)

# Numerical tolerances for validation & tie-breaking
MONOTONICITY_TOLERANCE = 1e-4
PROFIT_ZERO_EPSILON = 1e-6

# Explicit simulation & causal disclaimer surfaced in Phase 4 reports and Phase 5 UI
SIMULATION_DISCLAIMER = (
    "DISCLAIMER: Expected profit, unit cost, inventory, and competitor prices in "
    "AdaptPrice are scenario simulations based on configurable assumptions in config.py, "
    "not realised business accounting figures. Historical price-demand relationships "
    "learned by the demand model are observational, not causal."
)


