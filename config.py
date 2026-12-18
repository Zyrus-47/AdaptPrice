from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

RAW_DATA_PATH = PROJECT_ROOT / "Data" / "online_retail_II.xlsx"
PROCESSED_DIR = PROJECT_ROOT / "Data" / "processed"

CLEANED_DATA_PATH = PROCESSED_DIR / "cleaned_retail_data.csv"
CLEANING_SUMMARY_PATH = PROCESSED_DIR / "cleaning_summary.csv"
PRODUCT_DAILY_FEATURES_PATH = PROCESSED_DIR / "product_daily_features.csv"
PRODUCT_DAILY_FEATURES_GZ_PATH = PROCESSED_DIR / "product_daily_features.csv.gz"
PRICE_ELASTICITY_PATH = PROCESSED_DIR / "price_elasticity.csv"

PHASE2_REPORT_DIR = PROJECT_ROOT / "reports" / "phase2"
FEATURE_SUMMARY_PATH = PHASE2_REPORT_DIR / "feature_summary.md"

MODELS_DIR = PROJECT_ROOT / "models"
BEST_DEMAND_MODEL_PATH = MODELS_DIR / "best_demand_model.joblib"
DEMAND_PREPROCESSOR_PATH = MODELS_DIR / "demand_preprocessor.joblib"
DEMAND_MODEL_METADATA_PATH = MODELS_DIR / "demand_model_metadata.json"

PHASE3_REPORT_DIR = PROJECT_ROOT / "reports" / "phase3"
MODEL_COMPARISON_PATH = PHASE3_REPORT_DIR / "model_comparison.csv"
MODEL_EVALUATION_REPORT_PATH = PHASE3_REPORT_DIR / "model_evaluation.md"
PANEL_COMPARISON_PATH = PHASE3_REPORT_DIR / "panel_comparison.csv"

PHASE4_REPORT_DIR = PROJECT_ROOT / "reports" / "phase4"
PRICE_OPTIMIZATION_RESULTS_PATH = PHASE4_REPORT_DIR / "price_optimization_results.csv"
OPTIMIZATION_EVALUATION_PATH = PHASE4_REPORT_DIR / "optimization_evaluation.md"

TRAIN_TEST_SPLIT_DATE = "2011-09-01"
TRAIN_VAL_SPLIT_DATE = "2011-07-01"

ZERO_FILL_TRAILING_TRADING_DAYS = 5
ROLLING_WINDOWS_DAYS = (7, 14)

MODEL_RANDOM_SEED = 42
SHAP_SAMPLE_SIZE = 4000

ELASTICITY_MIN_OBSERVATIONS = 20
ELASTICITY_MIN_DISTINCT_PRICES = 3
ELASTICITY_MIN_PRICE_CV = 0.02
ELASTICITY_MIN_RETAIL_OBS = 15
ELASTICITY_CONFIDENCE_LEVEL = 0.95

ELASTICITY_HIGH_CONF_MIN_OBS = 50
ELASTICITY_HIGH_CONF_PVALUE = 0.05
ELASTICITY_HIGH_CONF_MIN_R2 = 0.05

SIMULATION_RANDOM_SEED = 42

SIM_GROSS_MARGIN_MEAN = 0.40
SIM_GROSS_MARGIN_STD = 0.05
SIM_GROSS_MARGIN_MIN = 0.25
SIM_GROSS_MARGIN_MAX = 0.55

SIM_INVENTORY_DAYS_COVER_MIN = 7
SIM_INVENTORY_DAYS_COVER_MAX = 45
SIM_INVENTORY_DEFAULT_DEMAND = 10.0
SIM_INVENTORY_MIN_UNITS = 5

SIM_COMPETITOR_RATIO_MEAN = 1.00
SIM_COMPETITOR_RATIO_STD = 0.06
SIM_COMPETITOR_RATIO_MIN = 0.85
SIM_COMPETITOR_RATIO_MAX = 1.15

IDENTIFIER_COLUMNS = ["stock_code", "date", "dataset_split"]

TARGET_COLUMN = "daily_quantity"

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

CANDIDATE_PRICE_COLUMN = "avg_price"
PRICE_DEPENDENT_DERIVED_COLUMNS = [
    "price_change_pct",
    "sim_price_vs_competitor_ratio",
]

DEFAULT_PRICE_RANGE_PCT = 0.20
MAX_PRICE_RANGE_PCT = 0.30
DEFAULT_PRICE_GRID_POINTS = 41
MIN_CANDIDATE_PRICE = 0.01

MONOTONICITY_TOLERANCE = 1e-4
PROFIT_ZERO_EPSILON = 1e-6

SIMULATION_DISCLAIMER = (
    "DISCLAIMER: Expected profit, unit cost, inventory, and competitor prices in "
    "AdaptPrice are scenario simulations based on configurable assumptions in config.py, "
    "not realised business accounting figures. Historical price-demand relationships "
    "learned by the demand model are observational, not causal."
)
