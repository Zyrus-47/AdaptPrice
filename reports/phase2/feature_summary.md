# AdaptPrice — Phase 2: Feature Engineering & Price Elasticity Summary

## 1. Overview & Product-Day Dataset Profile

Phase 2 transforms the `1,003,352` cleaned line-item transactions from Phase 1 (`Data/processed/cleaned_retail_data.csv`) into a modeling-ready **product-day** feature table (`Data/processed/product_daily_features.csv`) and a product-level **price elasticity** table (`Data/processed/price_elasticity.csv`).

| Metric | Value |
|---|---|
| Source cleaned transactions | 1,003,352 |
| Aggregated product-day rows (`stock_code`, `date`) | **529,893** |
| Total columns in `product_daily_features.csv` | **35** |
| Unique products (`stock_code`) | **4,730** |
| Unique trading dates | **604** (`2009-12-01` → `2011-12-09`) |
| Chronological split cutoff (`config.TRAIN_TEST_SPLIT_DATE`) | **`2011-09-01`** |
| Training rows (`date < 2011-09-01`) | **430,795** (81.3%) |
| Test rows (`date >= 2011-09-01`) | **99,098** (18.7%) |
| Test SKUs seen during training | **2,926 / 3,183** (91.9%) |

> **Why group by `stock_code` instead of `description`?** Phase 1 revealed that 600 SKUs changed product description text across 2009–2011. Aggregating strictly on standardised uppercase `stock_code` keeps each product's time series intact.

---

## 2. Explicit Schema: Identifiers, Target, Non-Features & Model Features

To guarantee **zero target leakage** in Phase 3 demand forecasting, columns are partitioned into four explicit groups (mirrored in `config.py`):

### 2.1 Identifiers (3 columns — metadata, not numeric predictors)
| Column | Type | Description |
|---|---|---|
| `stock_code` | string | Standardised uppercase product identifier |
| `date` | date | Calendar date of sales (`YYYY-MM-DD`) |
| `dataset_split` | string | Chronological split label: `"train"` (`< 2011-09-01`) or `"test"` (`>= 2011-09-01`) |

### 2.2 Target Variable (1 column)
| Column | Type | Description |
|---|---|---|
| `daily_quantity` | int | **Primary forecasting target:** total units of `stock_code` sold on `date` |

### 2.3 Contemporaneous Observed Columns (5 columns — **DO NOT USE as Phase 3 model inputs**)
These columns are measured *at the end of day `t`* simultaneously with `daily_quantity`. Using them as features when predicting `daily_quantity` would cause severe **target leakage**:
- `daily_revenue` — directly equals `sum(quantity * unit_price)` on day `t`
- `median_price` — same-day median across realised transactions
- `num_transactions` — same-day count of realised line items
- `num_unique_customers` — same-day count of unique non-null customer IDs
- `has_wholesale_order` — whether day `t` included a bulk-quantity outlier (`is_qty_outlier_iqr`)

### 2.4 Model Input Features (26 columns — safe for Phase 3 forecasting)

#### Calendar Features (7 columns)
| Column | Description |
|---|---|
| `day_of_week` | Day of week (`0` = Monday … `6` = Sunday) |
| `day_of_month` | Day of month (`1`–`31`) |
| `month` | Calendar month (`1`–`12`) |
| `quarter` | Calendar quarter (`1`–`4`) |
| `year` | Calendar year (`2009`–`2011`) |
| `is_weekend` | Binary indicator (`1` for Saturday/Sunday, else `0`) |
| `is_month_end` | Binary indicator (`1` on last calendar day of month, else `0`) |

#### Historical Demand Features — Strictly Past-Only (6 columns)
| Column | Missing Count | Anti-Leakage Definition |
|---|---:|---|
| `sales_lag_1` | 4,730 (0.89%) | Previous observed sales day's `daily_quantity` (`shift(1)` per `stock_code`). `NaN` on a product's first observed date. |
| `days_since_prev_sale` | 4,730 (0.89%) | Exact calendar days elapsed since the previous observed sale of that SKU. |
| `prev_7d_sales` | 4,730 (0.89%) | Sum of units sold strictly in `[t - 7 days, t - 1 day]` (`rolling("7D", closed="left")`). `NaN` on day 1; `0.0` only when product had prior history and sold 0 units in the past 7 days. |
| `prev_14d_sales` | 4,730 (0.89%) | Sum of units sold strictly in `[t - 14 days, t - 1 day]` (`rolling("14D", closed="left")`). |
| `rolling_avg_7d` | 4,730 (0.89%) | True daily sales rate over trailing calendar days: `prev_7d_sales / min(elapsed_days, 7)`. |
| `rolling_avg_14d` | 4,730 (0.89%) | True daily sales rate over trailing calendar days: `prev_14d_sales / min(elapsed_days, 14)`. |

#### Price Features (4 columns)
| Column | Missing Count | Definition |
|---|---:|---|
| `avg_price` | 0 | Current day's average selling price (the **pricing decision variable** on day `t`). |
| `prev_avg_price` | 4,730 (0.89%) | Previous observed sales day's average price (`shift(1)`). |
| `hist_median_price` | 4,730 (0.89%) | Expanding median of strictly past `avg_price` values before day `t`. |
| `price_change_pct` | 4,730 (0.89%) | Percentage change from `prev_avg_price` to `avg_price`: `((avg_price - prev_avg_price) / prev_avg_price) * 100`. |

#### Product Historical Features — Strictly Past-Only (4 columns)
| Column | Missing Count | Definition |
|---|---:|---|
| `hist_avg_demand` | 4,730 (0.89%) | Expanding average daily quantity strictly before day `t`. |
| `hist_total_revenue` | 4,730 (0.89%) | Expanding cumulative revenue strictly before day `t`. |
| `hist_num_transactions` | 4,730 (0.89%) | Expanding cumulative transaction count strictly before day `t`. |
| `product_sales_frequency` | 4,730 (0.89%) | Prior active sales days divided by elapsed calendar days since the product's first sale (bounded in `(0, 1]`). |

> **Missing Lag Handling:** Notice that all 13 past-history columns have **exactly 4,730 missing values** — one per SKU on its very first observed sales date. We deliberately preserve `NaN` on day 1 rather than fabricating synthetic pre-history. Tree-based models in Phase 3 (LightGBM/XGBoost/HistGradientBoosting) handle `NaN` natively, while linear/neural models can drop day-1 rows or apply explicit train-only imputation.

---

## 3. Clearly Labelled Simulated Business Variables (`sim_*`)

> **IMPORTANT DISCLAIMER:** The UCI Online Retail II dataset contains **no actual unit cost, inventory, or competitor price records**. All `sim_*` columns are **synthetic approximations** configured in `config.py` (`SIMULATION_RANDOM_SEED = 42`) so Phase 4 profit optimisation has realistic inputs without presenting simulated numbers as historical facts.

| Column | Formula / Reproducible Simulation Rule (`config.py`) | Anti-Leakage Safeguard |
|---|---|---|
| `sim_assumed_margin` | Per-SKU draw from `Normal(0.40, 0.05)` clipped to `[0.25, 0.55]` | Deterministic per sorted `stock_code` |
| `sim_unit_cost` | `base_price × (1 - sim_assumed_margin)` | `base_price` uses **train-only** median price per SKU (fallback: first observed price for cold-start test SKUs) |
| `sim_available_inventory` | `round(past_demand_proxy × Uniform(7, 45))`, min `5` units | Uses strictly past demand (`rolling_avg_14d` → `hist_avg_demand` → fallback `10.0`); never reads day-`t` demand |
| `sim_competitor_price` | `ref_price × clip(Normal(1.00, 0.06), 0.85, 1.15)` | `ref_price` uses strictly past `hist_median_price` (fallback: `avg_price` on day 1) |
| `sim_price_vs_competitor_ratio` | `avg_price / sim_competitor_price` | Relative price positioning (`< 1.0` = cheaper than competitor) |

---

## 4. Within-Product Price Elasticity Findings

Price elasticity is estimated separately for each product using within-product log-log OLS:

$$\ln(\text{Daily Quantity}_{i,t}) = \alpha_i + \varepsilon_i \cdot \ln(\text{Avg Price}_{i,t}) + u_{i,t}$$

### 4.1 Eligibility & Quality Breakdown (`4,730` total SKUs)
Eligibility criteria (`config.py`): `n_observations >= 20` active sales days, `n_distinct_prices >= 3` distinct daily prices, and `price_cv >= 0.02` (≥2% price coefficient of variation).

| Category / Tier | SKU Count | Share of Catalog |
|---|---:|---:|
| **Estimated (eligible)** | **3,395** | **71.78%** |
| ↳ `high_confidence` (`n >= 50`, `p < 0.05`, `R² >= 0.05`, `SE < 1.0`) | 2,168 | 45.84% |
| ↳ `moderate_confidence` (`p < 0.10`, `SE < 2.0`) | 808 | 17.08% |
| ↳ `low_confidence` (noisy/insignificant slope) | 419 | 8.86% |
| **Insufficient data (flagged, not forced)** | **1,335** | **28.22%** |

### 4.2 Sensitivity Distribution & Wholesale Quantity-Discount Check
- **Sensitivity distribution across all 4,730 SKUs:**
  - `highly_elastic (< -1.5)`: **1,599 SKUs** (33.8%)
  - `elastic (-1.5 to -1.0)`: **927 SKUs** (19.6%)
  - `inelastic (-1.0 to 0.0)`: **781 SKUs** (16.5%)
  - `positive_or_confounded (>= 0.0)`: **88 SKUs** (1.9% — typically caused by seasonal demand spikes coinciding with higher prices)
  - `insufficient_data`: **1,335 SKUs** (28.2%)
- **Distribution percentiles (3,395 estimated SKUs, all active days):**
  - Median = **-1.44**, Mean = **-1.70**, IQR = **-2.00 to -0.98**, 10th–90th pct = **-2.57 to -0.59**, Median $R^2$ = **0.163**.
- **Wholesale quantity-discount bias check (`n = 3,317` comparable SKUs):**
  - Median all-days elasticity: **-1.421**
  - Median **retail-only** elasticity (excluding wholesale bulk-outlier days): **-1.189**
  - **75.34%** of comparable SKUs show a more negative elasticity when wholesale bulk-discount days are included!
  - **Key econometric lesson:** In observational retail data with volume tiers, *large orders trigger lower unit prices* (reverse causality). Raw log-log slopes therefore tend to **overstate true causal price sensitivity**. Observational elasticity is a useful diagnostic signal — **not proof of causal price effects** — and `price_elasticity.csv` reports both `elasticity` (all days), `elasticity_retail` (retail-only), and `elasticity_train` (training-period only).

### 4.3 Most Price-Sensitive Products (High-Confidence, Revenue ≥ £5,000)
| Stock Code | Product Name | Elasticity (All) | Elasticity (Retail-Only) | Std Error | $R^2$ | Active Days | Revenue (£) |
|---|---|---:|---:|---:|---:|---:|---:|
| `16156S` | WRAP PINK FAIRY CAKES | -9.90 | — *(mostly bulk)* | 0.76 | 0.377 | 283 | £6,558.62 |
| `62018` | SOMBRERO | -8.99 | -4.42 | 0.58 | 0.692 | 108 | £12,450.85 |
| `21500` | PINK POLKADOT WRAP | -8.35 | — *(mostly bulk)* | 0.77 | 0.261 | 336 | £6,443.00 |
| `23084` | RABBIT NIGHT LIGHT | -5.35 | -2.63 | 0.46 | 0.499 | 136 | £66,870.03 |
| `84568` | GIRLS ALPHABET IRON ON PATCHES | -5.18 | +0.09 *(bulk-driven)* | 0.22 | 0.709 | 223 | £7,788.67 |
| `85042` | ANTIQUE LILY FAIRY LIGHTS | -4.27 | -3.87 | 0.87 | 0.126 | 170 | £12,234.56 |
| `22740` | POLKADOT PEN | -4.13 | -0.53 *(bulk-driven)* | 0.32 | 0.521 | 151 | £11,395.31 |
| `22909` | SET OF 20 VINTAGE CHRISTMAS NAPKINS | -3.94 | -3.56 | 0.46 | 0.263 | 206 | £15,275.82 |
| `22741` | FUNKY DIVA PEN | -3.89 | +0.28 *(bulk-driven)* | 0.26 | 0.534 | 194 | £9,173.03 |
| `21787` | RAIN PONCHO RETROSPOT | -3.37 | -2.62 | 0.29 | 0.316 | 292 | £11,926.08 |

*(Notice how contrasting `Elasticity (All)` vs `Elasticity (Retail-Only)` immediately reveals which extreme slopes are true retail sensitivity—like `23084 Rabbit Night Light`, `85042 Antique Lily Fairy Lights`, and `22909 Vintage Christmas Napkins`—versus volume-tier bulk discounts like `84568` and `22741`!)*

### 4.4 Least Price-Sensitive (Inelastic) Products (High-Confidence, Revenue ≥ £5,000)
| Stock Code | Product Name | Elasticity (All) | Elasticity (Retail-Only) | Std Error | $R^2$ | Active Days | Revenue (£) |
|---|---|---:|---:|---:|---:|---:|---:|
| `37370` | RETRO COFFEE MUGS ASSORTED | -0.50 | -0.47 | 0.08 | 0.137 | 273 | £10,821.29 |
| `37500` | TEA TIME TEAPOT IN GIFT BOX | -0.54 | -0.53 | 0.16 | 0.050 | 213 | £6,787.46 |
| `21700` | BIG DOUGHNUT FRIDGE MAGNETS | -0.59 | -0.56 | 0.06 | 0.217 | 309 | £7,028.51 |
| `22282` | 12 EGG HOUSE PAINTED WOOD | -0.61 | -0.44 | 0.17 | 0.067 | 175 | £7,304.69 |
| `85175` | CACTI T-LIGHT CANDLES | -0.63 | -0.53 | 0.07 | 0.215 | 288 | £6,606.26 |
| `21625` | VINTAGE UNION JACK APRON | -0.67 | -0.59 | 0.16 | 0.066 | 251 | £7,037.62 |
| `22278` | OVERNIGHT BAG VINTAGE ROSE PAISLEY | -0.69 | -0.66 | 0.14 | 0.080 | 262 | £5,959.53 |
| `21714` | CITRONELLA CANDLE GARDEN POT | -0.71 | -0.82 | 0.18 | 0.052 | 279 | £6,182.39 |
| `22945` | CHRISTMAS METAL TAGS ASSORTED | -0.73 | -0.68 | 0.11 | 0.238 | 155 | £7,365.70 |
| `21114` | LAVENDER SCENTED FABRIC HEART | -0.74 | -0.66 | 0.09 | 0.180 | 313 | £7,306.14 |

---

## 5. Saved Charts in `reports/phase2/`
- `01_elasticity_distribution.png` — Distribution of all-days vs retail-only elasticities & SKU classification breakdown
- `02_most_and_least_price_sensitive.png` — High-confidence most vs least price-sensitive products with 95% CIs
- `03_wholesale_discount_bias_check.png` — Scatter plot quantifying quantity-discount downward shift across 3,317 SKUs
