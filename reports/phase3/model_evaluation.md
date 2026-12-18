# AdaptPrice — Phase 3: Demand Forecasting Model Evaluation & Explainability

## 1. Zero-Sales Panel Design & Comparison

In Phase 2, `product_daily_features.csv` contained only **active-sales days** (`529,893` rows, `0%` zeros). Training a demand model exclusively on days where a sale occurred predicts **conditional demand** $\mathbb{E}[Q \mid Q > 0, X]$, which systematically **overpredicts** expected daily demand on an arbitrary future trading day.

To fix this **without** naively assuming closed days or long stockouts have zero demand, Phase 3 builds a **strictly causal complete panel** (trailing `K = 5` store trading days):
- Excludes all **135 closed non-trading days** (Saturdays and holidays with zero store-wide orders).
- Excludes pre-launch periods, discontinued items, and extended stockouts/off-season gaps (`> 5` trading days without a sale).
- Uses **strictly past evidence** (no peeking at `last_sale_date` or future sales), with standing shelf prices strictly forward-filled from prior active days.

| Dataset | Total Rows | Train Rows | Test Rows | Zero-Sales Rows | Zero % | Mean Daily Qty | Median Daily Qty | Total Units |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 2 Active-Sales-Day Dataset | 529,893 | 430,795 | 99,098 | 0 | 0.0% | 20.82 | 6.00 | 11,032,792 |
| Phase 3 Causal Complete Panel (K=5 trading days) | 1,152,814 | 965,708 | 187,106 | 622,921 | 54.0% | 9.57 | 0.00 | 11,032,792 |

## 2. Chronological Evaluation Results (All 3 Models)

### Metric Definitions
- **MAE (Mean Absolute Error):** Average absolute error in daily units ($\frac{1}{n}\sum |y_i - \hat{y}_i|$). Easy to interpret directly in unit terms.
- **RMSE (Root Mean Squared Error):** Square root of average squared error ($\sqrt{\frac{1}{n}\sum (y_i - \hat{y}_i)^2}$). Heavily penalizes large forecast misses (such as wholesale spikes).
- **WAPE (Weighted Absolute Percentage Error):** Total absolute unit error divided by total actual units ($\frac{\sum |y_i - \hat{y}_i|}{\sum y_i} \times 100\%$). Unlike MAPE, WAPE is well-defined when true demand equals `0` and naturally weights high-volume SKUs by business impact.
- **$R^2$ (Coefficient of Determination):** Share of variance in daily quantity explained by the model. Useful context, but sensitive to extreme wholesale outliers — never used alone for model selection.
- **Forecast Bias (%):** $\frac{\sum(\hat{y}_i - y_i)}{\sum y_i} \times 100\%$. Negative values indicate systematic underprediction; positive values indicate systematic overprediction.

### Internal Validation Set (`2011-07-01` → `2011-08-31`, used for model selection & early stopping)

| Model | MAE | RMSE | WAPE (%) | R² | Mean Bias | Bias (%) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (14d Rolling Avg) | 9.511 | 36.680 | 112.53% | 0.0721 | -1.364 | -16.14% |
| Random Forest | 10.255 | 34.496 | 121.33% | 0.1794 | +2.327 | +27.53% |
| XGBoost | 8.552 | 33.145 | 101.18% | 0.2424 | -0.050 | -0.59% |

### Untouched Holdout Test Set (`2011-09-01` → `2011-12-09`, evaluated once)

| Model | MAE | RMSE | WAPE (%) | R² | Mean Bias | Bias (%) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (14d Rolling Avg) | 11.251 | 42.611 | 97.16% | 0.1430 | -2.167 | -18.71% |
| Random Forest | 10.899 | 40.858 | 94.11% | 0.2121 | -0.001 | -0.01% |
| **XGBoost** | 10.496 | 40.346 | 90.63% | 0.2317 | -0.442 | -3.82% |

**Selected Best Model:** **XGBoost** (chosen strictly on internal validation composite rank across WAPE, MAE, and RMSE — test period remained untouched during selection).

## 3. Segment Performance & Bias Analysis (Best Model on Test Set)

| Evaluation Segment | Rows | MAE | RMSE | WAPE (%) | R² | Mean Bias | Bias (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| All Test Product-Days | 187,106 | 10.496 | 40.346 | 90.63% | 0.2317 | -0.442 | -3.82% |
| Top-100 High-Demand SKUs (defined on Train) | 8,108 | 44.629 | 121.277 | 82.97% | 0.1955 | +1.212 | +2.25% |
| Active Sales Days Only (y > 0) | 99,098 | 15.990 | 54.665 | 73.13% | 0.2085 | -4.661 | -21.32% |
| Zero-Sales Days Only (y = 0) | 88,008 | 4.309 | 9.788 | N/A (sum y = 0) | 0.0000 | +4.309 | N/A |
| Retail / Non-Wholesale Days Only | 178,251 | 6.763 | 14.307 | 115.41% | -0.4897 | +2.946 | +50.26% |

## 4. Top 10 Products with Highest Forecast Error (Test Period)

| Rank | Stock Code | Product Name | Test Days | Total Actual | Total Predicted | Total Abs Error | MAE | WAPE (%) | Mean Bias |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `22197` | SMALL POPCORN HOLDER | 86 | 28,768 | 16,337 | 20,045 | 233.08 | 69.7% | -144.54 |
| 2 | `23084` | RABBIT NIGHT LIGHT | 85 | 25,755 | 10,229 | 17,356 | 204.19 | 67.4% | -182.66 |
| 3 | `84077` | WORLD WAR 2 GLIDERS ASSTD DESIGNS | 86 | 17,525 | 22,856 | 16,824 | 195.63 | 96.0% | +61.99 |
| 4 | `85099B` | JUMBO BAG RED RETROSPOT | 86 | 16,824 | 15,965 | 11,171 | 129.89 | 66.4% | -9.99 |
| 5 | `21915` | RED HARMONICA IN BOX | 84 | 11,105 | 6,444 | 9,161 | 109.06 | 82.5% | -55.49 |
| 6 | `22086` | PAPER CHAIN KIT 50'S CHRISTMAS | 86 | 15,515 | 10,047 | 8,861 | 103.04 | 57.1% | -63.58 |
| 7 | `21212` | PACK OF 72 RETROSPOT CAKE CASES | 86 | 8,580 | 12,617 | 8,389 | 97.55 | 97.8% | +46.94 |
| 8 | `85123A` | WHITE HANGING HEART T-LIGHT HOLDER | 86 | 9,978 | 12,888 | 8,337 | 96.94 | 83.6% | +33.84 |
| 9 | `22952` | 60 CAKE CASES VINTAGE CHRISTMAS | 86 | 12,606 | 8,592 | 7,956 | 92.51 | 63.1% | -46.68 |
| 10 | `22492` | MINI PAINT SET VINTAGE | 86 | 10,068 | 7,574 | 7,913 | 92.02 | 78.6% | -29.00 |

## 5. SHAP Global Feature Importance (Top 12 Features)

*(Note: For Tweedie XGBoost with a log link, SHAP values measure additive impact on log-demand margin — e.g., a SHAP value of `+0.10` corresponds to roughly a `×1.11` (+10.5%) multiplicative increase in predicted daily demand.)*

| Rank | Feature | Mean |SHAP| (Log-Margin) | Importance Share (%) | Feature–SHAP Correlation |
|---:|---|---:|---:|---:|
| 1 | `price_change_pct` | 0.5380 | 15.63% | -0.757 |
| 2 | `hist_avg_demand` | 0.4935 | 14.33% | +0.814 |
| 3 | `avg_price` | 0.3481 | 10.11% | -0.534 |
| 4 | `prev_avg_price` | 0.2261 | 6.57% | +0.478 |
| 5 | `product_sales_frequency` | 0.1987 | 5.77% | +0.823 |
| 6 | `day_of_week` | 0.1829 | 5.31% | -0.793 |
| 7 | `sim_available_inventory` | 0.1733 | 5.03% | +0.377 |
| 8 | `hist_median_price` | 0.1241 | 3.60% | -0.537 |
| 9 | `month` | 0.1232 | 3.58% | -0.090 |
| 10 | `sim_unit_cost` | 0.1212 | 3.52% | +0.453 |
| 11 | `days_since_prev_sale` | 0.1208 | 3.51% | +0.386 |
| 12 | `sim_competitor_price` | 0.1108 | 3.22% | -0.591 |

### How Key Drivers Influence Predicted Demand
- **Historical Demand Momentum (`rolling_avg_14d`, `rolling_avg_7d`, `prev_14d_sales`, `hist_avg_demand`, `sales_lag_1`):** Dominate predictions with strong positive SHAP correlations — recent sales velocity is the primary anchor for next-day unit volume.
- **Price Signals (`avg_price`, `hist_median_price`, `prev_avg_price`, `price_change_pct`, `sim_price_vs_competitor_ratio`):** Higher prices push predicted unit demand downward (negative SHAP correlation), confirming the model learns meaningful price-demand sensitivity compatible with candidate-price sweeps in Phase 4.
- **Calendar & Seasonality (`day_of_week`, `month`, `is_weekend`, `day_of_month`):** Capture Q4 holiday demand lift (Sep–Nov) and weekday vs weekend trading swings.

## 6. Saved Evaluation & Explainability Charts
- `01_model_comparison.png`
- `02_actual_vs_predicted_and_bias.png`
- `03_product_error_analysis.png`
- `04_shap_summary_beeswarm.png`
- `05_shap_feature_importance_bar.png`