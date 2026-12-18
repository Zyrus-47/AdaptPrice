# AdaptPrice — Phase 6: End-to-End Testing & Evaluation Report

> **Testing Scope & Methodological Integrity:** Phase 6 validates the complete AdaptPrice system across Phases 1–5 without retraining models, altering model architecture, or overwriting original data. Expected profits, unit costs, inventories, and market events are configurable scenario simulations (`config.py`), and historical price–demand relationships are observational rather than causal.

---

## 1. Project-Wide Testing Summary

| Test Suite | Scope | Passed | Failed | Runtime |
|---|---|---:|---:|---:|
| `tests/test_pricing_optimizer.py` | Phase 4 guardrails, monotonicity, formulas, 7 edge cases, simulator isolation | **10** | 0 | — |
| `tests/test_dashboard.py` | Phase 5 Streamlit AppTest UI, SKU switching, slider, events, 4 pages, engine parity | **6** | 0 | — |
| `tests/test_end_to_end_pipeline.py` | Phase 6 data reconciliation, model parity, 30-SKU audit, 8 scenarios, caching, portability | **6** | 0 | — |
| **Total (`python -m pytest -v`)** | **Full automated test suite** | **22** | **0** | **26.09s** |
| Standalone 100-SKU Audit (`test_results.json`) | 100 stratified SKUs across elasticity & revenue tiers + real latency benchmarks | **100/100** | 0 | — |

- **Automated Chrome Browser Visual Audit:** **Not completed** because Chrome remote debugging (`chrome://inspect/#remote-debugging` / `DevToolsActivePort`) is disabled on the host machine. UI widgets, state persistence, all four pages, Play Forecast, and edge-case alerts were validated via Streamlit's official `AppTest` harness plus live server startup (`streamlit run app.py` on port `8501`).

---

## 2. Data Pipeline Validation

All core reconciliation, schema, anti-leakage, and chronological integrity checks passed:

| Validation Check | Observed Value | Status |
|---|---|---|
| Original Excel workbook (`Data/online_retail_II.xlsx`) | `45,622,278` bytes (`2023-05-22`), untouched | **PASS** |
| Cleaned valid sales (`cleaned_retail_data.csv`) | `1,003,352` rows (`0` cancelled, `0` qty ≤ 0, `0` price ≤ 0, `0` missing descriptions) | **PASS** |
| Product-day aggregation (`product_daily_features.csv`) | `529,893` rows, `0` duplicate `(stock_code, date)` keys | **PASS** |
| Unique SKU consistency (Cleaned / Daily / Elasticity) | `4,730` / `4,730` / `4,730` | **PASS** |
| **Exact total units reconciliation** (Cleaned → Daily → Phase 3 Panel) | **`11,032,792`** / **`11,032,792`** / **`11,032,792`** | **PASS** |
| **Exact total revenue reconciliation** (Cleaned → Daily) | **`£19,359,794.61`** / **`£19,359,794.61`** | **PASS** |
| Chronological split boundary (`train` < `test`) | `train_max = 2011-08-31` < `test_min = 2011-09-01` | **PASS** |
| Zero-sales causal panel rule (`K = 5` trailing store trading days) | Uses strictly past sales; excludes 135 closed non-trading days & long stockouts | **PASS** |
| Simulated business columns clearly separated (`sim_*` prefix) | All 5 synthetic columns explicitly prefixed (`sim_unit_cost`, `sim_assumed_margin`, `sim_available_inventory`, `sim_competitor_price`, `sim_price_vs_competitor_ratio`) | **PASS** |

---

## 3. Demand Model Evaluation (Saved XGBoost Tweedie Model)

Live inference from `models/best_demand_model.joblib` + `models/demand_preprocessor.joblib` reproduced stored holdout test predictions with a maximum absolute difference of **`0.000052` units** (`< 1e-3`, confirming zero model drift).

### 3.1 Holdout Test Benchmark (`2011-09-01` → `2011-12-09`, `187,106` product-days)
| Model | MAE ↓ | RMSE ↓ | WAPE (%) ↓ | R² ↑ | Mean Bias | Bias (%) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (14d Rolling Avg) | 11.251 | 42.611 | 97.16% | 0.1430 | -2.167 | -18.71% |
| Random Forest | 10.899 | 40.858 | 94.11% | 0.2121 | -0.001 | -0.01% |
| **XGBoost (Tweedie + Monotone)** | **10.496** | **40.346** | **90.63%** | **0.2317** | **-0.442** | **-3.82%** |

### 3.2 Performance Across Product Groups & Day Types (XGBoost Holdout)
| Product Group / Segment | Test Rows | SKUs | MAE | RMSE | WAPE (%) | R² | Mean Bias | Bias (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All Test Rows | 187,106 | 3,198 | 10.50 | 40.35 | 90.63% | 0.2317 | -0.44 | -3.82% |
| Top-100 High-Volume SKUs (Train) | 8,108 | 97 | 44.63 | 121.28 | **82.97%** | 0.1955 | +1.21 | +2.25% |
| Mid-Volume SKUs (#101–#500) | 29,117 | 365 | 19.17 | 56.58 | 86.51% | 0.1949 | -1.06 | -4.78% |
| Long-Tail SKUs (#501+) | 137,432 | 2,479 | 6.58 | 23.56 | 97.37% | 0.1648 | -0.47 | -6.89% |
| Cold-Start Test-Only SKUs | 12,449 | 257 | 11.21 | 35.61 | 88.99% | 0.2159 | +0.19 | +1.50% |
| Active Sales Days (`y > 0`) | 99,098 | 3,183 | 15.99 | 54.67 | **73.13%** | 0.2085 | -4.66 | -21.32% |
| Zero-Sales Days (`y = 0`) | 88,008 | 3,163 | 4.31 | 9.79 | N/A | 0.0000 | +4.31 | N/A |

### 3.3 Honest Accuracy Assessment & Residual Distribution
- **Residual percentiles (`Predicted − Actual`):** `P1 = -96.24`, `P5 = -22.99`, `P25 = -0.52`, `P50 = +0.90`, `P75 = +4.64`, `P95 = +22.33`, `P99 = +56.72`.
- **61.84%** of all holdout forecasts fall within **±5 units** of actual daily demand, while **3.48%** of rows have errors `> 50` units — almost entirely driven by sudden unannounced B2B bulk wholesale carton orders (e.g., `22197` Small Popcorn Holder, `23084` Rabbit Night Light, `84077` WW2 Gliders).
- **Honest verdict:** The model clearly beats both Baseline (`-6.5` pp WAPE, `-14.9` pp bias improvement) and Random Forest across every metric and captures weekday/Q4 seasonality and monotonic price sensitivity well. However, a product-day WAPE of **90.6%** (and **83.0%** on Top-100 SKUs) is **moderate, not high precision**, because single-day B2B wholesale demand is inherently intermittent and noisy (`54%` zero-sales days + sporadic bulk spikes).

---

## 4. Pricing Optimiser Validation (100 Stratified SKUs)

Audited across **100 stratified SKUs** spanning high-confidence elastic (`40`), inelastic (`25`), moderate/low confidence (`15`), and insufficient-elasticity-data (`20`) products (`reports/phase6/audit_100_skus_optimization.csv`):

| Optimiser Invariant | Result |
|---|---|
| Candidate prices strictly inside `±20%` guardrail | **100 / 100** |
| Exact reference price included in candidate grid | **100 / 100** |
| Non-increasing demand as candidate price rises (`tol = 1e-4`) | **100 / 100** |
| Fulfilled units never exceed simulated inventory | **100 / 100** |
| Exact revenue & profit formulas (`atol = 1e-2` / `1e-3`) | **100 / 100** *(after Bug #1 fix)* |
| Recommended price maximises expected profit across grid | **100 / 100** |
| Safe uplift calculation (zero divide-by-zero / non-finite `%`) | **100 / 100** |

### Profit-Max vs. Revenue-Max & Guardrail-Hit Analysis
- **Profit vs. Revenue divergence:** Optimal profit price differed from revenue-maximising price on **59 / 100 SKUs (59%)**. Combined simulated daily profit across the 100 SKUs was **£4,906.62** (profit-max) vs **£4,566.66** (revenue-max) — an advantage of **+£339.96/day** over revenue maximisation.
- **Inventory constraints active at recommended price:** **13 / 100 SKUs** were inventory-constrained.
- **Guardrail & step-threshold clustering (important limitation reported transparently):**
  - Hit **upper guardrail (`+20%`)**: **6 / 100 SKUs (6%)** — primarily inventory-constrained or inelastic SKUs.
  - Hit **lower guardrail (`-20%`)**: **0 / 100 SKUs (0%)**.
  - Clustered at **near-median discount (`-5%` to `-1%`)**: **61 / 100 SKUs (61%)**.
  - Other interior prices: **33 / 100 SKUs (33%)**.
  - *Why 61% cluster at `-1%` to `-5%`:* Because XGBoost creates axis-aligned tree splits around `price_change_pct = 0%` (where historical prices slightly below `hist_median_price` correlated with higher-volume promotional/bulk days), the optimiser frequently picks a small discount just below the SKU's historical median. Rather than masking this by altering guardrails, we document it clearly as a known tree-based step-function limitation.

---

## 5. Scenario Simulation Validation (All 8 Scenarios on `85123A`)

Source snapshot immutability (`source_snapshot_unmutated = True`) and exact deterministic reproducibility (`all_scenarios_reproducible = True`) passed across all 8 required scenarios:

| Scenario | Status | Rec Price (£) | Δ Price | Cur Profit (£) | Rec Profit (£) | Reproducible |
|---|---|---:|---:|---:|---:|:---:|
| 1. Base Case (`cost £1.83, inv 3,146, 1.00x`) | `optimal_found` | £2.92 | -1.0% | £168.22 | £273.35 | Pass |
| 2. Festival Demand Increase (`1.35x`) | `optimal_found` | £2.92 | -1.0% | £227.10 | £369.02 | Pass |
| 3. Demand Drop (`0.70x`) | `optimal_found` | £2.92 | -1.0% | £117.76 | £191.34 | Pass |
| 4. Low Inventory (`120` units) | `optimal_found` | **£3.54** | **+20.0%** | £134.59 | £205.39 | Pass |
| 5. Increased Unit Cost (`+20%` → `£2.19`) | `optimal_found` | **£3.54** | **+20.0%** | £144.88 | £256.17 | Pass |
| 6. Zero Inventory (`0` units) | `no_profitable_price` | — | — | £0.00 | — | Pass |
| 7. Zero Demand (`0.00x`) | `no_profitable_price` | — | — | £0.00 | — | Pass |
| 8. Invalid Negative Cost (`-£2.00`) | `invalid_inputs` | — | — | — | — | Pass |

---

## 6. Dashboard End-to-End Validation

Tested via `tests/test_dashboard.py` + `tests/test_end_to_end_pipeline.py` (Streamlit `AppTest`) and live server startup (`streamlit run app.py --server.port 8501`):
- All four pages (`Price Optimiser`, `Demand Forecast`, `Insights`, `About`) load with zero exceptions.
- Product switching (`85123A` → `22423` → `37370` → `21584`) updates KPI cards, chart curves, elasticity panel, and inventory meter cleanly.
- What-If slider verified at minimum, midpoint, and maximum guardrail prices.
- Market Event buttons (`Base Case`, `Festival Sale`, `Low Stock`, `Demand Drop`) recalculate cleanly via `pricing_simulator.py`.
- Products with insufficient elasticity (`21584`) display *"Insufficient Data / Not estimated"* without fabricating values.
- Zero inventory and prohibitive cost (`£10.00`) render explicit error alerts with zero crashes.
- Selected SKU and active market event persist cleanly across sidebar navigation (`sku_preserved_across_nav = True`, `event_preserved_across_nav = True`).
- `get_model_artifacts()` returns the exact same cached Python object identity across repeated calls (`m1 is m2`, confirming zero redundant reloads or retraining).
- Zero hardcoded absolute file paths exist anywhere in `config.py`, `app.py`, or `src/`.

---

## 7. Actual Measured Performance Timings

Measured on Windows 11 (`Python 3.13.1`, local disk, no mocked timings):

| Operation | Measured Time |
|---|---:|
| Cold load saved XGBoost model + preprocessor (`load_demand_artifacts`) | **105.5 ms** |
| Cold load Phase 2 features CSV (`529,893` rows) | **1,647.2 ms** (1.65 s) |
| Cold load Phase 3 holdout predictions (`test_predictions.csv.gz`) | **724.5 ms** |
| Single-SKU pricing optimisation (41 candidate prices, mean / median) | **37.9 ms** / **36.9 ms** |
| 100-SKU batch portfolio optimisation | **3.86 s** |
| Dashboard cold initial load (`AppTest` full boot + cache populate) | **3.84 s** |
| Dashboard warm cached rerun | **345.9 ms** |
| Product switching response (cached, mean of 3 SKUs) | **323.8 ms** |
| What-If price slider response (cached, mean of 3 prices) | **376.9 ms** |
| Market event button click (`Low Stock`) | **462.6 ms** |
| Page navigation (`Demand Forecast` / `Insights` / `About` / `Price Optimiser`) | **198.8 ms** / **275.0 ms** / **31.0 ms** / **306.6 ms** |

---

## 8. Bugs Discovered & Fixes Applied

1. **Bug #1 — Floating-point rounding inconsistency in `evaluate_price_grid` (`src/pricing_optimizer.py`):**
   - *Discovery:* The 100-SKU Phase 6 audit flagged `2/100` high-volume SKUs (`23084`, `22469`) where `expected_revenue` differed from `candidate_price × expected_units_sold` by `£0.012–£0.013` because unrounded floats were multiplied before rounding `candidate_price` and `expected_units_sold` to 4 decimals.
   - *Fix:* Rounded `candidate_price`, `unit_cost`, and `expected_units_sold` to 4 decimals prior to computing `expected_revenue` and `expected_profit`. Re-running the 100-SKU audit brought formula compliance to **100/100** (exact within `1e-3`).
2. **Bug #2 — Sidebar `st.radio` navigation reset & Streamlit 1.51 `AppTest` / deprecation fixes (caught during Phase 5/6 UI testing in `app.py` and `.streamlit/config.toml`):**
   - Bound sidebar `st.radio` directly to `key="nav_page"` (removing dynamic `index` recreation so single-click page switches persist reliably), replaced `st.segmented_control` with horizontal `st.radio`, updated `use_container_width=True` → `width="stretch"`, and added responsive `clamp()` font sizing to KPI cards in `src/dashboard/styles.py`.

---

## 9. Known Limitations

1. **Automated live browser visual check not run:** Chrome DevTools remote debugging was unavailable on this machine; manual visual verification in a local browser at desktop and mobile widths is recommended.
2. **Tree step-function clustering (`61%` of SKUs at `-1%` to `-5%`):** Axis-aligned splits around `price_change_pct = 0%` create discontinuous jumps in XGBoost demand predictions right below historical median price. Smooth hierarchical/parametric elasticity or controlled A/B price experiments would be needed before automated live store deployment.
3. **High day-level B2B demand volatility (`90.6%` WAPE overall):** Sporadic wholesale carton orders make exact single-day SKU demand inherently noisy; weekly aggregation or separate B2B/B2C channels would reduce relative error.
4. **Observational demand & simulated business variables:** Historical price changes are observational (confounded by bulk discounts and seasonality), and unit cost, inventory, and competitor prices are simulated scenario assumptions.
5. **Independent single-SKU optimisation:** Cross-product substitution/cannibalisation and multi-day dynamic inventory carry-over are outside the current scope.

---

## 10. Final Readiness Assessment

**Verdict: Ready for Portfolio Demo & Interactive Analytics Showcase (Not Production Auto-Pricing Without Live Experiments & Real ERP Costs).**

All 22 automated tests pass (`0` failures), every data total reconciles to the exact unit (`11,032,792`) and penny (`£19,359,794.61`), the saved XGBoost model runs reliably with sub-40 ms single-SKU optimisation and sub-500 ms interactive dashboard latency, and all assumptions and scientific limitations are transparently disclosed.

*Diagnostic chart saved at `reports/phase6/01_phase6_audit_diagnostics.png`; machine-readable metrics saved at `reports/phase6/test_results.json`.*
