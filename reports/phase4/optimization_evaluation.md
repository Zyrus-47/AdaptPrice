# AdaptPrice — Phase 4: Dynamic Pricing & Profit Optimisation Evaluation

> **Important Disclaimer:** DISCLAIMER: Expected profit, unit cost, inventory, and competitor prices in AdaptPrice are scenario simulations based on configurable assumptions in config.py, not realised business accounting figures. Historical price-demand relationships learned by the demand model are observational, not causal.

## 1. How the Pricing Optimisation Engine Works

`src/pricing_optimizer.py` reuses the saved Phase 3 XGBoost Tweedie demand model (`models/best_demand_model.joblib`) and preprocessing pipeline (`models/demand_preprocessor.joblib`) **without retraining**.

For any selected product (`stock_code`), the engine executes 7 deterministic steps:
1. **Retrieve strictly past reference snapshot:** Loads the product's latest feature snapshot aligned to the Phase 3 causal panel scale (using `hist_median_price` as the default reference price — never future data).
2. **Load simulated business inputs:** Reads `sim_unit_cost` and `sim_available_inventory` (or explicit scenario overrides in `src/pricing_simulator.py`), validating strictly without fabricating missing/invalid numbers.
3. **Build guarded candidate price grid:** Generates `41` evenly spaced prices within `±20%` of the reference price (configurable up to `±30%` hard cap), always including the exact reference price.
4. **Predict demand per candidate price:** Passes all candidates through `src/predict_demand.py`, dynamically updating `avg_price`, `price_change_pct` (anchored to `hist_median_price`), and `sim_price_vs_competitor_ratio`. **OLS elasticity is never multiplied onto predictions again**, avoiding double-counting.
5. **Apply inventory constraint & profit equations:**
   - $\text{Expected Units Sold} = \min(\max(\text{Predicted Demand}, 0), \text{Available Inventory})$
   - $\text{Expected Revenue} = \text{Candidate Price} \times \text{Expected Units Sold}$
   - $\text{Expected Profit} = (\text{Candidate Price} - \text{Unit Cost}) \times \text{Expected Units Sold}$
6. **Select profit-maximising price:** Picks the strictly profitable candidate (`expected_profit > 0`) with maximum expected profit (tie-breaking closest to the reference price). If no candidate achieves positive profit, reports `status = 'no_profitable_price'` honestly.
7. **Apples-to-apples baseline comparison:** Evaluates the current/reference price under the exact same cost, inventory, and demand-multiplier assumptions and safely omits `% uplift` whenever baseline profit is `<= 0`.

## 2. Key Dynamic Pricing Concepts Illustrated

### Why Profit Maximisation Differs from Revenue Maximisation
- Revenue ignores unit cost (`Price × Units`), whereas profit deducts unit cost (`(Price - Cost) × Units`).
- Across our 15 representative products, the **revenue-maximising price differed from the profit-maximising price on 9 SKUs**.
- Optimising for revenue alone yields **£1,872.50** combined expected daily profit across the 15 SKUs, whereas optimising for profit yields **£2,138.86** (an extra **+£266.36/day** in simulated profit simply by respecting unit margins!).
- For example, on `48138` (*Doormat Union Flag*, cost £4.82), revenue peaks at a deeper discount where volume is highest, while profit peaks at a higher price where `(Price - Cost)` stays healthy.

### How Inventory Constraints Affect Recommendations
- Whenever predicted demand exceeds `sim_available_inventory`, extra volume from discounting **cannot be fulfilled** (capped at inventory).
- For example, `37370` (*Retro Coffee Mugs Assorted*) has only `18` units in simulated stock, while predicted demand exceeds `18` units across the entire ±20% range. Because every unit sells out regardless, discounting destroys margin; the optimiser correctly recommends raising price to the **+20% upper guardrail (£1.50)**, lifting simulated profit from £8.97 to £13.47 (+50.2%).
- Similarly, in the `85123A` what-if simulation (`scenario_comparison_85123A.csv`), slashing inventory from `3,146` to `157` units immediately flips the optimal recommendation from **-1.0% (£2.92)** to **+20.0% (£3.54)**.

### How the Price Guardrail Prevents Extreme Extrapolation
- Tree-based ML models cannot reliably extrapolate to prices far outside historical observations (e.g., £50 for a £3 candle holder). Restricting searches to `±20%` by default (hard-capped at `±30%` in `config.py`) keeps every recommendation grounded in realistic catalog price territory and protects brand perception.

## 3. Optimisation Results Across 15 Representative Products

*Portfolio summary (simulated):* Current Expected Profit = **£1,139.88/day** → Recommended Expected Profit = **£2,138.86/day** *(inventory-constrained at recommended price: 1 SKUs)*.

| SKU | Product Name | Elasticity Tier | Ref Price (£) | Rec Price (£) | Δ Price | Sim Cost (£) | Sim Inv | Cur Units | Rec Units | Cur Profit (£) | Rec Profit (£) | Profit Uplift (£) | Uplift (%) | Rev-Max Price (£) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `85123A` | WHITE HANGING HEART T-LIGHT  | -1.86 | £2.95 | £2.92 | -1.0% | £1.83 | 3146 | 150.0 | 250.3 | £168.22 | £273.35 | +105.13 | +62.5% | £2.86 |
| `22423` | REGENCY CAKESTAND 3 TIER | -1.14 | £13.66 | £13.53 | -1.0% | £8.02 | 1282 | 49.5 | 80.5 | £279.10 | £443.29 | +164.19 | +58.8% | £11.34 |
| `85099B` | JUMBO BAG RED RETROSPOT | -0.77 | £2.17 | £2.14 | -1.0% | £1.31 | 935 | 156.8 | 240.5 | £134.25 | £200.72 | +66.47 | +49.5% | £1.95 |
| `22086` | PAPER CHAIN KIT 50'S CHRISTM | -2.97 | £3.18 | £2.92 | -8.0% | £2.00 | 3880 | 85.8 | 180.2 | £101.09 | £166.51 | +65.42 | +64.7% | £2.86 |
| `23084` | RABBIT NIGHT LIGHT | -5.35 | £2.37 | £2.85 | +20.0% | £1.68 | 14517 | 164.0 | 150.9 | £113.69 | £176.22 | +62.52 | +55.0% | £1.92 |
| `48138` | DOORMAT UNION FLAG | -2.77 | £7.86 | £6.52 | -17.0% | £4.82 | 129 | 12.9 | 75.6 | £39.15 | £129.03 | +89.88 | +229.6% | £6.44 |
| `84347` | ROTATING SILVER ANGELS T-LIG | -2.17 | £2.96 | £2.90 | -2.0% | £1.57 | 1470 | 90.5 | 203.6 | £125.88 | £271.22 | +145.33 | +115.5% | £2.90 |
| `22112` | CHOCOLATE HOT WATER BOTTLE | -1.38 | £4.95 | £4.85 | -2.0% | £2.89 | 1366 | 49.2 | 91.1 | £101.39 | £178.70 | +77.31 | +76.2% | £4.75 |
| `22501` | PICNIC BASKET WICKER LARGE | -0.94 | £9.95 | £9.55 | -4.0% | £5.02 | 15 | 2.1 | 11.3 | £10.29 | £51.22 | +40.93 | +397.7% | £8.36 |
| `71459` | HANGING JAM JAR T-LIGHT HOLD | -0.80 | £0.85 | £0.82 | -3.0% | £0.51 | 650 | 40.4 | 188.1 | £13.82 | £59.49 | +45.66 | +330.3% | £0.82 |
| `37370` | RETRO COFFEE MUGS ASSORTED | -0.50 | £1.25 | £1.50 | +20.0% | £0.75 | 18 | 18.0 | 18.0 | £8.97 | £13.47 | +4.50 | +50.2% | £1.50 |
| `22507` | MEMO BOARD RETROSPOT DESIGN | -0.96 | £4.95 | £4.80 | -3.0% | £3.11 | 127 | 11.6 | 44.4 | £21.28 | £74.86 | +53.59 | +251.8% | £4.11 |
| `21218` | RED SPOTTY BISCUIT TIN | -0.94 | £3.75 | £3.64 | -3.0% | £2.49 | 111 | 12.7 | 48.3 | £16.05 | £55.46 | +39.41 | +245.6% | £3.64 |
| `21584` | RETROSPOT SMALL TUBE MATCHES | insufficient | £1.65 | £1.58 | -4.0% | £0.88 | 36 | 4.6 | 31.5 | £3.53 | £22.27 | +18.73 | +530.2% | £1.58 |
| `22045` | SPACEBOY GIFT WRAP | insufficient | £0.42 | £0.41 | -3.0% | £0.26 | 449 | 19.4 | 153.0 | £3.16 | £23.06 | +19.90 | +629.5% | £0.41 |

## 4. What-If Scenario Sensitivity (`85123A` — White Hanging Heart T-Light Holder)

| Scenario | Sim Cost (£) | Sim Inv | Demand Mult | Ref Price (£) | Rec Price (£) | Δ Price | Cur Profit (£) | Rec Profit (£) | Uplift (£) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Case (Simulated Defaults) | £1.83 | 3146 | 1.00x | £2.95 | £2.92 | -1.0% | £168.22 | £273.35 | +105.13 |
| Low Inventory Crunch (5% Stock) | £1.83 | 157 | 1.00x | £2.95 | £3.54 | +20.0% | £163.23 | £247.35 | +84.13 |
| Supplier Cost Inflation (+20% Cost) | £2.19 | 3146 | 1.00x | £2.95 | £3.54 | +20.0% | £144.88 | £256.17 | +111.29 |
| Demand Surge (1.30x Multiplier) | £1.83 | 3146 | 1.30x | £2.95 | £2.92 | -1.0% | £218.69 | £355.35 | +136.67 |
| Demand Slump (0.70x Multiplier) | £1.83 | 3146 | 0.70x | £2.95 | £2.92 | -1.0% | £117.76 | £191.34 | +73.59 |

## 5. Limitations & Scientific Caveats

1. **Piecewise-constant tree step thresholds:** XGBoost predicts demand using axis-aligned decision trees. Because historical prices slightly below a product's median (`price_change_pct < 0%`) often coincided with promotional/bulk-discount orders, crossing `0%` can create a sharp step jump in predicted demand — causing the optimiser to favour a tiny `-1%` to `-4%` discount right below `hist_median_price` with seemingly large simulated percentage uplifts. Treat large simulated `% uplift` values cautiously; real-world deployment should validate with controlled A/B price experiments or smooth parametric/hierarchical elasticity models.
2. **Observational vs. causal demand:** Historical price-demand variation in UCI Online Retail II is observational (confounded by wholesale quantity discounts and seasonality), not from randomized price experiments.
3. **Simulated unit cost, inventory & competitor prices:** All profit figures depend directly on the configurable margin/inventory assumptions in `config.py` and do **not** represent actual realised business accounting profit.
4. **Single-product independent optimisation:** The engine optimises each SKU independently and does not model cross-product cannibalisation or halo effects (e.g., discounting Red Jumbo Bag shifting buyers away from Pink Polkadot Jumbo Bag).

## 6. Generated Charts & Output Files
- `price_optimization_results.csv` — Portfolio optimisation results across 15 representative products
- `sample_pricing_curves.csv` — Reusable price/demand/revenue/profit curves for Phase 5 UI
- `scenario_comparison_85123A.csv` — Scenario sensitivity table
- `01_pricing_curves_showcase.png` — Demand, revenue, and profit curves for 3 contrasting products
- `02_portfolio_profit_and_price_shifts.png` — Current vs recommended profit and guardrail price shifts
- `03_profit_vs_revenue_and_scenarios.png` — Profit-max vs revenue-max divergence & scenario shocks