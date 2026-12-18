# AdaptPrice — Phase 1: Data Cleaning & Exploratory Data Analysis Findings

## 1. Executive Summary
- **Raw records (both worksheets combined):** 1,067,371
- **Final cleaned valid product sales:** 1,003,352 (94.00% retained)
- **Total rows removed:** 64,019 (6.00%)
- **Date coverage:** 2009-12-01 07:45:00 to 2011-12-09 12:50:00
- **Total valid sales revenue:** £19,359,794.61
- **Total units sold:** 11,032,792
- **Unique valid invoices (orders):** 39,513
- **Unique products (standardised `stock_code`):** 4,730
- **Unique registered customers (`customer_id`):** 5,852
- **Guest / unregistered transactions (missing `customer_id`):** 226,838 rows (22.61% of sales, 13.31% of revenue)
- **Countries / markets:** 43 (UK accounts for 85.32% of revenue)

## 2. Step-by-Step Cleaning Audit

| Step | Operation | Rows Before | Rows Removed | Rows After | % of Raw |
|---:|---|---:|---:|---:|---:|
| 0 | Raw dataset loaded (both worksheets combined) | 1,067,371 | 0 | 1,067,371 | 0.00% |
| 1 | Remove exact duplicate rows | 1,067,371 | 34,335 | 1,033,036 | 3.22% |
| 2 | Remove invalid InvoiceDate values | 1,033,036 | 0 | 1,033,036 | 0.00% |
| 3 | Exclude cancelled invoices ('C' prefix) | 1,033,036 | 19,104 | 1,013,932 | 1.79% |
| 4 | Remove invalid or non-positive quantities (quantity <= 0) | 1,013,932 | 3,393 | 1,010,539 | 0.32% |
| 5 | Remove invalid or non-positive unit prices (unit_price <= 0) | 1,010,539 | 2,626 | 1,007,913 | 0.25% |
| 6 | Exclude non-product operational & accounting codes | 1,007,913 | 4,558 | 1,003,355 | 0.43% |
| 7 | Handle missing or blank product descriptions | 1,003,355 | 0 | 1,003,355 | 0.00% |
| 8 | Remove verified immediately-cancelled erroneous mega-orders | 1,003,355 | 3 | 1,003,352 | 0.00% |
| 9 | Final cleaned dataset retained | 1,067,371 | 64,019 | 1,003,352 | 6.00% |

## 3. Top 10 Products by Quantity Sold

| Rank | Stock Code | Product Description | Total Units | Total Revenue (£) | Median Price (£) |
|---:|---|---|---:|---:|---:|
| 1 | `84077` | WORLD WAR 2 GLIDERS ASSTD DESIGNS | 106,139 | £24,445.61 | £0.29 |
| 2 | `85099B` | JUMBO BAG RED RETROSPOT | 97,176 | £182,680.98 | £1.95 |
| 3 | `21212` | PACK OF 72 RETROSPOT CAKE CASES | 94,884 | £51,825.15 | £0.55 |
| 4 | `85123A` | WHITE HANGING HEART T-LIGHT HOLDER | 94,719 | £261,168.73 | £2.95 |
| 5 | `22197` | SMALL POPCORN HOLDER | 88,499 | £79,520.20 | £0.85 |
| 6 | `84879` | ASSORTED COLOUR BIRD ORNAMENT | 80,082 | £129,324.49 | £1.69 |
| 7 | `17003` | BROCADE RING PURSE | 70,369 | £14,766.42 | £0.29 |
| 8 | `21977` | PACK OF 60 PINK PAISLEY CAKE CASES | 56,061 | £28,081.73 | £0.55 |
| 9 | `84991` | 60 TEATIME FAIRY CAKE CASES | 54,028 | £27,041.21 | £0.55 |
| 10 | `15036` | ASSORTED COLOURS SILK FAN | 44,272 | £32,967.03 | £0.83 |

## 4. Top 10 Products by Revenue

| Rank | Stock Code | Product Description | Total Revenue (£) | Total Units | Median Price (£) |
|---:|---|---|---:|---:|---:|
| 1 | `22423` | REGENCY CAKESTAND 3 TIER | £330,590.32 | 26,478 | £12.75 |
| 2 | `85123A` | WHITE HANGING HEART T-LIGHT HOLDER | £261,168.73 | 94,719 | £2.95 |
| 3 | `85099B` | JUMBO BAG RED RETROSPOT | £182,680.98 | 97,176 | £1.95 |
| 4 | `47566` | PARTY BUNTING | £148,318.28 | 28,200 | £4.95 |
| 5 | `84879` | ASSORTED COLOUR BIRD ORNAMENT | £129,324.49 | 80,082 | £1.69 |
| 6 | `22086` | PAPER CHAIN KIT 50'S CHRISTMAS | £117,760.29 | 35,084 | £2.95 |
| 7 | `79321` | CHILLI LIGHTS | £80,540.88 | 15,841 | £4.95 |
| 8 | `22197` | SMALL POPCORN HOLDER | £79,520.20 | 88,499 | £0.85 |
| 9 | `22386` | JUMBO BAG PINK POLKADOT | £76,324.62 | 39,437 | £1.95 |
| 10 | `84347` | ROTATING SILVER ANGELS T-LIGHT HLDR | £71,300.40 | 31,409 | £2.55 |

## 5. Key Distributional & Pricing Insights
- **Product-level median selling price:** Median £2.10, Mean £3.94, IQR £1.25–£4.25, 99th percentile £29.95.
- **Line-item quantity:** Median 4 units, Mean 11.00 units, IQR 1–12, IQR upper flag threshold 28.5 units (53,016 bulk/wholesale rows flagged & preserved).
- **Price–quantity relationship:** Negative monotonic association — transaction-level Spearman r = -0.426 (product-level price vs avg order qty Spearman r = -0.605, log-log slope = -0.55).
- **Dynamic pricing readiness:** 4,253 products (89.9% of SKUs) have at least 2 distinct observed historical prices, and 2,880 active products have 3+ distinct price points with 50+ transactions.
- **Seasonality:** Strong Q4 pre-Christmas surge (Nov 2010 peak: £1,429,752; Nov 2011 peak: £1,451,741). Highest weekday revenue on **Thu**, peak hour at **12:00**, and virtually no Saturday sales (£9,803.05) reflecting B2B/wholesale operating patterns.

## 6. Generated Charts
- `01_cleaning_funnel.png`
- `02_top10_products_quantity_and_revenue.png`
- `03_daily_and_monthly_sales_trends.png`
- `04_country_revenue_distribution.png`
- `05_product_price_distribution.png`
- `06_quantity_distribution.png`
- `07_sales_seasonality.png`
- `08_price_vs_quantity_relationship.png`