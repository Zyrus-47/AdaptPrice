"""AdaptPrice Phase 1: Reproducible Data Cleaning Pipeline.

Loads both worksheets of the raw UCI Online Retail II Excel workbook,
applies a documented step-by-step cleaning pipeline without modifying
the source file, and writes:
  - Data/processed/cleaned_retail_data.csv
  - Data/processed/cleaning_summary.csv

Usage:
    python src/data_cleaning.py
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd


# ---------------------------------------------------------------------------
# Project paths (resolved relative to repository root so execution is portable)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "Data" / "online_retail_II.xlsx"
PROCESSED_DIR = PROJECT_ROOT / "Data" / "processed"
CLEANED_DATA_PATH = PROCESSED_DIR / "cleaned_retail_data.csv"
CLEANING_SUMMARY_PATH = PROCESSED_DIR / "cleaning_summary.csv"

# Non-merchandise operational, shipping, fee, accounting, and test stock codes
# discovered during raw data inspection. Excluding these prevents shipping fees
# and manual accounting entries from distorting product-level pricing analysis.
NON_PRODUCT_STOCK_CODES = {
    "POST",          # Postage
    "DOT",           # Dotcom Postage
    "C2",            # Carriage
    "23444",         # Next Day Carriage (shipping fee)
    "M",             # Manual accounting/price entry
    "ADJUST",        # Staff accounting adjustment
    "ADJUST2",       # Staff accounting adjustment
    "BANK CHARGES",  # Bank fees
    "AMAZONFEE",     # Amazon marketplace fee
    "B",             # Adjust bad debt
    "D",             # Discount line item
    "S",             # Samples
    "TEST001",       # Test product
    "TEST002",       # Test product
    "CRUK",          # Charity commission (if present)
}

# Verified erroneous mega-orders that were immediately cancelled in full within
# minutes of entry (confirmed by matching cancellation credit notes in the raw
# dataset):
#   - 581483: Qty 80,995 (£168,469.60) -> reversed 12 min later by C581484
#   - 541431: Qty 74,215 (£77,183.60)  -> reversed 16 min later by C541433
#   - 556444: Qty 60 x £649.50 (£38,970.00) -> reversed 3 min later by C556445
#     and re-invoiced at 556446 as Qty 1 x £649.50.
IMMEDIATELY_CANCELLED_ERROR_INVOICES = {"581483", "541431", "556444"}

# Raw-to-standard column mapping (snake_case for consistent downstream code)
COLUMN_RENAME_MAP = {
    "Invoice": "invoice_no",
    "StockCode": "stock_code",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_date",
    "Price": "unit_price",
    "Customer ID": "customer_id",
    "Country": "country",
}


def load_raw_dataset(excel_path: Path = RAW_DATA_PATH) -> tuple[pd.DataFrame, dict[str, int]]:
    """Read and concatenate all worksheets from the Online Retail II Excel file.

    Never modifies the original Excel file.

    Returns:
        combined_df: Concatenated raw DataFrame containing all worksheets.
        sheet_counts: Mapping of worksheet name -> raw row count.
    """
    if not excel_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {excel_path}")

    excel_file = pd.ExcelFile(excel_path, engine="openpyxl")
    sheet_frames: list[pd.DataFrame] = []
    sheet_counts: dict[str, int] = {}

    for sheet_name in excel_file.sheet_names:
        sheet_df = pd.read_excel(excel_path, sheet_name=sheet_name, engine="openpyxl")
        sheet_counts[sheet_name] = len(sheet_df)
        sheet_frames.append(sheet_df)

    combined_df = pd.concat(sheet_frames, ignore_index=True)
    return combined_df, sheet_counts


def clean_retail_data(
    raw_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute the step-by-step data cleaning pipeline.

    Tracks the exact row count before/after each step and logs the reason for
    any removed rows so every transformation is auditable.

    Returns:
        cleaned_df: Cleaned DataFrame ready for EDA and downstream modeling.
        summary_df: Step-by-step cleaning audit table.
    """
    df = raw_df.copy()
    initial_rows = len(df)
    summary_records: list[dict[str, object]] = []

    def record_step(step_number: int, step_name: str, before_count: int, after_count: int, reason: str) -> None:
        removed = before_count - after_count
        pct_of_raw = round((removed / initial_rows) * 100, 4) if initial_rows else 0.0
        summary_records.append(
            {
                "step_number": step_number,
                "step_name": step_name,
                "rows_before": before_count,
                "rows_removed": removed,
                "rows_after": after_count,
                "pct_removed_of_raw": pct_of_raw,
                "reason": reason,
            }
        )

    # Record initial raw state
    record_step(
        step_number=0,
        step_name="Raw dataset loaded (both worksheets combined)",
        before_count=initial_rows,
        after_count=initial_rows,
        reason="Combined Year 2009-2010 and Year 2010-2011 worksheets.",
    )

    # ------------------------------------------------------------------
    # Step 1: Standardise column names (before deduplication uses raw values)
    # ------------------------------------------------------------------
    df = df.rename(columns=COLUMN_RENAME_MAP)

    # ------------------------------------------------------------------
    # Step 2: Remove exact duplicate transactions
    # Note: The two worksheets overlap across 2010-12-01 to 2010-12-09,
    # producing 22,202 cross-sheet duplicates plus 12,133 within-sheet duplicates.
    # ------------------------------------------------------------------
    before = len(df)
    df = df.drop_duplicates(keep="first").copy()
    record_step(
        step_number=1,
        step_name="Remove exact duplicate rows",
        before_count=before,
        after_count=len(df),
        reason=(
            "Dropped identical transaction records (includes 22,202 cross-sheet "
            "overlap rows from Dec 1-9, 2010 and within-sheet duplicates)."
        ),
    )

    # Normalise core string & datetime types cleanly for accurate filtering
    df["invoice_no"] = df["invoice_no"].astype(str).str.strip()
    df["stock_code"] = df["stock_code"].astype(str).str.strip().str.upper()
    df["country"] = df["country"].astype(str).str.strip()
    df["invoice_date"] = pd.to_datetime(df["invoice_date"], errors="coerce")

    # ------------------------------------------------------------------
    # Step 3: Remove rows with invalid/unparseable InvoiceDate (safeguard)
    # ------------------------------------------------------------------
    before = len(df)
    df = df[df["invoice_date"].notna()].copy()
    record_step(
        step_number=2,
        step_name="Remove invalid InvoiceDate values",
        before_count=before,
        after_count=len(df),
        reason="Ensures every transaction has a valid datetime timestamp.",
    )

    # ------------------------------------------------------------------
    # Step 4: Exclude cancelled invoices (Invoice numbers beginning with 'C')
    # ------------------------------------------------------------------
    before = len(df)
    is_cancelled = df["invoice_no"].str.upper().str.startswith("C")
    df = df[~is_cancelled].copy()
    record_step(
        step_number=3,
        step_name="Exclude cancelled invoices ('C' prefix)",
        before_count=before,
        after_count=len(df),
        reason="Cancelled credit-note invoices do not represent completed sales.",
    )

    # ------------------------------------------------------------------
    # Step 5: Remove invalid, zero, or negative quantities
    # ------------------------------------------------------------------
    before = len(df)
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    df = df[df["quantity"].notna() & (df["quantity"] > 0)].copy()
    df["quantity"] = df["quantity"].astype(int)
    record_step(
        step_number=4,
        step_name="Remove invalid or non-positive quantities (quantity <= 0)",
        before_count=before,
        after_count=len(df),
        reason=(
            "Removes remaining non-cancelled negative inventory adjustments, "
            "damaged stock write-offs, and any zero/missing quantities."
        ),
    )

    # ------------------------------------------------------------------
    # Step 6: Remove invalid, zero, or negative unit prices
    # ------------------------------------------------------------------
    before = len(df)
    df["unit_price"] = pd.to_numeric(df["unit_price"], errors="coerce")
    df = df[df["unit_price"].notna() & (df["unit_price"] > 0)].copy()
    record_step(
        step_number=5,
        step_name="Remove invalid or non-positive unit prices (unit_price <= 0)",
        before_count=before,
        after_count=len(df),
        reason=(
            "Removes zero-priced stock checks/freebies and negative bad-debt "
            "accounting adjustments."
        ),
    )

    # ------------------------------------------------------------------
    # Step 7: Exclude non-product / operational / accounting line items
    # (Postage, Carriage, Manual entries, Bank charges, Bad debt, Test SKUs)
    # ------------------------------------------------------------------
    before = len(df)
    is_non_product = (
        df["stock_code"].isin(NON_PRODUCT_STOCK_CODES)
        | df["invoice_no"].str.upper().str.startswith("A")
    )
    df = df[~is_non_product].copy()
    record_step(
        step_number=6,
        step_name="Exclude non-product operational & accounting codes",
        before_count=before,
        after_count=len(df),
        reason=(
            "Removed postage (POST, DOT, C2, 23444), manual entries (M), "
            "accounting/bad-debt adjustments (ADJUST, ADJUST2, B, 'A' invoices), "
            "bank/Amazon fees, discounts, samples, and test products (TEST001/TEST002)."
        ),
    )

    # ------------------------------------------------------------------
    # Step 8: Handle missing product descriptions
    # Clean whitespace; if any missing descriptions remain, attempt imputation
    # from the most common valid description for the same stock_code, then drop
    # any still-unresolvable rows.
    # ------------------------------------------------------------------
    before = len(df)
    df["description"] = (
        df["description"]
        .where(df["description"].notna(), None)
        .map(lambda val: " ".join(str(val).split()) if val is not None else None)
    )
    df.loc[df["description"] == "", "description"] = None

    missing_desc_mask = df["description"].isna()
    if missing_desc_mask.any():
        # Build mode description map per stock_code using valid rows only
        desc_mode = (
            df.loc[~missing_desc_mask]
            .groupby("stock_code")["description"]
            .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else None)
        )
        df.loc[missing_desc_mask, "description"] = df.loc[
            missing_desc_mask, "stock_code"
        ].map(desc_mode)

    df = df[df["description"].notna()].copy()
    record_step(
        step_number=7,
        step_name="Handle missing or blank product descriptions",
        before_count=before,
        after_count=len(df),
        reason=(
            "Standardised description whitespace, imputed via stock_code mode "
            "if needed, and dropped any unresolvable rows (all 4,382 raw missing "
            "descriptions were already eliminated by earlier quantity/price filters)."
        ),
    )

    # ------------------------------------------------------------------
    # Step 9: Outlier handling (targeted removal of verified immediately-
    # cancelled data-entry errors; preserve legitimate wholesale orders!)
    # ------------------------------------------------------------------
    before = len(df)
    is_verified_error = df["invoice_no"].isin(IMMEDIATELY_CANCELLED_ERROR_INVOICES)
    df = df[~is_verified_error].copy()
    record_step(
        step_number=8,
        step_name="Remove verified immediately-cancelled erroneous mega-orders",
        before_count=before,
        after_count=len(df),
        reason=(
            "Removed 3 confirmed data-entry errors reversed within minutes by "
            "matching cancellations (invoices 581483, 541431, 556444). All "
            "legitimate high-value wholesale and high-ticket orders are preserved "
            "and flagged with IQR outlier indicators."
        ),
    )

    # ------------------------------------------------------------------
    # Step 10: Handle Customer ID & add derived pricing/audit columns
    # Retain missing Customer IDs (~22.6% of valid sales) so guest checkouts
    # are not lost from product-level demand analysis. Never fabricate IDs.
    # ------------------------------------------------------------------
    df["customer_id"] = pd.to_numeric(df["customer_id"], errors="coerce").astype("Int64")
    df["has_customer_id"] = df["customer_id"].notna()

    # Compute line-item revenue (Quantity * Unit Price)
    df["revenue"] = (df["quantity"] * df["unit_price"]).round(4)

    # Flag statistical outliers using Tukey's 1.5 * IQR rule WITHOUT deleting
    # legitimate wholesale bulk purchases or high-ticket items.
    qty_q1, qty_q3 = df["quantity"].quantile([0.25, 0.75])
    qty_iqr_upper = qty_q3 + 1.5 * (qty_q3 - qty_q1)
    df["is_qty_outlier_iqr"] = df["quantity"] > qty_iqr_upper

    price_q1, price_q3 = df["unit_price"].quantile([0.25, 0.75])
    price_iqr_upper = price_q3 + 1.5 * (price_q3 - price_q1)
    df["is_price_outlier_iqr"] = df["unit_price"] > price_iqr_upper

    # Sort chronologically for clean, deterministic output
    df = df.sort_values(["invoice_date", "invoice_no", "stock_code"]).reset_index(drop=True)

    # Order columns cleanly
    final_columns = [
        "invoice_no",
        "stock_code",
        "description",
        "quantity",
        "invoice_date",
        "unit_price",
        "revenue",
        "customer_id",
        "has_customer_id",
        "country",
        "is_qty_outlier_iqr",
        "is_price_outlier_iqr",
    ]
    df = df[final_columns]

    # Append final retained summary row
    total_removed = initial_rows - len(df)
    summary_records.append(
        {
            "step_number": 9,
            "step_name": "Final cleaned dataset retained",
            "rows_before": initial_rows,
            "rows_removed": total_removed,
            "rows_after": len(df),
            "pct_removed_of_raw": round((total_removed / initial_rows) * 100, 4) if initial_rows else 0.0,
            "reason": (
                f"Retained {len(df):,} valid product sales "
                f"({(len(df) / initial_rows) * 100:.2f}% of raw rows); "
                f"guest orders (missing customer_id) retained and flagged."
            ),
        }
    )

    summary_df = pd.DataFrame(summary_records)
    return df, summary_df


def run_cleaning_pipeline(
    raw_path: Path = RAW_DATA_PATH,
    cleaned_output_path: Path = CLEANED_DATA_PATH,
    summary_output_path: Path = CLEANING_SUMMARY_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full Phase 1 cleaning pipeline and save processed CSV outputs."""
    print(f"[AdaptPrice] Loading raw Excel workbook: {raw_path}")
    raw_df, sheet_counts = load_raw_dataset(raw_path)
    for sheet_name, count in sheet_counts.items():
        print(f"  - Worksheet '{sheet_name}': {count:,} rows")
    print(f"  - Combined raw rows: {len(raw_df):,}")

    print("\n[AdaptPrice] Running data cleaning pipeline...")
    cleaned_df, summary_df = clean_retail_data(raw_df)

    # Save outputs cleanly
    cleaned_output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_output_path.parent.mkdir(parents=True, exist_ok=True)

    cleaned_df.to_csv(cleaned_output_path, index=False)
    summary_df.to_csv(summary_output_path, index=False)

    print("\n[AdaptPrice] Cleaning Summary:")
    print(
        summary_df[
            ["step_number", "step_name", "rows_before", "rows_removed", "rows_after", "pct_removed_of_raw"]
        ].to_string(index=False)
    )
    print(f"\n[AdaptPrice] Saved cleaned dataset -> {cleaned_output_path} ({len(cleaned_df):,} rows)")
    print(f"[AdaptPrice] Saved cleaning summary -> {summary_output_path}")

    return cleaned_df, summary_df


if __name__ == "__main__":
    run_cleaning_pipeline()
