"""Demand inference helpers supporting candidate price overrides."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Iterable, Mapping
import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


def _patch_preprocessor_compat(preprocessor: object) -> object:
    steps = getattr(preprocessor, "named_steps", None)
    if isinstance(steps, dict) and "imputer" in steps:
        imp = steps["imputer"]
        if hasattr(imp, "statistics_") and not hasattr(imp, "_fill_dtype"):
            imp._fill_dtype = np.asarray(imp.statistics_).dtype
    return preprocessor


def _transform_with_preprocessor(preprocessor: object, X_df: pd.DataFrame) -> np.ndarray:
    try:
        return np.asarray(preprocessor.transform(X_df), dtype=np.float32)
    except AttributeError:
        steps = getattr(preprocessor, "named_steps", None)
        if isinstance(steps, dict) and "imputer" in steps and hasattr(steps["imputer"], "statistics_"):
            stats = np.asarray(steps["imputer"].statistics_, dtype=np.float64)
            arr = X_df.to_numpy(dtype=np.float64, copy=True)
            nan_rows, nan_cols = np.where(np.isnan(arr))
            arr[nan_rows, nan_cols] = stats[nan_cols]
            return arr.astype(np.float32)
        raise


def load_demand_artifacts(
    model_path: Path = config.BEST_DEMAND_MODEL_PATH,
    preprocessor_path: Path = config.DEMAND_PREPROCESSOR_PATH,
    metadata_path: Path = config.DEMAND_MODEL_METADATA_PATH,
) -> tuple[object, object, dict[str, object]]:
    for p in (model_path, preprocessor_path, metadata_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Required model artifact not found: {p}. "
                "Run `python src/train_demand_model.py` first."
            )
    model = joblib.load(model_path)
    preprocessor = _patch_preprocessor_compat(joblib.load(preprocessor_path))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return model, preprocessor, metadata


def prepare_prediction_features(
    features: pd.DataFrame | pd.Series | Mapping[str, object],
    candidate_price: float | np.ndarray | Iterable[float] | None = None,
    feature_columns: list[str] | None = None,
) -> pd.DataFrame:
    if isinstance(features, pd.DataFrame):
        df = features.copy()
    elif isinstance(features, pd.Series):
        df = features.to_frame().T.copy()
    elif isinstance(features, Mapping):
        df = pd.DataFrame([dict(features)])
    else:
        raise TypeError("`features` must be a pandas DataFrame, Series, or dict/Mapping.")

    cols = list(feature_columns) if feature_columns is not None else list(config.MODEL_FEATURE_COLUMNS)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required prediction feature columns: {missing}")

    if candidate_price is not None:
        if np.isscalar(candidate_price):
            cand = np.full(len(df), float(candidate_price), dtype=float)
        else:
            cand = np.asarray(list(candidate_price), dtype=float)
            if len(cand) != len(df):
                raise ValueError(
                    f"`candidate_price` length ({len(cand)}) must match input rows ({len(df)})."
                )
        if np.any(cand <= 0) or not np.all(np.isfinite(cand)):
            raise ValueError("All `candidate_price` values must be finite and strictly positive.")

        df[config.CANDIDATE_PRICE_COLUMN] = cand

        ref_price = pd.to_numeric(df["hist_median_price"], errors="coerce").to_numpy(dtype=float)
        df["price_change_pct"] = np.where(
            np.isfinite(ref_price) & (ref_price > 0),
            ((cand - ref_price) / ref_price) * 100.0,
            np.nan,
        )

        comp_price = pd.to_numeric(df["sim_competitor_price"], errors="coerce").to_numpy(dtype=float)
        df["sim_price_vs_competitor_ratio"] = np.where(
            np.isfinite(comp_price) & (comp_price > 0),
            cand / comp_price,
            np.nan,
        )

    ordered = df[cols].apply(pd.to_numeric, errors="coerce")
    return ordered


def predict_demand(
    features: pd.DataFrame | pd.Series | Mapping[str, object],
    candidate_price: float | np.ndarray | Iterable[float] | None = None,
    artifacts: tuple[object, object, dict[str, object]] | None = None,
) -> np.ndarray:
    model, preprocessor, metadata = artifacts if artifacts is not None else load_demand_artifacts()
    X_df = prepare_prediction_features(
        features,
        candidate_price=candidate_price,
        feature_columns=metadata["feature_columns"],
    )
    X_proc = _transform_with_preprocessor(preprocessor, X_df)
    preds = np.asarray(model.predict(X_proc), dtype=float)
    return np.clip(preds, 0.0, None)


def predict_demand_curve(
    product_features: pd.Series | Mapping[str, object],
    candidate_prices: Iterable[float],
    artifacts: tuple[object, object, dict[str, object]] | None = None,
) -> pd.DataFrame:
    prices = np.asarray(list(candidate_prices), dtype=float)
    base_row = dict(product_features) if isinstance(product_features, Mapping) else product_features.to_dict()
    grid_df = pd.DataFrame([base_row] * len(prices))
    preds = predict_demand(grid_df, candidate_price=prices, artifacts=artifacts)
    return pd.DataFrame(
        {
            "candidate_price": np.round(prices, 4),
            "predicted_demand": np.round(preds, 4),
            "expected_revenue": np.round(prices * preds, 4),
        }
    )


if __name__ == "__main__":
    model, preprocessor, metadata = load_demand_artifacts()
    print(f"[AdaptPrice Predict] Loaded model: {metadata['selected_model_name']} ({metadata['model_class']})")
    print(f"[AdaptPrice Predict] Expected features: {len(metadata['feature_columns'])}")

    sample_path = config.PHASE3_REPORT_DIR / "test_predictions.csv.gz"
    if sample_path.exists():
        sample_df = pd.read_csv(sample_path, dtype={"stock_code": str})
        cand_rows = sample_df[(sample_df["stock_code"] == "85123A") & (~sample_df["is_zero_sales_day"])]
        row = cand_rows.iloc[0] if len(cand_rows) > 0 else sample_df.iloc[0]
        base_p = float(row["avg_price"])
        grid = np.round(np.linspace(base_p * 0.75, base_p * 1.25, 7), 2)
        curve = predict_demand_curve(row, grid, artifacts=(model, preprocessor, metadata))
        print(f"\nCandidate-price sensitivity smoke test for SKU={row['stock_code']} (base price £{base_p:.2f}):")
        print(curve.to_string(index=False))
