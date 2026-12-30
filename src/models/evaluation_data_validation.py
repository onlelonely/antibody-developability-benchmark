"""Validation helpers for benchmark benchmark datasets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from src.models.evaluation_contract import EvaluationContractError

TAP_FEATURE_COUNT = 20


def require_columns(frame: pd.DataFrame, columns: list[str | None]) -> None:
    """Fail closed when a required DataFrame column is absent."""

    missing = [
        column
        for column in columns
        if column is not None and column not in frame.columns
    ]
    if missing:
        raise EvaluationContractError(f"Missing required columns: {missing}")


def validate_unique_ids(frame: pd.DataFrame, id_column: str, context: str) -> None:
    """Validate unique, non-empty antibody IDs."""

    ids = frame[id_column]
    if ids.isna().any() or ids.astype("string").eq("").any():
        raise EvaluationContractError(f"{context} contains missing IDs")
    if ids.duplicated().any():
        raise EvaluationContractError(f"{context} contains duplicate IDs")


def assert_id_order(left: pd.Series, right: pd.Series, context: str) -> None:
    """Fail closed when two ID-bearing sources are not row-aligned."""

    if left.astype("string").tolist() != right.astype("string").tolist():
        raise EvaluationContractError(f"{context} mismatch")


def load_esm(
    path: Path, expected_rows: int, expected_dimension: int, context: str
) -> np.ndarray:
    """Load and validate one ESM matrix."""

    matrix = np.load(path)
    if matrix.ndim != 2:
        raise EvaluationContractError(f"{context} ESM matrix must be two-dimensional")
    if matrix.shape != (expected_rows, expected_dimension):
        raise EvaluationContractError(
            f"{context} ESM matrix shape {matrix.shape} does not match "
            f"({expected_rows}, {expected_dimension})"
        )
    if not np.issubdtype(matrix.dtype, np.number) or not np.isfinite(matrix).all():
        raise EvaluationContractError(f"{context} ESM matrix must be finite numeric")
    return matrix


def validate_manifest_row_index(
    manifest: pd.DataFrame, column: str, expected_rows: int
) -> None:
    """Validate contiguous feature-manifest row indices."""

    values = pd.to_numeric(manifest[column], errors="coerce")
    if values.isna().any() or not values.astype(float).equals(
        values.astype(int).astype(float)
    ):
        raise EvaluationContractError(
            f"v2 manifest {column} must contain integer row indices"
        )
    if values.astype(int).tolist() != list(range(expected_rows)):
        raise EvaluationContractError(
            f"v2 manifest {column} must equal contiguous 0..n-1"
        )


def validate_group_folds(groups: pd.Series, folds: pd.Series) -> None:
    """Validate that each v2 group maps to one fold."""

    fold_counts = (
        pd.DataFrame({"cv_group_id": groups, "fold": folds})
        .groupby("cv_group_id")["fold"]
        .nunique()
    )
    if fold_counts.gt(1).any():
        raise EvaluationContractError("v2 cv_group_id maps to multiple folds")


def numeric_frame(frame: pd.DataFrame, context: str) -> pd.DataFrame:
    """Parse a numeric DataFrame boundary."""

    try:
        return frame.apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as exc:
        raise EvaluationContractError(f"{context} must be numeric") from exc


def validate_feature_values(frame: pd.DataFrame, context: str) -> None:
    """Validate numeric finite-or-missing feature values."""

    bad_columns = [
        column for column in frame.columns if not is_numeric_dtype(frame[column])
    ]
    if bad_columns:
        raise EvaluationContractError(
            f"{context} columns must be numeric: {bad_columns}"
        )
    validate_finite_or_missing(frame, context)


def validate_finite_or_missing(frame: pd.DataFrame, context: str) -> None:
    """Validate that present numeric values are finite."""

    values = frame.to_numpy(dtype=float)
    if np.isinf(values[~np.isnan(values)]).any():
        raise EvaluationContractError(f"{context} values must be finite-or-missing")


def validate_folds(series: pd.Series, outer_folds: int, context: str) -> pd.Series:
    """Parse and validate fold assignments."""

    if series.isna().any():
        raise EvaluationContractError(f"{context} fold column contains missing values")
    folds = pd.to_numeric(series, errors="raise").astype(int)
    if not folds.between(0, outer_folds - 1).all():
        raise EvaluationContractError(f"{context} fold column contains invalid folds")
    if not folds.astype(float).equals(
        pd.to_numeric(series, errors="raise").astype(float)
    ):
        raise EvaluationContractError(
            f"{context} fold column contains non-integer folds"
        )
    return folds


def validate_feature_columns(
    physicochemical_columns: list[str], tap_columns: list[str], context: str
) -> None:
    """Validate feature block column partitioning."""

    if not physicochemical_columns:
        raise EvaluationContractError(
            f"{context} physicochemical feature block is empty"
        )
    if len(tap_columns) != TAP_FEATURE_COUNT:
        raise EvaluationContractError(f"{context} must contain exactly 20 TAP columns")
    if any(column.startswith("tap_") for column in physicochemical_columns):
        raise EvaluationContractError(
            f"{context} physicochemical block contains TAP columns"
        )
