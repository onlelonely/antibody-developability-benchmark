"""Train-only preprocessing blocks for benchmark OOF evaluation."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.models.evaluation_contract import EvaluationContractError, StageAContract
from src.models.evaluation_data import BenchmarkDataset

FEATURE_SET_ORDER = (
    "physicochemical",
    "esm2_pca25",
    "physicochemical_esm2",
    "physicochemical_esm2_tap",
)


@dataclass(frozen=True)
class PreprocessedFold:
    """Train/test feature matrices and preprocessing audit for one assay fold."""

    train: Mapping[str, np.ndarray]
    test: Mapping[str, np.ndarray]
    audit_records: tuple[dict[str, object], ...]


def build_preprocessed_fold(
    contract: StageAContract,
    dataset: BenchmarkDataset,
    *,
    assay: str,
    outer_fold: int,
    train_indices: Sequence[int],
    test_indices: Sequence[int],
    seed_by_block: Mapping[str, int],
) -> PreprocessedFold:
    """Fit every feature block on training rows only and assemble feature sets."""

    pca_components = int(contract.feature_sets["esm2_pca25"]["pca_components"])
    train_ids = tuple(dataset.antibody_ids.iloc[list(train_indices)].astype(str))
    test_ids = tuple(dataset.antibody_ids.iloc[list(test_indices)].astype(str))
    phys_train, phys_test, phys_audit = _fit_numeric_block(
        dataset.features.physicochemical,
        train_indices,
        test_indices,
        block="physicochemical",
    )
    tap_train, tap_test, tap_audit = _fit_numeric_block(
        dataset.features.tap,
        train_indices,
        test_indices,
        block="tap",
    )
    vh_train, vh_test, vh_audit = _fit_esm_block(
        dataset.features.esm2_vh,
        train_indices,
        test_indices,
        block="esm2_vh",
        pca_components=pca_components,
        seed=seed_by_block["esm2_vh"],
    )
    vl_train, vl_test, vl_audit = _fit_esm_block(
        dataset.features.esm2_vl,
        train_indices,
        test_indices,
        block="esm2_vl",
        pca_components=pca_components,
        seed=seed_by_block["esm2_vl"],
    )
    blocks_train = {
        "physicochemical": phys_train,
        "tap": tap_train,
        "esm2_vh": vh_train,
        "esm2_vl": vl_train,
    }
    blocks_test = {
        "physicochemical": phys_test,
        "tap": tap_test,
        "esm2_vh": vh_test,
        "esm2_vl": vl_test,
    }
    feature_sets_train: dict[str, np.ndarray] = {}
    feature_sets_test: dict[str, np.ndarray] = {}
    for feature_set in FEATURE_SET_ORDER:
        blocks = tuple(contract.feature_sets[feature_set]["blocks"])
        feature_sets_train[feature_set] = _assemble(blocks_train, blocks, feature_set)
        feature_sets_test[feature_set] = _assemble(blocks_test, blocks, feature_set)

    audit = []
    for record in (phys_audit, tap_audit, vh_audit, vl_audit):
        record.update(
            {
                "record_type": "transform",
                "dataset_scope": dataset.scope,
                "assay": assay,
                "outer_fold": outer_fold,
                "train_antibody_ids": train_ids,
                "test_antibody_ids": test_ids,
            }
        )
        audit.append(record)
    return PreprocessedFold(
        train=feature_sets_train,
        test=feature_sets_test,
        audit_records=tuple(audit),
    )


def _fit_numeric_block(
    frame: pd.DataFrame,
    train_indices: Sequence[int],
    test_indices: Sequence[int],
    *,
    block: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    train_raw = frame.iloc[list(train_indices)].to_numpy(dtype=float)
    test_raw = frame.iloc[list(test_indices)].to_numpy(dtype=float)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = StandardScaler()
    train_imputed = imputer.fit_transform(train_raw)
    train_out = scaler.fit_transform(train_imputed)
    test_out = scaler.transform(imputer.transform(test_raw))
    _require_finite(train_out, f"{block} train")
    _require_finite(test_out, f"{block} test")
    return (
        train_out,
        test_out,
        {
            "block": block,
            "input_width": int(train_raw.shape[1]),
            "output_width": int(train_out.shape[1]),
            "imputer_statistics": tuple(float(value) for value in imputer.statistics_),
            "scaler_mean": tuple(float(value) for value in scaler.mean_),
        },
    )


def _fit_esm_block(
    matrix: np.ndarray,
    train_indices: Sequence[int],
    test_indices: Sequence[int],
    *,
    block: str,
    pca_components: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    train_raw = matrix[list(train_indices), :]
    test_raw = matrix[list(test_indices), :]
    if pca_components > min(train_raw.shape):
        raise EvaluationContractError(
            f"{block} PCA({pca_components}) exceeds train shape {train_raw.shape}"
        )
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    pre_scaler = StandardScaler()
    pca = PCA(n_components=pca_components, svd_solver="randomized", random_state=seed)
    post_scaler = StandardScaler()
    train_scaled = pre_scaler.fit_transform(imputer.fit_transform(train_raw))
    train_pc = pca.fit_transform(train_scaled)
    train_out = post_scaler.fit_transform(train_pc)
    test_scaled = pre_scaler.transform(imputer.transform(test_raw))
    test_out = post_scaler.transform(pca.transform(test_scaled))
    _require_finite(train_out, f"{block} train")
    _require_finite(test_out, f"{block} test")
    return (
        train_out,
        test_out,
        {
            "block": block,
            "input_width": int(train_raw.shape[1]),
            "output_width": int(train_out.shape[1]),
            "pca_components": pca_components,
            "imputer_statistics": tuple(float(value) for value in imputer.statistics_),
            "scaler_mean": tuple(float(value) for value in pre_scaler.mean_),
        },
    )


def _assemble(
    blocks_by_name: Mapping[str, np.ndarray],
    block_names: tuple[str, ...],
    feature_set: str,
) -> np.ndarray:
    matrix = np.concatenate([blocks_by_name[name] for name in block_names], axis=1)
    _require_finite(matrix, feature_set)
    return matrix


def _require_finite(matrix: np.ndarray, context: str) -> None:
    if not np.isfinite(matrix).all():
        raise EvaluationContractError(f"{context} transformed values must be finite")


def feature_matrix(
    matrices: Mapping[str, np.ndarray], feature_set: str, expected_rows: int
) -> np.ndarray:
    """Return a checked model matrix, including the mean-only dummy placeholder."""

    if feature_set == "mean_only":
        matrix = np.zeros((expected_rows, 1), dtype=float)
    else:
        matrix = np.asarray(matrices[feature_set], dtype=float)
    if matrix.shape[0] != expected_rows:
        raise EvaluationContractError(f"{feature_set} row count drifted")
    if matrix.shape[1] <= 0 or not np.isfinite(matrix).all():
        raise EvaluationContractError(f"{feature_set} matrix is invalid")
    return matrix


def require_finite_vector(values: np.ndarray, context: str) -> None:
    """Fail closed when labels or predictions contain NaN or Inf."""

    if not np.isfinite(values).all():
        raise EvaluationContractError(f"{context} must be finite")


def stable_seed(seed: int, *parts: object) -> int:
    """Derive a deterministic 32-bit seed from a stable evaluation identifier."""

    digest = hashlib.sha256(
        "|".join([str(seed), *(str(part) for part in parts)]).encode()
    ).digest()
    return int.from_bytes(digest[:4], "big", signed=False)


def validate_dataset_keys(dataset: BenchmarkDataset, outer_folds: int) -> None:
    """Validate stable row identity and fold coverage before fitting."""

    ids = dataset.antibody_ids.astype("string")
    if ids.isna().any() or ids.duplicated().any():
        raise EvaluationContractError(
            "benchmark dataset contains duplicate antibody_id"
        )
    folds = set(int(value) for value in dataset.folds.unique())
    if folds != set(range(outer_folds)):
        raise EvaluationContractError(f"benchmark dataset fold drift: {sorted(folds)}")
    if len(dataset.cv_group_ids) != len(ids) or len(dataset.folds) != len(ids):
        raise EvaluationContractError("benchmark dataset split vectors are misaligned")


def values_equal(left: object, right: object) -> bool:
    """Compare estimator parameters while preserving NaN equality."""

    if isinstance(right, float) and np.isnan(right):
        return isinstance(left, float) and np.isnan(left)
    return left == right
