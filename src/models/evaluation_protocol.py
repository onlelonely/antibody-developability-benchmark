"""OOF evaluation runner for benchmark."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge

from src.models.evaluation_contract import EvaluationContractError, StageAContract
from src.models.evaluation_data import BenchmarkDataset
from src.models.evaluation_preprocessing import (
    FEATURE_SET_ORDER,
    build_preprocessed_fold,
    feature_matrix,
    require_finite_vector,
    stable_seed,
    validate_dataset_keys,
    values_equal,
)

MODEL_FEATURES = (
    ("dummy", "mean_only"),
    *tuple(("ridge", feature_set) for feature_set in FEATURE_SET_ORDER),
    *tuple(("xgboost", feature_set) for feature_set in FEATURE_SET_ORDER),
)


@dataclass(frozen=True)
class StageAOOFResult:
    """Canonical OOF predictions plus protocol audit records."""

    predictions: pd.DataFrame
    audit_records: tuple[dict[str, object], ...]


def run_stage_a_oof(
    contract: StageAContract, dataset: BenchmarkDataset
) -> StageAOOFResult:
    """Run the leakage-safe fixed benchmark OOF protocol."""

    validate_dataset_keys(dataset, contract.outer_folds)
    _validate_xgboost_contract(contract)
    rows: list[dict[str, object]] = []
    audit: list[dict[str, object]] = []
    for assay in contract.assays:
        if assay not in dataset.labels or assay not in dataset.eligibility:
            raise EvaluationContractError(f"{assay} missing from benchmark dataset")
        eligible = dataset.eligibility[assay].to_numpy(dtype=bool)
        for outer_fold in range(contract.outer_folds):
            train_indices, test_indices = _fold_indices(dataset, eligible, outer_fold)
            _assert_train_test_disjoint(dataset, train_indices, test_indices)
            block_seeds = {
                "esm2_vh": stable_seed(
                    contract.seed, dataset.scope, assay, outer_fold, "esm2_vh"
                ),
                "esm2_vl": stable_seed(
                    contract.seed, dataset.scope, assay, outer_fold, "esm2_vl"
                ),
            }
            fold_features = build_preprocessed_fold(
                contract,
                dataset,
                assay=assay,
                outer_fold=outer_fold,
                train_indices=train_indices,
                test_indices=test_indices,
                seed_by_block=block_seeds,
            )
            audit.extend(fold_features.audit_records)
            y_train = dataset.labels.loc[train_indices, assay].to_numpy(dtype=float)
            y_test = dataset.labels.loc[test_indices, assay].to_numpy(dtype=float)
            require_finite_vector(y_train, f"{assay} train labels")
            require_finite_vector(y_test, f"{assay} test labels")
            for model_family, feature_set in MODEL_FEATURES:
                evaluation_id = _evaluation_id(
                    dataset.scope, assay, model_family, feature_set
                )
                evaluation_seed = stable_seed(contract.seed, evaluation_id)
                model = _build_model(contract, model_family)
                x_train = feature_matrix(
                    fold_features.train, feature_set, len(train_indices)
                )
                x_test = feature_matrix(
                    fold_features.test, feature_set, len(test_indices)
                )
                model.fit(x_train, y_train)
                y_pred = np.asarray(model.predict(x_test), dtype=float)
                if y_pred.shape != y_test.shape:
                    raise EvaluationContractError(
                        f"{evaluation_id} predict shape {y_pred.shape} != {y_test.shape}"
                    )
                require_finite_vector(y_pred, f"{evaluation_id} predictions")
                audit.append(
                    _model_audit(
                        contract,
                        dataset,
                        model,
                        assay,
                        outer_fold,
                        model_family,
                        feature_set,
                        evaluation_id,
                        evaluation_seed,
                        x_train,
                        x_test,
                    )
                )
                rows.extend(
                    _prediction_rows(
                        dataset,
                        assay,
                        outer_fold,
                        test_indices,
                        model_family,
                        feature_set,
                        evaluation_id,
                        contract.seed,
                        y_test,
                        y_pred,
                    )
                )
    predictions = pd.DataFrame(rows)
    _validate_oof_predictions(contract, dataset, predictions)
    return StageAOOFResult(
        predictions=predictions.reset_index(drop=True),
        audit_records=tuple(audit),
    )


def _validate_xgboost_contract(contract: StageAContract) -> None:
    import xgboost

    if xgboost.__version__ != contract.required_xgboost_version:
        raise EvaluationContractError(
            f"benchmark requires xgboost=={contract.required_xgboost_version}; "
            f"found {xgboost.__version__}"
        )
    _build_model(contract, "xgboost")


def _fold_indices(
    dataset: BenchmarkDataset, eligible: np.ndarray, outer_fold: int
) -> tuple[list[int], list[int]]:
    folds = dataset.folds.to_numpy(dtype=int)
    test = np.flatnonzero(eligible & (folds == outer_fold)).tolist()
    train = np.flatnonzero(eligible & (folds != outer_fold)).tolist()
    if not train or not test:
        raise EvaluationContractError(
            f"outer fold {outer_fold} has empty train or test rows"
        )
    return train, test


def _assert_train_test_disjoint(
    dataset: BenchmarkDataset, train_indices: list[int], test_indices: list[int]
) -> None:
    train_ids = set(dataset.antibody_ids.iloc[train_indices].astype(str))
    test_ids = set(dataset.antibody_ids.iloc[test_indices].astype(str))
    if train_ids & test_ids:
        raise EvaluationContractError("train/test antibody_id overlap")
    train_groups = set(dataset.cv_group_ids.iloc[train_indices].astype(str))
    test_groups = set(dataset.cv_group_ids.iloc[test_indices].astype(str))
    if train_groups & test_groups:
        raise EvaluationContractError("train/test group overlap")


def _build_model(contract: StageAContract, model_family: str):
    if model_family == "dummy":
        config = contract.models["dummy"]
        if config.get("strategy") != "mean":
            raise EvaluationContractError("DummyRegressor strategy drifted")
        return DummyRegressor(strategy="mean")
    if model_family == "ridge":
        alpha = float(contract.models["ridge"]["alpha"])
        if alpha != 1.0:
            raise EvaluationContractError("Ridge alpha drifted")
        return Ridge(alpha=alpha)
    if model_family == "xgboost":
        from xgboost import XGBRegressor

        params = dict(contract.models["xgboost"]["params"])
        model = XGBRegressor(**params)
        effective = model.get_params()
        if set(effective) != set(params):
            missing = sorted(set(params) - set(effective))
            extra = sorted(set(effective) - set(params))
            raise EvaluationContractError(
                f"XGBoost parameter keys drifted; missing={missing}, extra={extra}"
            )
        for key, value in params.items():
            if not values_equal(effective[key], value):
                raise EvaluationContractError(
                    f"XGBoost effective parameter {key} drifted"
                )
        return model
    raise EvaluationContractError(f"Unsupported model family: {model_family}")


def _model_audit(
    contract: StageAContract,
    dataset: BenchmarkDataset,
    model,
    assay: str,
    outer_fold: int,
    model_family: str,
    feature_set: str,
    evaluation_id: str,
    seed: int,
    x_train: np.ndarray,
    x_test: np.ndarray,
) -> dict[str, object]:
    return {
        "record_type": "model",
        "dataset_scope": dataset.scope,
        "assay": assay,
        "outer_fold": outer_fold,
        "model_family": model_family,
        "feature_set": feature_set,
        "evaluation_id": evaluation_id,
        "seed": contract.seed,
        "evaluation_seed": seed,
        "n_train": int(x_train.shape[0]),
        "n_test": int(x_test.shape[0]),
        "feature_width": int(x_train.shape[1]),
        "params": dict(model.get_params()),
    }


def _prediction_rows(
    dataset: BenchmarkDataset,
    assay: str,
    outer_fold: int,
    test_indices: list[int],
    model_family: str,
    feature_set: str,
    evaluation_id: str,
    seed: int,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> list[dict[str, object]]:
    rows = []
    for position, row_index in enumerate(test_indices):
        source_label = dataset.provenance.loc[row_index, f"{assay}__source_label"]
        endpoint_id = dataset.provenance.loc[row_index, f"{assay}__endpoint_id"]
        if pd.isna(source_label) or pd.isna(endpoint_id):
            raise EvaluationContractError(f"{assay} provenance missing for OOF row")
        rows.append(
            {
                "dataset_scope": dataset.scope,
                "split_contract": dataset.split_contract,
                "assay": assay,
                "model_family": model_family,
                "feature_set": feature_set,
                "evaluation_id": evaluation_id,
                "antibody_id": str(dataset.antibody_ids.iloc[row_index]),
                "cv_group_id": str(dataset.cv_group_ids.iloc[row_index]),
                "outer_fold": int(outer_fold),
                "y_true": float(y_true[position]),
                "y_pred": float(y_pred[position]),
                "residual": float(y_true[position] - y_pred[position]),
                "source_label": str(source_label),
                "endpoint_id": str(endpoint_id),
                "seed": int(seed),
            }
        )
    return rows


def _validate_oof_predictions(
    contract: StageAContract, dataset: BenchmarkDataset, predictions: pd.DataFrame
) -> None:
    if predictions.empty:
        raise EvaluationContractError("OOF prediction table is empty")
    if not np.isfinite(predictions[["y_true", "y_pred", "residual"]].to_numpy()).all():
        raise EvaluationContractError("OOF predictions contain non-finite values")
    key = ["dataset_scope", "assay", "model_family", "feature_set", "antibody_id"]
    if predictions.duplicated(key).any():
        raise EvaluationContractError(
            "OOF predictions contain duplicate uniqueness keys"
        )
    observed = predictions.groupby(
        ["assay", "model_family", "feature_set"], sort=False
    ).size()
    for assay in contract.assays:
        eligible_count = int(dataset.eligibility[assay].sum())
        for model_family, feature_set in MODEL_FEATURES:
            count = int(observed.get((assay, model_family, feature_set), 0))
            if count != eligible_count:
                raise EvaluationContractError(
                    f"{assay} {model_family}/{feature_set} OOF coverage {count} != {eligible_count}"
                )


def _evaluation_id(scope: str, assay: str, model_family: str, feature_set: str) -> str:
    return "|".join([scope, assay, model_family, feature_set])
