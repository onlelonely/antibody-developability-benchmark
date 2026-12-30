"""Scope-specific benchmark benchmark dataset loaders."""

from __future__ import annotations

import pandas as pd

from src.models.evaluation_contract import (
    DatasetContract,
    EvaluationContractError,
    StageAContract,
)
from src.models.evaluation_data import BenchmarkDataset
from src.models.evaluation_data_parsing import (
    feature_blocks_from_combined_table,
    feature_blocks_from_separate_tables,
    parse_gdpa1_labels,
    parse_v2_labels,
)
from src.models.evaluation_data_validation import (
    assert_id_order,
    load_esm,
    require_columns,
    validate_folds,
    validate_group_folds,
    validate_manifest_row_index,
    validate_unique_ids,
)


def load_benchmark_dataset_impl(
    contract: StageAContract, scope: str
) -> BenchmarkDataset:
    """Load and validate one canonical benchmark benchmark dataset."""

    if scope not in contract.datasets:
        raise EvaluationContractError(f"Unsupported benchmark dataset scope: {scope}")
    dataset_contract = contract.datasets[scope]
    if scope == "v2_group_disjoint":
        return _load_v2_dataset(contract, dataset_contract)
    if scope == "gdpa1_official":
        return _load_gdpa1_dataset(contract, dataset_contract)
    raise EvaluationContractError(f"Unsupported benchmark dataset scope: {scope}")


def _load_v2_dataset(
    contract: StageAContract, dataset_contract: DatasetContract
) -> BenchmarkDataset:
    paths = dataset_contract.paths
    grouped = pd.read_csv(paths["grouped_table"])
    manifest = pd.read_csv(paths["feature_manifest"])
    features = pd.read_parquet(paths["physicochemical_tap_table"])

    id_column = dataset_contract.id_column
    require_columns(
        grouped,
        [id_column, dataset_contract.group_column, dataset_contract.fold_column],
    )
    require_columns(
        manifest,
        [
            id_column,
            "esm2_vh_row",
            "esm2_vl_row",
            "physicochemical_row",
            "esm_checkpoint",
            "embedding_seed",
            "embedding_dimension",
        ],
    )
    require_columns(features, [id_column])
    validate_unique_ids(grouped, id_column, "v2 grouped table")
    validate_unique_ids(manifest, id_column, "v2 feature manifest")
    validate_unique_ids(features, id_column, "v2 physicochemical/TAP table")
    assert_id_order(
        grouped[id_column],
        manifest[id_column],
        "v2 grouped table and feature_manifest_v2.csv ID order",
    )
    assert_id_order(
        grouped[id_column],
        features[id_column],
        "v2 grouped table and physicochemical/TAP ID order",
    )
    if not manifest["embedding_dimension"].eq(contract.esm_embedding_dimension).all():
        raise EvaluationContractError("v2 manifest embedding_dimension drifted")
    if not manifest["esm_checkpoint"].eq(contract.esm_checkpoint).all():
        raise EvaluationContractError("v2 manifest esm_checkpoint drifted")
    if not manifest["embedding_seed"].eq(contract.seed).all():
        raise EvaluationContractError("v2 manifest embedding_seed drifted")
    validate_manifest_row_index(manifest, "esm2_vh_row", len(grouped))
    validate_manifest_row_index(manifest, "esm2_vl_row", len(grouped))
    validate_manifest_row_index(manifest, "physicochemical_row", len(grouped))

    labels, eligibility, provenance = parse_v2_labels(grouped, contract.assays)
    folds = validate_folds(
        grouped[dataset_contract.fold_column], contract.outer_folds, "v2"
    )
    groups = grouped[dataset_contract.group_column].astype("string")
    if groups.isna().any() or groups.eq("").any():
        raise EvaluationContractError("v2 cv_group_id contains missing values")
    validate_group_folds(groups, folds)

    feature_blocks = feature_blocks_from_combined_table(
        features,
        id_column=id_column,
        esm2_vh=load_esm(
            paths["esm2_vh"], len(grouped), contract.esm_embedding_dimension, "v2 VH"
        ),
        esm2_vl=load_esm(
            paths["esm2_vl"], len(grouped), contract.esm_embedding_dimension, "v2 VL"
        ),
        context="v2",
    )
    return BenchmarkDataset(
        scope=dataset_contract.scope,
        split_contract=dataset_contract.split_contract,
        antibody_ids=grouped[id_column].astype("string"),
        cv_group_ids=groups,
        folds=folds,
        labels=labels,
        eligibility=eligibility,
        provenance=provenance,
        features=feature_blocks,
    )


def _load_gdpa1_dataset(
    contract: StageAContract, dataset_contract: DatasetContract
) -> BenchmarkDataset:
    paths = dataset_contract.paths
    raw = pd.read_csv(paths["raw_table"])
    physicochemical = pd.read_parquet(paths["physicochemical_table"])
    tap = pd.read_parquet(paths["tap_table"])
    id_column = dataset_contract.id_column

    require_columns(raw, [id_column, dataset_contract.fold_column, *contract.assays])
    require_columns(physicochemical, [id_column])
    validate_unique_ids(raw, id_column, "GDPa1 raw table")
    validate_unique_ids(physicochemical, id_column, "GDPa1 physicochemical table")
    assert_id_order(
        raw[id_column], physicochemical[id_column], "GDPa1 raw/physicochemical ID order"
    )
    if len(tap) != len(raw):
        raise EvaluationContractError("GDPa1 TAP row count does not match raw table")

    labels, eligibility, provenance = parse_gdpa1_labels(
        raw, contract.assays, dataset_contract.source_label
    )
    folds = validate_folds(
        raw[dataset_contract.fold_column], contract.outer_folds, "GDPa1"
    )
    antibody_ids = raw[id_column].astype("string")
    groups = antibody_ids.map(
        lambda antibody_id: f"{dataset_contract.group_prefix}:{antibody_id}"
    )
    feature_blocks = feature_blocks_from_separate_tables(
        physicochemical,
        tap,
        id_column=id_column,
        esm2_vh=load_esm(
            paths["esm2_vh"],
            len(raw),
            contract.esm_embedding_dimension,
            "GDPa1 VH",
        ),
        esm2_vl=load_esm(
            paths["esm2_vl"],
            len(raw),
            contract.esm_embedding_dimension,
            "GDPa1 VL",
        ),
        context="GDPa1",
    )
    return BenchmarkDataset(
        scope=dataset_contract.scope,
        split_contract=dataset_contract.split_contract,
        antibody_ids=antibody_ids,
        cv_group_ids=groups.astype("string"),
        folds=folds,
        labels=labels,
        eligibility=eligibility,
        provenance=provenance,
        features=feature_blocks,
    )
