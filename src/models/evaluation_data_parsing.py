"""Parsing and feature block assembly for benchmark datasets."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.models.evaluation_contract import EvaluationContractError
from src.models.evaluation_data import FeatureBlocks
from src.models.evaluation_data_validation import (
    numeric_frame,
    require_columns,
    validate_feature_columns,
    validate_feature_values,
    validate_finite_or_missing,
)


def parse_v2_labels(
    grouped: pd.DataFrame, assays: tuple[str, ...]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Parse v2 selected labels, eligibility, and provenance."""

    require_columns(
        grouped,
        [
            column
            for assay in assays
            for column in (assay, f"{assay}__selection_status")
        ],
    )
    labels = numeric_frame(grouped.loc[:, assays], "v2 labels")
    eligibility = pd.DataFrame(False, index=grouped.index, columns=assays)
    provenance = pd.DataFrame(index=grouped.index)
    for assay in assays:
        _parse_assay_selection(grouped, labels, eligibility, provenance, assay)
    return labels, eligibility, provenance


def feature_blocks_from_combined_table(
    features: pd.DataFrame,
    *,
    id_column: str,
    esm2_vh: np.ndarray,
    esm2_vl: np.ndarray,
    context: str,
) -> FeatureBlocks:
    """Build feature blocks from the combined v2 feature table."""

    tap_columns = [column for column in features.columns if column.startswith("tap_")]
    physicochemical_columns = [
        column
        for column in features.columns
        if column != id_column and not column.startswith("tap_")
    ]
    validate_feature_columns(physicochemical_columns, tap_columns, context)
    validate_feature_values(
        features.loc[:, physicochemical_columns], f"{context} physicochemical"
    )
    validate_feature_values(features.loc[:, tap_columns], f"{context} TAP")
    return FeatureBlocks(
        physicochemical=features.loc[:, physicochemical_columns].copy(),
        tap=features.loc[:, tap_columns].copy(),
        esm2_vh=esm2_vh,
        esm2_vl=esm2_vl,
    )


def feature_blocks_from_separate_tables(
    physicochemical: pd.DataFrame,
    tap: pd.DataFrame,
    *,
    id_column: str,
    esm2_vh: np.ndarray,
    esm2_vl: np.ndarray,
    context: str,
) -> FeatureBlocks:
    """Build feature blocks from GDPa1 separate feature tables."""

    physicochemical_columns = [
        column for column in physicochemical.columns if column != id_column
    ]
    tap_columns = list(tap.columns)
    validate_feature_columns(physicochemical_columns, tap_columns, context)
    if any(not column.startswith("tap_") for column in tap_columns):
        raise EvaluationContractError(
            f"{context} TAP table contains unexpected feature columns"
        )
    validate_feature_values(
        physicochemical.loc[:, physicochemical_columns], f"{context} physicochemical"
    )
    validate_feature_values(tap.loc[:, tap_columns], f"{context} TAP")
    return FeatureBlocks(
        physicochemical=physicochemical.loc[:, physicochemical_columns].copy(),
        tap=tap.loc[:, tap_columns].copy(),
        esm2_vh=esm2_vh,
        esm2_vl=esm2_vl,
    )


def parse_gdpa1_labels(
    raw: pd.DataFrame, assays: tuple[str, ...], source_label: str | None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Parse GDPa1 labels, eligibility, and provenance."""

    labels = numeric_frame(raw.loc[:, assays], "GDPa1 labels")
    validate_finite_or_missing(labels, "GDPa1 labels")
    eligibility = labels.notna()
    provenance = pd.DataFrame(index=raw.index)
    for assay in assays:
        provenance[f"{assay}__endpoint_id"] = assay
        provenance[f"{assay}__source_label"] = source_label
    return labels, eligibility, provenance


def _parse_assay_selection(
    grouped: pd.DataFrame,
    labels: pd.DataFrame,
    eligibility: pd.DataFrame,
    provenance: pd.DataFrame,
    assay: str,
) -> None:
    status_column = f"{assay}__selection_status"
    endpoint_ids: list[str | float] = []
    source_labels: list[str | float] = []
    for row_index, (value, status) in enumerate(
        zip(labels[assay], grouped[status_column])
    ):
        value_present = pd.notna(value)
        status_text = status if isinstance(status, str) else ""
        selected = status_text.startswith("selected:")
        if value_present != selected:
            raise EvaluationContractError(
                f"{assay} selection_status inconsistent with label at row {row_index}"
            )
        if selected and not np.isfinite(value):
            raise EvaluationContractError(f"{assay} selected label must be finite")
        if not selected:
            endpoint_ids.append(np.nan)
            source_labels.append(np.nan)
            continue
        endpoint_id, source_label = _parse_selected_status(
            assay, status_text, row_index
        )
        eligibility.loc[row_index, assay] = True
        endpoint_ids.append(endpoint_id)
        source_labels.append(source_label)
    provenance[f"{assay}__endpoint_id"] = endpoint_ids
    provenance[f"{assay}__source_label"] = source_labels


def _parse_selected_status(
    assay: str, status_text: str, row_index: int
) -> tuple[str, str]:
    payload = status_text.removeprefix("selected:")
    try:
        encoded_endpoint, source_label = json.loads(payload)
        endpoint = (
            json.loads(encoded_endpoint)
            if isinstance(encoded_endpoint, str)
            else encoded_endpoint
        )
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise EvaluationContractError(
            f"{assay} selection_status malformed at row {row_index}"
        ) from exc
    if (
        not isinstance(endpoint, list)
        or len(endpoint) != 3
        or endpoint[0] != assay
        or not isinstance(source_label, str)
        or not source_label
    ):
        raise EvaluationContractError(
            f"{assay} selection_status malformed at row {row_index}"
        )
    return json.dumps(endpoint, separators=(",", ":")), source_label
