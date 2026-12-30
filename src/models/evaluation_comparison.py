"""benchmark representation deltas."""

from __future__ import annotations


import numpy as np
import pandas as pd

from src.models.evaluation_contract import EvaluationContractError
from src.models.evaluation_statistics import (
    PAIR_KEY,
    bootstrap_unit_for_scope,
    draw_group_bootstrap_samples,
    spearman_value,
    validate_oof_predictions,
)

CONTRASTS = (
    ("physicochemical_esm2", "physicochemical", "complementarity"),
    ("physicochemical_esm2", "esm2_pca25", "complementarity"),
    ("physicochemical_esm2_tap", "physicochemical_esm2", "tap_increment"),
)
DELTA_MODEL_FAMILIES = ("ridge", "xgboost")
DELTA_FEATURE_SETS = (
    "physicochemical",
    "esm2_pca25",
    "physicochemical_esm2",
    "physicochemical_esm2_tap",
)


def compute_representation_deltas(
    predictions: pd.DataFrame, *, bootstrap_resamples: int, seed: int
) -> pd.DataFrame:
    """Compute paired group-bootstrap Spearman deltas for declared representation contrasts."""

    data = validate_oof_predictions(predictions)
    _validate_delta_completeness(data)
    rows: list[dict[str, object]] = []
    eval_cols = ["dataset_scope", "assay", "model_family"]
    for values, frame in data.groupby(eval_cols, sort=True, dropna=False):
        base = dict(zip(eval_cols, values, strict=True))
        if base["model_family"] not in DELTA_MODEL_FAMILIES:
            continue
        for candidate, reference, gate_role in CONTRASTS:
            candidate_frame = frame[frame["feature_set"].eq(candidate)]
            reference_frame = frame[frame["feature_set"].eq(reference)]
            if candidate_frame.empty and reference_frame.empty:
                continue
            paired = _paired_prediction_frame(candidate_frame, reference_frame)
            contrast_id = "|".join(
                [
                    str(base["dataset_scope"]),
                    str(base["assay"]),
                    str(base["model_family"]),
                    f"{candidate}_minus_{reference}",
                ]
            )
            ci_low, ci_high, valid = _paired_delta_ci(
                paired,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
                contrast_id=contrast_id,
            )
            candidate_rho = spearman_value(paired["y_true"], paired["candidate_pred"])
            reference_rho = spearman_value(paired["y_true"], paired["reference_pred"])
            bootstrap_unit, limitation = bootstrap_unit_for_scope(
                str(base["dataset_scope"])
            )
            rows.append(
                {
                    **base,
                    "candidate_feature_set": candidate,
                    "reference_feature_set": reference,
                    "gate_role": gate_role,
                    "contrast_id": contrast_id,
                    "candidate_rho": candidate_rho,
                    "reference_rho": reference_rho,
                    "observed_delta": candidate_rho - reference_rho,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "bootstrap_resamples": int(bootstrap_resamples),
                    "valid_resamples": int(valid),
                    "row_count": int(len(paired)),
                    "group_count": int(paired["cv_group_id"].nunique()),
                    "bootstrap_unit": bootstrap_unit,
                    "bootstrap_limitation": limitation,
                }
            )
    result = pd.DataFrame(rows)
    expected_counts = data.groupby(["dataset_scope", "assay"], sort=True).ngroups * 6
    if len(result) != expected_counts:
        raise EvaluationContractError(
            f"expected 6 representation delta rows per dataset_scope/assay; "
            f"observed {len(result)} total rows"
        )
    return result.sort_values(
        [
            "dataset_scope",
            "assay",
            "model_family",
            "candidate_feature_set",
            "reference_feature_set",
        ]
    ).reset_index(drop=True)


def _paired_prediction_frame(
    candidate: pd.DataFrame, reference: pd.DataFrame
) -> pd.DataFrame:
    if candidate.empty or reference.empty:
        raise EvaluationContractError(
            "paired representation contrast is missing a feature set"
        )
    candidate = candidate.sort_values(PAIR_KEY).reset_index(drop=True)
    reference = reference.sort_values(PAIR_KEY).reset_index(drop=True)
    if candidate.duplicated(PAIR_KEY).any() or reference.duplicated(PAIR_KEY).any():
        raise EvaluationContractError(
            "paired representation contrast has duplicate rows"
        )
    if candidate[PAIR_KEY].to_dict("records") != reference[PAIR_KEY].to_dict("records"):
        raise EvaluationContractError(
            "paired representation contrast has mismatched rows"
        )
    for column in ["y_true", "cv_group_id", "outer_fold", "source_label"]:
        if (
            not candidate[column]
            .reset_index(drop=True)
            .equals(reference[column].reset_index(drop=True))
        ):
            raise EvaluationContractError(
                f"paired representation contrast has mismatched {column}"
            )
    return pd.DataFrame(
        {
            "y_true": candidate["y_true"].to_numpy(dtype=float),
            "candidate_pred": candidate["y_pred"].to_numpy(dtype=float),
            "reference_pred": reference["y_pred"].to_numpy(dtype=float),
            "cv_group_id": candidate["cv_group_id"].to_numpy(dtype=str),
        }
    )


def _paired_delta_ci(
    paired: pd.DataFrame, *, bootstrap_resamples: int, seed: int, contrast_id: str
) -> tuple[float, float, int]:
    samples = draw_group_bootstrap_samples(
        paired["cv_group_id"],
        resamples=bootstrap_resamples,
        seed=seed,
        evaluation_id=contrast_id,
    )
    values = []
    for sample in samples:
        boot = paired.iloc[list(sample)]
        candidate = spearman_value(boot["y_true"], boot["candidate_pred"])
        reference = spearman_value(boot["y_true"], boot["reference_pred"])
        if np.isfinite(candidate) and np.isfinite(reference):
            values.append(candidate - reference)
    if not values:
        raise EvaluationContractError(
            f"{contrast_id} has zero valid bootstrap resamples"
        )
    return (
        float(np.percentile(values, 2.5)),
        float(np.percentile(values, 97.5)),
        len(values),
    )


def _validate_delta_completeness(data: pd.DataFrame) -> None:
    for (dataset_scope, assay), frame in data.groupby(
        ["dataset_scope", "assay"], sort=True
    ):
        observed_models = set(frame["model_family"])
        missing_models = sorted(set(DELTA_MODEL_FAMILIES) - observed_models)
        if missing_models:
            raise EvaluationContractError(
                f"{dataset_scope}/{assay} expected 6 representation delta rows; "
                f"missing model families: {missing_models}"
            )
        for model_family in DELTA_MODEL_FAMILIES:
            model_frame = frame[frame["model_family"].eq(model_family)]
            observed_features = set(model_frame["feature_set"])
            missing_features = sorted(set(DELTA_FEATURE_SETS) - observed_features)
            if missing_features:
                raise EvaluationContractError(
                    f"{dataset_scope}/{assay}/{model_family} missing required feature set: "
                    f"{missing_features}"
                )
