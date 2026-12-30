"""benchmark metric summaries and clustered bootstrap uncertainty."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable

import numpy as np
import pandas as pd

from src.models.evaluation_contract import EvaluationContractError

OOF_KEY = ["dataset_scope", "assay", "model_family", "feature_set", "antibody_id"]
PAIR_KEY = ["dataset_scope", "assay", "model_family", "antibody_id"]
REQUIRED_COLUMNS = (
    "dataset_scope split_contract assay model_family feature_set evaluation_id "
    "antibody_id cv_group_id outer_fold y_true y_pred residual source_label"
).split()
METRIC_ORDER = (
    "spearman_rho",
    "pearson_r",
    "r_squared",
    "rmse",
    "mae",
    "mean_residual",
)
SUPPORTED_SCOPES = {"v2_group_disjoint", "gdpa1_official"}


def summarize_oof_metrics(
    predictions: pd.DataFrame, *, bootstrap_resamples: int, seed: int
) -> pd.DataFrame:
    """Return deterministic pooled, fold, and source metric rows for canonical OOF data."""

    data = validate_oof_predictions(predictions)
    rows: list[dict[str, object]] = []
    eval_cols = [
        "dataset_scope",
        "assay",
        "model_family",
        "feature_set",
        "evaluation_id",
    ]
    for values, frame in data.groupby(eval_cols, sort=True, dropna=False):
        base = dict(zip(eval_cols, values, strict=True))
        rows.extend(_pooled_rows(base, frame, bootstrap_resamples, seed))
        for outer_fold, fold in frame.groupby("outer_fold", sort=True):
            rows.extend(_metric_rows(base, fold, "fold", outer_fold=int(outer_fold)))
        for source_label, source in frame.groupby("source_label", sort=True):
            rows.extend(
                _metric_rows(base, source, "source", source_label=str(source_label))
            )
    columns = [
        "summary_scope",
        "dataset_scope",
        "assay",
        "model_family",
        "feature_set",
        "evaluation_id",
        "metric_name",
        "metric_value",
        "metric_status",
        "outer_fold",
        "source_label",
        "row_count",
        "group_count",
        "ci_low",
        "ci_high",
        "bootstrap_resamples",
        "valid_resamples",
        "bootstrap_unit",
        "bootstrap_limitation",
    ]
    return (
        pd.DataFrame(rows, columns=columns)
        .sort_values(columns[:7])
        .reset_index(drop=True)
    )


def validate_oof_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Validate and canonically sort reviewed Task B OOF predictions."""

    missing = [
        column for column in REQUIRED_COLUMNS if column not in predictions.columns
    ]
    if missing:
        raise EvaluationContractError(f"OOF predictions missing columns: {missing}")
    if predictions.empty:
        raise EvaluationContractError("OOF prediction table is empty")
    data = predictions.loc[:, REQUIRED_COLUMNS].copy()
    for column in [
        "dataset_scope",
        "assay",
        "model_family",
        "feature_set",
        "evaluation_id",
        "antibody_id",
        "cv_group_id",
        "source_label",
    ]:
        if data[column].isna().any() or data[column].astype(str).eq("").any():
            raise EvaluationContractError(f"OOF predictions contain missing {column}")
        data[column] = data[column].astype(str)
    if data.duplicated(OOF_KEY).any():
        raise EvaluationContractError(
            "OOF predictions contain duplicate uniqueness keys"
        )
    numeric = data[["y_true", "y_pred", "residual"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise EvaluationContractError("OOF predictions contain non-finite values")
    if not np.allclose(data["residual"], data["y_true"] - data["y_pred"], atol=1e-10):
        raise EvaluationContractError(
            "OOF residual values do not equal y_true - y_pred"
        )
    if data["outer_fold"].isna().any():
        raise EvaluationContractError("OOF predictions contain missing outer_fold")
    data["outer_fold"] = data["outer_fold"].astype(int)
    unsupported_scopes = sorted(set(data["dataset_scope"]) - SUPPORTED_SCOPES)
    if unsupported_scopes:
        raise EvaluationContractError(
            f"Unsupported dataset_scope: {unsupported_scopes}"
        )
    _validate_gdpa1_singleton_groups(data)
    return data.sort_values(OOF_KEY).reset_index(drop=True)


def draw_group_bootstrap_samples(
    groups: pd.Series | Iterable[str], *, resamples: int, seed: int, evaluation_id: str
) -> tuple[tuple[int, ...], ...]:
    """Draw bootstrap row-index samples where each group occurrence contributes all rows."""

    if resamples <= 0:
        raise EvaluationContractError("bootstrap resamples must be positive")
    group_series = pd.Series(list(groups), dtype="string")
    if group_series.isna().any():
        raise EvaluationContractError("bootstrap groups contain missing values")
    by_group = {
        str(group): tuple(
            int(index) for index in group_series[group_series == group].index
        )
        for group in sorted(group_series.astype(str).unique())
    }
    labels = tuple(by_group)
    rng = np.random.default_rng(_stable_seed(seed, evaluation_id))
    samples: list[tuple[int, ...]] = []
    for _ in range(resamples):
        drawn = rng.choice(labels, size=len(labels), replace=True)
        row_indices: list[int] = []
        for label in drawn:
            row_indices.extend(by_group[str(label)])
        samples.append(tuple(row_indices))
    return tuple(samples)


def spearman_value(
    y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray
) -> float:
    return _correlation(
        pd.Series(y_true).rank(method="average"),
        pd.Series(y_pred).rank(method="average"),
    )


def metric_status(value: float) -> str:
    return "defined" if np.isfinite(value) else "undefined_constant_or_small_sample"


def bootstrap_spearman_ci(
    frame: pd.DataFrame,
    *,
    bootstrap_resamples: int,
    seed: int,
    evaluation_id: str,
    fail_message: str = "no valid bootstrap resamples",
) -> tuple[float, float, int]:
    samples = draw_group_bootstrap_samples(
        frame["cv_group_id"],
        resamples=bootstrap_resamples,
        seed=seed,
        evaluation_id=evaluation_id,
    )
    values = []
    for sample in samples:
        boot = frame.iloc[list(sample)]
        rho = spearman_value(boot["y_true"], boot["y_pred"])
        if np.isfinite(rho):
            values.append(rho)
    if not values:
        raise EvaluationContractError(fail_message)
    return (
        float(np.percentile(values, 2.5)),
        float(np.percentile(values, 97.5)),
        len(values),
    )


def bootstrap_unit_for_scope(dataset_scope: str) -> tuple[str, str]:
    if dataset_scope == "gdpa1_official":
        return (
            "singleton_antibody",
            "GDPa1 original cluster IDs are unavailable; bootstrap unit is singleton antibody.",
        )
    if dataset_scope == "v2_group_disjoint":
        return "connected_component", ""
    raise EvaluationContractError(f"Unsupported dataset_scope: {dataset_scope}")


def _pooled_rows(
    base: dict[str, object], frame: pd.DataFrame, bootstrap_resamples: int, seed: int
) -> list[dict[str, object]]:
    ci_low, ci_high, valid = bootstrap_spearman_ci(
        frame,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
        evaluation_id=str(base["evaluation_id"]),
        fail_message=f"{base['evaluation_id']} has zero valid bootstrap resamples",
    )
    bootstrap_unit, limitation = bootstrap_unit_for_scope(str(base["dataset_scope"]))
    rows = _metric_rows(base, frame, "pooled")
    for row in rows:
        if row["metric_name"] == "spearman_rho":
            row.update(
                {
                    "bootstrap_resamples": int(bootstrap_resamples),
                    "valid_resamples": int(valid),
                    "bootstrap_unit": bootstrap_unit,
                    "bootstrap_limitation": limitation,
                }
            )
            row["ci_low"] = ci_low
            row["ci_high"] = ci_high
    return rows


def _metric_rows(
    base: dict[str, object],
    frame: pd.DataFrame,
    summary_scope: str,
    *,
    outer_fold: int | None = None,
    source_label: str | None = None,
) -> list[dict[str, object]]:
    metrics = _metrics(frame)
    rows = []
    for metric_name in METRIC_ORDER:
        value = metrics[metric_name]
        rows.append(
            {
                "summary_scope": summary_scope,
                **base,
                "metric_name": metric_name,
                "metric_value": value,
                "metric_status": metric_status(value),
                "outer_fold": outer_fold,
                "source_label": source_label,
                "row_count": int(len(frame)),
                "group_count": int(frame["cv_group_id"].nunique()),
                "ci_low": np.nan,
                "ci_high": np.nan,
                "bootstrap_resamples": 0,
                "valid_resamples": 0,
                "bootstrap_unit": "",
                "bootstrap_limitation": "",
            }
        )
    return rows


def _metrics(frame: pd.DataFrame) -> dict[str, float]:
    residual = frame["residual"].to_numpy(dtype=float)
    truth = frame["y_true"].to_numpy(dtype=float)
    pred = frame["y_pred"].to_numpy(dtype=float)
    sse = float(np.sum((truth - pred) ** 2))
    sst = float(np.sum((truth - np.mean(truth)) ** 2))
    return {
        "spearman_rho": spearman_value(truth, pred),
        "pearson_r": _correlation(truth, pred),
        "r_squared": float(1.0 - sse / sst) if sst > 0 else np.nan,
        "rmse": float(np.sqrt(np.mean((truth - pred) ** 2))),
        "mae": float(np.mean(np.abs(truth - pred))),
        "mean_residual": float(np.mean(residual)),
    }


def _correlation(left: pd.Series | np.ndarray, right: pd.Series | np.ndarray) -> float:
    x = np.asarray(left, dtype=float)
    y = np.asarray(right, dtype=float)
    if x.size < 2 or y.size < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def _validate_gdpa1_singleton_groups(data: pd.DataFrame) -> None:
    gdpa1 = data[data["dataset_scope"].eq("gdpa1_official")]
    if gdpa1.empty:
        return
    eval_cols = [
        "dataset_scope",
        "assay",
        "model_family",
        "feature_set",
        "evaluation_id",
    ]
    for values, frame in gdpa1.groupby(eval_cols, sort=True, dropna=False):
        repeated = frame["cv_group_id"].value_counts()
        if not repeated.eq(1).all():
            evaluation_id = values[-1]
            raise EvaluationContractError(
                f"GDPa1 singleton_antibody bootstrap requires one row per cv_group_id "
                f"within evaluation {evaluation_id}"
            )


def _stable_seed(seed: int, evaluation_id: str) -> int:
    digest = hashlib.sha256(f"{seed}|{evaluation_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big", signed=False)
