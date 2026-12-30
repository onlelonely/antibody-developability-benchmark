"""Immutable configuration contract for benchmark evaluation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class EvaluationContractError(ValueError):
    """Raised when the benchmark evaluation contract fails closed."""


@dataclass(frozen=True, slots=True)
class DatasetContract:
    """Resolved input contract for one benchmark dataset scope."""

    scope: str
    split_contract: str
    paths: Mapping[str, Path]
    id_column: str
    fold_column: str
    group_column: str | None = None
    source_label: str | None = None
    group_prefix: str | None = None


@dataclass(frozen=True, slots=True)
class StageAContract:
    """Resolved immutable benchmark configuration."""

    config_path: Path
    repo_root: Path
    seed: int
    outer_folds: int
    bootstrap_resamples: int
    esm_embedding_dimension: int
    esm_checkpoint: str
    assays: tuple[str, ...]
    datasets: Mapping[str, DatasetContract]
    outputs: Mapping[str, Path]
    feature_sets: Mapping[str, Mapping[str, Any]]
    models: Mapping[str, Mapping[str, Any]]
    required_xgboost_version: str


def load_stage_a_contract(
    config_path: str | Path = "configs/paths.yaml",
) -> StageAContract:
    import yaml

    path = Path(config_path).resolve()
    root = path.parents[1]
    cfg = yaml.safe_load(path.read_text())
    datasets = {}
    for scope, spec in cfg.pop("datasets").items():
        paths = {
            key: root / value
            for key, value in spec.items()
            if value.startswith("data/")
        }
        datasets[scope] = DatasetContract(
            scope=scope,
            paths=paths,
            **{key: value for key, value in spec.items() if key not in paths},
        )
    cfg["assays"] = tuple(cfg["assays"])
    cfg["bootstrap_resamples"] = cfg.pop("bootstrap")["resamples"]
    return StageAContract(
        config_path=path,
        repo_root=root,
        datasets=datasets,
        outputs={
            "corrected_oof_predictions": root / "work/primary/oof.parquet",
            "evaluation_protocol": root / "work/primary/inputs.txt",
        },
        required_xgboost_version=cfg["models"]["xgboost"]["required_version"],
        **cfg,
    )
