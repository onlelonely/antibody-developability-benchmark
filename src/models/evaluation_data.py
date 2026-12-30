"""Canonical benchmark dataset loaders for evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.models.evaluation_contract import StageAContract


@dataclass(frozen=True, slots=True)
class FeatureBlocks:
    """Feature matrices aligned to the canonical dataset row order."""

    physicochemical: pd.DataFrame
    tap: pd.DataFrame
    esm2_vh: np.ndarray
    esm2_vl: np.ndarray


@dataclass(frozen=True, slots=True)
class BenchmarkDataset:
    """Canonical in-memory benchmark dataset for one benchmark scope."""

    scope: str
    split_contract: str
    antibody_ids: pd.Series
    cv_group_ids: pd.Series
    folds: pd.Series
    labels: pd.DataFrame
    eligibility: pd.DataFrame
    provenance: pd.DataFrame
    features: FeatureBlocks


def load_benchmark_dataset(contract: StageAContract, scope: str) -> BenchmarkDataset:
    """Load and validate one canonical benchmark benchmark dataset."""

    from src.models.evaluation_data_loader import load_benchmark_dataset_impl

    return load_benchmark_dataset_impl(contract, scope)
