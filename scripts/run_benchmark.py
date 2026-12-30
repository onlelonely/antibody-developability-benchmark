"""Evaluate the two sets of prepared inputs defined in configs/paths.yaml."""

# ruff: noqa: E402
import hashlib
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.evaluation_contract import load_stage_a_contract
from src.models.evaluation_data import load_benchmark_dataset
from src.models.evaluation_protocol import run_stage_a_oof
from src.models.evaluation_statistics import summarize_oof_metrics
from src.models.evaluation_comparison import compute_representation_deltas


def main():
    contract = load_stage_a_contract(ROOT / "configs/paths.yaml")
    output = contract.outputs["corrected_oof_predictions"].parent
    if output.exists():
        raise FileExistsError(output)
    hashes = []
    for ds in contract.datasets.values():
        for path in ds.paths.values():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            hashes.append(f"path={path.relative_to(ROOT)}; sha256={digest};")
    predictions = pd.concat(
        [
            run_stage_a_oof(
                contract, load_benchmark_dataset(contract, scope)
            ).predictions
            for scope in contract.datasets
        ],
        ignore_index=True,
    )
    options = dict(bootstrap_resamples=contract.bootstrap_resamples, seed=contract.seed)
    metrics = summarize_oof_metrics(predictions, **options)
    deltas = compute_representation_deltas(predictions, **options)
    output.mkdir(parents=True, exist_ok=False)
    predictions.to_parquet(output / "oof.parquet", index=False)
    metrics.to_csv(output / "metrics.csv", index=False)
    deltas.to_csv(output / "representation_deltas.csv", index=False)
    (output / "inputs.txt").write_text("\n".join(hashes) + "\n")


if __name__ == "__main__":
    main()
