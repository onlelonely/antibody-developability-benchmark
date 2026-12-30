"""Fixed post hoc sensitivity analysis of benchmark Ridge."""

# ruff: noqa: E402
import argparse
import hashlib
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.evaluation_contract import load_stage_a_contract
from src.models.evaluation_data import load_benchmark_dataset
from src.models.evaluation_preprocessing import (
    _fit_numeric_block,
    stable_seed,
    validate_dataset_keys,
)
from src.models.evaluation_protocol import _assert_train_test_disjoint, _fold_indices
from src.models.evaluation_statistics import draw_group_bootstrap_samples

PROTOCOL = ROOT / "README.md"
BASE = {
    "dummy": "mean_only",
    "P1": "physicochemical",
    "W1": "esm2_pca25",
    "P1_W1": "physicochemical_esm2",
}
PENALTIES = [(1, 1), (1, 100), (100, 100)]
STANDARDIZED = {"Titer", "SMAC", "HIC", "PR_CHO"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rescale(train, test):
    """Match the original sum of variances, retaining relative variance."""
    scale = np.sqrt(25 / train.astype(float).var(axis=0).sum())
    return train * scale, test * scale


def chain_blocks(matrix, train, test, seed):
    impute = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = StandardScaler()
    x = scaler.fit_transform(impute.fit_transform(matrix[train]))
    z = scaler.transform(impute.transform(matrix[test]))
    pca = PCA(n_components=25, svd_solver="randomized", random_state=seed)
    a, b = pca.fit_transform(x), pca.transform(z)
    post = StandardScaler()
    blocks = {
        "W": (post.fit_transform(a), post.transform(b)),
        "U": rescale(a, b),
        "F": rescale(x, z),
    }
    return blocks, float(pca.explained_variance_ratio_.sum())


def ridge(y, *terms):
    train, test = [
        np.concatenate(
            [pair[i].astype(float) / np.sqrt(alpha) for pair, alpha in terms], axis=1
        )
        for i in (0, 1)
    ]
    return Ridge(alpha=1.0).fit(train, y).predict(test)


def predict_fold(c, d, assay, fold, train, test):
    y = d.labels.loc[train, assay].to_numpy(dtype=float)
    p = _fit_numeric_block(
        d.features.physicochemical, train, test, block="physicochemical"
    )[:2]
    audit = {
        "scope": d.scope,
        "assay": assay,
        "fold": fold,
        "n_train": len(train),
        "n_test": len(test),
    }
    chains = []
    for block in ("esm2_vh", "esm2_vl"):
        seed = stable_seed(c.seed, d.scope, assay, fold, block)
        chain, fraction = chain_blocks(getattr(d.features, block), train, test, seed)
        chains.append(chain)
        audit[block + "_seed"] = seed
        audit[block + "_variance_fraction"] = fraction
    result = {"dummy": np.full(len(test), y.mean())}
    for a in (1, 100):
        result[f"P{a}"] = ridge(y, (p, a))
    for name in "WUF":
        e = tuple(np.column_stack([chain[name][i] for chain in chains]) for i in (0, 1))
        for b in (1, 100):
            result[f"{name}{b}"] = ridge(y, (e, b))
        for a, b in PENALTIES:
            result[f"P{a}_{name}{b}"] = ridge(y, (p, a), (e, b))
    return result, audit


def verify(frame, original):
    """Fail closed on key drift or failure to reproduce any of four OOF anchors."""
    keys = ["antibody_id", "cv_group_id", "outer_fold"]
    errors = {}
    for arm, feature in BASE.items():
        ref = original[
            original.feature_set.eq(feature)
            & original.model_family.eq("dummy" if arm == "dummy" else "ridge")
        ]
        if len(ref) != len(frame):
            raise ValueError("OOF coverage drift")
        paired = frame.merge(
            ref[keys + ["y_true", "y_pred"]], on=keys, how="left", validate="1:1"
        )
        np.testing.assert_allclose(
            paired.y_true_x, paired.y_true_y, rtol=0, atol=1e-12, equal_nan=False
        )
        np.testing.assert_allclose(
            paired[arm], paired.y_pred, rtol=1e-6, atol=1e-6, equal_nan=False
        )
        errors[arm] = float(abs(paired[arm] - paired.y_pred).max())
    return errors


def weighted_ranks(x, counts):
    """Midranks for an expanded bootstrap sample, offset by a constant 0.5."""
    _, index = np.unique(x, return_inverse=True)
    weights = np.zeros((len(counts), index.max() + 1))
    np.add.at(weights.T, index, counts.T)
    ranks = (weights.cumsum(axis=1) - weights / 2)[:, index]
    return ranks - counts.sum(axis=1, keepdims=True) / 2


def statistics(frame, arms, samples):
    # Row zero is the observed sample. Other rows count duplicated antibodies.
    n = len(frame)
    counts = np.vstack([np.ones(n), *[np.bincount(s, minlength=n) for s in samples]])
    y = frame.y_true.to_numpy()
    ry = weighted_ranks(y, counts)
    wry = counts * ry
    yy = (wry * ry).sum(axis=1)
    stats = {}
    for arm in arms:
        x = frame[arm].to_numpy()
        rx = weighted_ranks(x, counts)
        denom = np.sqrt(yy * (counts * rx * rx).sum(axis=1))
        rho = np.divide(
            (wry * rx).sum(axis=1),
            denom,
            out=np.full(len(counts), np.nan),
            where=denom > 0,
        )
        rmse = np.sqrt((counts * (y - x) ** 2).sum(axis=1) / counts.sum(axis=1))
        stats[arm] = (rho, rmse)
    return stats


def contrasts():
    yield "P100", "P1", "P_shrink"
    for k in "WUF":
        for a, b in PENALTIES:
            joint = f"P{a}_{k}{b}"
            yield joint, f"P{a}", "add_E"
            yield joint, f"{k}{b}", "add_P"
        yield f"P1_{k}100", f"P1_{k}1", "E_shrink"
        yield f"P100_{k}100", f"P1_{k}1", "common_shrink"
        yield f"{k}100", f"{k}1", "solo_shrink"
    for old, new, role in (
        ("W", "U", "remove_post_scaling"),
        ("U", "F", "remove_truncation"),
    ):
        for a, b in PENALTIES:
            yield f"P{a}_{new}{b}", f"P{a}_{old}{b}", role
        for b in (1, 100):
            yield f"{new}{b}", f"{old}{b}", role
    yield "P100_F100", "P1_W1", "main_vs_original"


def interval(name, values):
    valid = values[1:][np.isfinite(values[1:])]
    lo, hi = np.percentile(valid, [2.5, 97.5]) if len(valid) else (np.nan, np.nan)
    return {
        name: values[0],
        name + "_lo": lo,
        name + "_hi": hi,
        name + "_valid": len(valid),
    }


def summarize(frame, arms, c, scope, assay):
    samples = draw_group_bootstrap_samples(
        frame.cv_group_id,
        resamples=c.bootstrap_resamples,
        seed=c.seed,
        evaluation_id=f"esm_ablation|{scope}|{assay}",
    )
    stats = statistics(frame, arms, samples)
    meta = dict(
        scope=scope,
        assay=assay,
        rows=len(frame),
        groups=frame.cv_group_id.nunique(),
        pre_split_standardized=scope == "v2_group_disjoint" and assay in STANDARDIZED,
        unit="connected_component"
        if scope == "v2_group_disjoint"
        else "singleton_antibody",
    )
    metrics, paired = [], []
    for arm, (rho, rmse) in stats.items():
        row = {
            **meta,
            "arm": arm,
            **interval("rho", rho),
            **interval("rmse", rmse),
            "rmse_ratio": rmse[0] / stats["dummy"][1][0],
        }
        row["screen"] = row["rho_lo"] > 0 and row["rmse_ratio"] < 1
        metrics.append(row)
    for arm, ref, role in contrasts():
        paired.append(
            {
                **meta,
                "arm": arm,
                "reference": ref,
                "role": role,
                **interval("d_rho", stats[arm][0] - stats[ref][0]),
                **interval("d_rmse", stats[arm][1] - stats[ref][1]),
            }
        )
    for row in metrics:
        lows = [
            r["d_rho_lo"]
            for r in paired
            if r["arm"] == row["arm"] and r["role"] in ("add_E", "add_P")
        ]
        if lows:
            row["strict_rank"] = len(lows) == 2 and all(x > 0 for x in lows)
    return metrics, paired


def run(out):
    c = load_stage_a_contract(ROOT / "configs/paths.yaml")
    if (
        c.seed,
        c.outer_folds,
        c.bootstrap_resamples,
        c.feature_sets["esm2_pca25"]["pca_components"],
    ) != (42, 5, 2000, 25):
        raise ValueError("benchmark settings drift")
    files = [
        PROTOCOL,
        Path(__file__).resolve(),
        c.config_path,
        c.outputs["corrected_oof_predictions"],
        c.outputs["evaluation_protocol"],
        *(p for ds in c.datasets.values() for p in ds.paths.values()),
        *sorted((ROOT / "src/models").glob("evaluation_*.py")),
    ]
    inputs = {str(p.relative_to(ROOT)): digest(p) for p in files}
    protocol = c.outputs["evaluation_protocol"].read_text()
    for ds in c.datasets.values():
        for p in ds.paths.values():
            if f"path={p.relative_to(ROOT)}; sha256={digest(p)};" not in protocol:
                raise ValueError(f"Input differs from benchmark: {p.name}")
    original = pd.read_parquet(c.outputs["corrected_oof_predictions"])
    all_oof, audits, metrics, deltas, checks = [], [], [], [], []
    for scope in ("v2_group_disjoint", "gdpa1_official"):
        d = load_benchmark_dataset(c, scope)
        validate_dataset_keys(d, c.outer_folds)
        for assay in c.assays:
            eligible = d.eligibility[assay].to_numpy(dtype=bool)
            parts = []
            for fold in range(c.outer_folds):
                train, test = _fold_indices(d, eligible, fold)
                _assert_train_test_disjoint(d, train, test)
                preds, record = predict_fold(c, d, assay, fold, train, test)
                audits.append(record)
                parts.append(
                    pd.DataFrame(
                        dict(
                            scope=scope,
                            assay=assay,
                            antibody_id=d.antibody_ids.iloc[test]
                            .astype(str)
                            .to_numpy(),
                            cv_group_id=d.cv_group_ids.iloc[test]
                            .astype(str)
                            .to_numpy(),
                            outer_fold=fold,
                            y_true=d.labels.loc[test, assay].to_numpy(dtype=float),
                            **preds,
                        )
                    )
                )
            frame = pd.concat(parts).sort_values("antibody_id").reset_index(drop=True)
            if (
                len(preds) != 18
                or not np.isfinite(frame[list(preds)]).all().all()
                or frame.antibody_id.duplicated().any()
            ):
                raise ValueError("Incomplete OOF predictions")
            ref = original[original.dataset_scope.eq(scope) & original.assay.eq(assay)]
            errors = verify(frame, ref)
            checks.append(dict(scope=scope, assay=assay, rows=len(frame), **errors))
            rows, pairs = summarize(frame, list(preds), c, scope, assay)
            metrics.extend(rows)
            deltas.extend(pairs)
            all_oof.append(frame)
            print(
                scope,
                assay,
                len(frame),
                "max anchor difference",
                max(errors.values()),
                flush=True,
            )
    if any(digest(p) != inputs[str(p.relative_to(ROOT))] for p in files):
        raise RuntimeError("Input changed during execution")
    out.mkdir(parents=True, exist_ok=False)
    pd.concat(all_oof, ignore_index=True).to_parquet(out / "oof.parquet", index=False)
    for filename, rows in [
        ("metrics", metrics),
        ("paired", deltas),
        ("folds", audits),
        ("parity", checks),
    ]:
        pd.DataFrame(rows).to_csv(out / (filename + ".csv"), index=False)
    manifest = dict(
        status="post_hoc_exploratory",
        inputs=inputs,
        seed=c.seed,
        checkpoint=c.esm_checkpoint,
        resamples=c.bootstrap_resamples,
        python=platform.python_version(),
        machine=platform.machine(),
        packages={
            k: version(k)
            for k in ["numpy", "pandas", "scipy", "scikit-learn", "pyarrow"]
        },
        command="python scripts/run_esm_ablation.py --output " + str(out),
        outputs={p.name: digest(p) for p in sorted(out.iterdir())},
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    run(args.output)
