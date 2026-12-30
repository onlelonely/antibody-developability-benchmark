"""Recompute the reported screening counts from aggregate results without dependencies."""

import csv
import hashlib
from collections import defaultdict
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(prefix, n):
    (path,) = (ROOT / "results").glob(prefix + "*.csv")
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != n:
        raise ValueError(f"{path.name} has {len(rows)} rows, expected {n}")
    return rows


def check(ok, label):
    if not ok:
        raise ValueError(label)


def primary():
    metrics = defaultdict(dict)
    for row in read("pooled_metrics", 702):
        metrics[row["evaluation_id"]][row["metric_name"]] = row
    passed = defaultdict(set)
    ranked = 0
    for row in read("table2_", 26):
        scope, assay = row["dataset_scope"], row["assay"]
        prefix = f"{scope}|{assay}|"
        ids = [i for i in metrics if i.startswith(prefix) and "|dummy|" not in i]
        check(len(ids) == 8, prefix)
        selected = min(
            ids, key=lambda i: (-float(metrics[i]["spearman_rho"]["metric_value"]), i)
        )
        check(selected == row["evaluation_id"], selected)
        corr = metrics[selected]["spearman_rho"]
        error = float(metrics[selected]["rmse"]["metric_value"])
        mean = float(metrics[prefix + "dummy|mean_only"]["rmse"]["metric_value"])
        for key, value in [
            ("spearman_rho", corr["metric_value"]),
            ("spearman_ci_low", corr["ci_low"]),
            ("spearman_ci_high", corr["ci_high"]),
            ("rmse", error),
            ("mean_dummy_rmse", mean),
        ]:
            check(isclose(float(row[key]), float(value), abs_tol=1e-12), selected + key)
        rank = float(corr["ci_low"]) > 0
        ranked += rank
        both = rank and error < mean
        check(str(both) == row["signal_gate"], selected)
        if both:
            passed[scope].add(assay)
        if scope == "v2_group_disjoint" and assay == "HAC":
            print(
                f"HAC: rho {float(corr['metric_value']):.3f}, RMSE reduction {1 - error / mean:.1%}"
            )
    shared = set.intersection(*passed.values())
    check(
        (ranked, sum(map(len, passed.values())), len(shared)) == (20, 10, 4),
        "primary counts",
    )
    print("Selected: 20/26 rank, 10/26 both. Shared:", sorted(shared))
    folds = [
        r
        for r in read("fold_assignment_summary", 71)
        if r["row_type"] == "fold_overview"
    ]
    check(
        [int(float(r["paired_row_count"])) for r in folds] == [99, 155, 158, 57, 246],
        "fold sizes",
    )


def contrasts():
    rows = read("representation_deltas", 156)
    c = [r for r in rows if r["gate_role"] == "complementarity"]
    pos = sum(float(r["ci_low"]) > 0 for r in c)
    neg = sum(float(r["ci_high"]) < 0 for r in c)
    check((len(c), pos, neg) == (104, 8, 5), "paired interval signs")
    for row in read("tableS2", 52):
        pairs = [
            r
            for r in c
            if all(r[k] == row[k] for k in ("dataset_scope", "assay", "model_family"))
        ]
        check(
            len(pairs) == 2
            and not all(float(r["ci_low"]) > 0 for r in pairs)
            and row["strict_complementarity"] == "False",
            "joint comparison",
        )
        for r in pairs:
            name = (
                "physchem"
                if r["reference_feature_set"] == "physicochemical"
                else "esm2"
            )
            for k in ("ci_low", "ci_high"):
                check(
                    abs(float(r[k]) - float(row[f"vs_{name}_{k}"])) <= 0.00005001,
                    "S2 interval",
                )
    tap = [r for r in rows if r["gate_role"] == "tap_increment"]
    check(
        len(tap) == 52 and sum(float(r["ci_low"]) > 0 for r in tap) == 1,
        "TAP contrasts",
    )
    print(
        "Constituent intervals: 8 positive, 91 contain zero, 5 negative. Both 0/52. TAP 1/52."
    )


def exploratory():
    metrics = read("tableS5", 468)
    pairs = read("tableS6", 1014)
    for scope, counts, n in [
        ("v2_group_disjoint", [3, 6, 9, 9], 1),
        ("gdpa1_official", [5, 7, 8, 8], 6),
    ]:
        rows = [r for r in metrics if r["scope"] == scope]

        def passes(r):
            return float(r["rho_lo"]) > 0 and float(r["rmse_ratio"]) < 1

        check(all(str(passes(r)) == r["screen"] for r in rows), "S5 screening")
        observed = [
            sum(passes(r) for r in rows if r["arm"] == a)
            for a in ["W1", "W100", "U100", "F100"]
        ]
        check(observed == counts, "ESM counts")
        strict = []
        for r in rows:
            if "_" not in r["arm"]:
                continue
            lows = [
                float(p["d_rho_lo"])
                for p in pairs
                if p["scope"] == scope
                and p["assay"] == r["assay"]
                and p["arm"] == r["arm"]
                and p["role"] in ("add_E", "add_P")
            ]
            check(
                len(lows) == 2 and str(min(lows) > 0) == r["strict_rank"],
                "S6 paired bounds",
            )
            strict.append(min(lows) > 0)
        check((len(strict), sum(strict)) == (117, n), "post hoc contrasts")
        print(scope, "W1/W100/U100/F100:", observed, "strict:", n, "/ 117")


def external():
    competition = read("competition", 70)
    for group, total, rank in [
        ("fitted", 55, 43),
        ("descriptor", 10, 9),
        ("floor", 5, 0),
    ]:
        rows = [r for r in competition if r["model_class"] == group]
        ranked = [r for r in rows if float(r["spearman_ci_low"]) > 0]
        check((len(rows), len(ranked)) == (total, rank), group)
        if group == "fitted":
            check(sum(float(r["rmse_ratio"]) < 1 for r in ranked) == 37, group)
    print("Supervised GDPa1 comparisons: 43/55 rank, 37/55 both.")
    for cohort, expected in [("full", [5, 1, 0, 6]), ("unlinked", [2, 2, 1, 7])]:
        flags = [
            (r["rank_pass"] == "True", r["error_pass"] == "True")
            for r in read("panel_passes", 24)
            if r["population"] == cohort
        ]
        counts = [
            flags.count(pair)
            for pair in [(True, False), (False, True), (True, True), (False, False)]
        ]
        check(counts == expected, cohort)
        print("GDPa3", cohort, "rank only / error only / both / neither:", counts)


if __name__ == "__main__":
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, file = line.split("  ", 1)
        check(hashlib.sha256((ROOT / file).read_bytes()).hexdigest() == digest, file)
    primary()
    contrasts()
    exploratory()
    external()
