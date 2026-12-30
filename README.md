# Human antibody developability benchmark

Which assays support both ranking antibodies and estimating their measured values? This benchmark tests both questions on the same held-out predictions. Four assays met both criteria in two overlapping internal analyses — heparin affinity chromatography, CHO and ovalbumin polyreactivity, and AC-SINS at pH 7.4.

## Verify the findings

Run the following in the repository root with Python 3.11. No downloads or third-party packages are needed for this step.

```sh
python verify.py
```

The script checks file hashes, selects the highest pooled Spearman correlation among eight candidates per assay and evaluation setting, breaks ties by evaluation ID, and checks the selected estimates against the supplied tables. Ranking requires a positive lower 95% bootstrap bound. The error criterion requires lower RMSE than the training-fold mean predictor.

| Analysis | What the script checks | Files under results/ |
|---|---|---|
| 13 assays in each of two settings | 20 of 26 selected models passed ranking and 10 passed both criteria | pooled_metrics.csv, table2_selected_assay_results_v2.csv (Table 1 and S1), fold_assignment_summary.csv |
| Paired comparisons | 8 positive, 91 zero-containing and 5 negative intervals. No combination improved on both constituents in 52 tests. Adding TAP-inspired features improved ranking in 1 of 52 comparisons | representation_deltas.csv, tableS2_strict_complementarity_by_group.csv |
| Published GDPa1 predictions | 43 of 55 supervised comparisons passed ranking and 37 passed both | competition.csv (S3) |
| Blinded GDPa3 panel | 0 of 12 assays passed both on the full panel and 1 of 12 on the overlapping unlinked subset | panel_passes.csv (S4, assay-level decisions only) |
| Exploratory Ridge analysis | Primary ESM-2 counts of 3, 6, 9 and 9 across four settings. One of 117 combinations improved ranking over both inputs | tableS5_esm_ridge_metrics.csv, tableS6_esm_ridge_contrasts.csv, esm_folds.csv |

The script recomputes decisions from aggregate estimates. For GDPa3 it counts reported pass flags. It cannot reconstruct individual predictions or fit models from these summaries.

## Evaluate prepared inputs

The optional evaluation scripts start with prepared, aligned inputs. Obtaining the measurements, harmonizing endpoints, constructing folds and computing descriptors and embeddings are separate upstream steps. The repository does not distribute the prepared files. See [FLAb2](https://doi.org/10.1016/j.patter.2026.101713), [GDPa1](https://doi.org/10.1080/19420862.2025.2593055) and [competition baselines](https://github.com/ginkgobioworks/abdev-benchmark) for source information. GDPa3 requires separate access from Ginkgo Datapoints and is not used by these scripts.

Use Python 3.11.15 and the pinned packages. The paths, column keys, model parameters and checkpoint are in [configs/paths.yaml](configs/paths.yaml). Compare local files with [configs/inputs.sha256](configs/inputs.sha256) to check for byte identity with the analysis inputs. Re-encoding tables can change their hashes.

* The primary table contains one row per paired antibody, group and fold identifiers, and a numeric column and selection status for each assay. A selected status begins with `selected:` followed by a JSON pair containing the endpoint triple and source label. The manifest aligns feature rows by antibody ID and records the checkpoint, embedding dimension and seed.
* GDPa1 uses the supplied hierarchical cluster fold, observed assay columns and separate descriptor tables. Both settings use 70 physicochemical and 20 TAP-inspired columns and two aligned arrays of 1,280 mean-pooled ESM-2 coordinates per antibody, one per chain. The loaders in [src/models](src/models) validate the schemas and row order.
* The two settings share antibodies. The primary analysis holds connected groups together and resamples groups. GDPa1 uses individual antibodies for resampling. The primary Titer, SMAC, HIC and PR_CHO outcomes were standardized within source and endpoint before splitting. Intervals do not adjust for selection or multiple comparisons.

```sh
python -m pip install -r requirements.txt
python scripts/run_benchmark.py
python scripts/run_esm_ablation.py --output work/exploratory
```

The first script fits the mean, Ridge and XGBoost baselines with training-fold feature transforms, pools predictions and computes paired contrasts with 2,000 resamples and seed 42. It saves predictions, metrics, contrasts and input hashes under `work/primary/`. The second checks input identity and prediction agreement for the reference settings, then runs the prespecified grid of the post hoc analysis. Use fresh output directories. Keep all row-level outputs local.

In S5 and S6, P denotes physicochemical descriptors. W standardizes 25 principal components separately per chain. U keeps their relative variances. F uses all standardized embedding coordinates. U and F rescale each chain to total training variance 25. Numeric suffixes give Ridge penalties. These exploratory results do not change the original selections and were not tested on GDPa3.

The [MIT license](LICENSE) covers code and documentation. Source datasets remain subject to their providers' terms.
