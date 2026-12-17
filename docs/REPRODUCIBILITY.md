# Reproduction Guide

## Scope of This Snapshot

The package contains the active EfficientAT pipeline from the working tree,
including manuscript-related changes that were not committed in the original
repository. `SOURCE_MANIFEST.json` records original and packaged file hashes
and the upstream EfficientAT revision. It does not include the old Git history.

The manuscript inspected during packaging is titled **A Multimodal Deep
Learning Framework for Predicting Air Source Heat Pump Noise Annoyance**.
Its final common predictor set is PA + ambient background level (ABN) +
socio-demographic + site/contextual variables (`all_demog_site`).

Saved manuscript figure scripts refer to `Combined_D1_D2_EffAT_v3_mixup`
results, whereas the current working configuration names new experiments
`Combined_D1_D2_EffAT_v4_mixup`. This package preserves the current `v4` label
and numerical training settings. A name is not evidence that two experiments
are identical. No claim is made that this snapshot alone recovers every
historical random state, input revision, or numerical manuscript result.

## Manuscript Feature Conditions

| Manuscript condition | CLI feature configuration | Common feature count |
| --- | --- | --- |
| SPL | `level_a_only` | 1 |
| PA only | `pa_only` | 1 |
| PA + seven acoustic descriptors (Tabular-Only) | `r2c3_full_acoustic` | 8 |
| PA + ABN + socio-demographic | `all_demog` | 11 |
| PA + ABN + socio-demographic + site/contextual | `all_demog_site` | 20 |

All tabular and hybrid conditions additionally receive two masked emotional
values and two observation flags. Consequently, "PA only" means PA is the
only *common* predictor, not that the D2 model lacks Arousal and Valence.
Audio-Only receives no tabular predictors.

After following README.md and the data guide, run all four architectures for
each manuscript condition:

```bash
python train_all_combined.py --all --feature-config level_a_only
python train_all_combined.py --all --feature-config pa_only
python train_all_combined.py --all --feature-config all_demog
python train_all_combined.py --all --feature-config all_demog_site
python summarize_combined_results.py --prefix Combined_D1_D2_EffAT_v4_mixup
```

Each command starts a fresh process with seed 42, followed by the original
model order (audio, tabular, concatenated, gated). Audio-Only is trained in
every command to preserve that order, even though it has no tabular inputs.
For the manuscript's independently reported Audio-Only baseline, consult the
`PA_ONLY` condition. Do not choose the best Audio-Only rerun after inspection.
These commands define a documented rerun, not a reconstruction of the
unrecorded historical launch sequence.

The CLI also accepts `--feature-configs` for sequential conditions in one
process, or `--models` for selected architectures. Those choices advance
the shared random generator differently and can produce different results.
Other configured feature sets are retained for sensitivity/exploratory work;
`--feature-configs all` goes beyond the manuscript's core conditions.

The expanded acoustic ablation adds A-weighted sound level, ABN, loudness,
sharpness, roughness, fluctuation strength, and tonality to PA. Run it as a
separate Tabular-Only job:

```bash
python train_all_combined.py --models tabular_only --feature-config r2c3_full_acoustic
```

## Training Protocol and Interpretation

| Setting | Value |
| --- | --- |
| Frozen audio extractor | EfficientAT `mn10_as`, 960-dimensional embeddings |
| Audio input | Mono, 32 kHz, 10 seconds per supplied clip |
| Mel preprocessing | 128 bins; window 800 samples; hop 320 samples |
| Cross-validation | 5-fold GroupKFold, grouped on `Universal_ID` |
| Optimizer and objective | AdamW, learning rate 0.0001, mean squared error |
| Batch / hidden dimension / dropout | 16 / 64 / 0.3 |
| Epoch limit / early-stopping patience | 100 / 15 |
| Random seed | 42 (NumPy and PyTorch, at module initialization) |
| MixUp | Training only; probability 0.5; beta alpha 0.4 |
| MixUp pairing | Within D1 or within D2; continuous tabular values only |

The implementation folds each sampled MixUp coefficient with
`max(lambda, 1 - lambda)` and leaves categorical fields and mask flags intact.
Continuous common features and observed emotional responses are standardized
from training-fold data only; the learned scaler is reused on validation data.

The held-out fold is used for both early stopping and reporting. There is no
additional nested validation split or independent test set in this pipeline.
Participant grouping assesses unfamiliar listeners, not unfamiliar recordings
or sites. D1/D2 performance differences do not isolate a causal emotional
response effect because study design and predictor availability also differ.

The package preserves the original training and evaluation procedure. It does
not enforce deterministic GPU kernels, reseed separately per model/fold, or
save the fitted scaler in each checkpoint. Data revisions, package versions,
hardware, model ordering, and launch sequence can affect reproduced numbers.

## Statistical Analyses

```bash
python collinearity_comparison_paper.py
python diagnose_tonality.py
```

The collinearity script exports correlations, VIFs, Markdown summaries, and
LaTeX statistical tables. Heatmap rendering has been removed from this copy.
The tonality script exports supplementary screening tables and a report; it
is not another neural-network architecture used in the main comparison.
Neither analysis requires plotting packages.

### Revision analyses in R

Run these commands from the repository root using the authorised workbook and
Python dependencies documented above. The reference R version is 4.5.3. Install
the R dependencies once:

```r
install.packages(c("readxl", "dplyr", "jsonlite", "lme4", "ggplot2"))
```

```bash
python generate_neural_cv_folds.py
Rscript --vanilla R/laeq_only_regression.R
Rscript --vanilla R/acta_fusion_LMM.R
Rscript --vanilla R/operating_condition_analysis.R
```

The fold generator uses the combined workbook's row order and the same
five-fold split as neural training. It requires the complete shared cohort
used for the final neural configuration and the sound-level benchmark.

- `laeq_only_regression.R` fits ordinary least squares with an intercept and
  A-weighted equivalent sound level as its sole predictor. Its optional neural
  comparison uses Tabular-Only results from the SPL and PA runs and Hybrid
  Concat from the final configuration. Run all three neural configurations to
  produce the comparison, or run the regression with none of those result files.
- `acta_fusion_LMM.R` reports held-out predictions from fixed effects alone
  and from fixed effects plus training-estimated stimulus intercepts. It
  excludes participant intercepts from both sets of predictions.
- `operating_condition_analysis.R` uses the two curated source workbooks and
  the final Tabular-Only and Hybrid Concat out-of-fold predictions. It checks
  the predictions against the workbook and reports errors by condition, stimulus,
  and fold.

Both prediction-dependent scripts default to the `v4` output prefix used in
this snapshot. Set `ASHP_NEURAL_RESULTS_PREFIX` to
`Results/Combined_D1_D2_EffAT_v3_mixup` when verifying locally retained original
runs. Use matching workbooks and prediction files. A newly trained model can
produce different predictions from the original runs.

Keep the generated fold CSV, per-response predictions, and fitted mixed-model
objects local. They contain participant identifiers, observations, or fitted
participant effects. The repository ignores the `Data/` and `Results/` folders.

## Outputs

Each feature condition writes under
`Results/Combined_D1_D2_EffAT_v4_mixup_<FEATURE_SUFFIX>/`:

- `models/<model>_fold<N>.pth`: best validation-loss checkpoint for each fold.
- `metrics/<model>_combined_results.json`: per-fold, aggregate, and pooled
  validation metrics, predictions, dataset flags, and gated-model weights.

The summarizer writes CSV and Markdown under
`Results/combined_results_summary/`. `Overall_R2` and `Overall_RMSE` describe
pooled validation predictions. `Fold_Combined_R2_Mean`/`Std` and
`Fold_Combined_RMSE_Mean`/`Std` describe fold statistics, matching the
manuscript's mean-plus-standard-deviation convention. Do not interchange
pooled and fold-mean values.

Predictions are concatenated in fold-validation order, not original worksheet
order. The JSON does not record original row IDs. Checkpoints contain model
parameters but are not a complete inference bundle: recreate the matching
fold scaler and feature ordering to use them for later inference.

## Packaging Changes

- Retained nine active modelling/analysis scripts; excluded legacy PANNs
  training, internal notes, editor files, and plot-generation scripts.
- Kept hyperparameters, feature configurations, model layer definitions,
  grouping, scaling, and MixUp computations from the working tree.
- Corrected stale comments and model audio-dimension defaults to 960; training
  already supplied 960 explicitly, so the training architecture is unchanged.
- Removed hardcoded old-baseline and causal-emotion claims from console output,
  and replaced references to excluded plotting scripts with the summarizer.
- Deferred EfficientAT imports so extractor help and audio-coverage checks work
  without its checkout; allowed alternate audio folders via CLI arguments.
- Keyed extraction records by dataset and workbook stem, preventing collisions
  between D1/D2 names and ensuring D1 partial matches can be loaded later.
  Missing audio, ambiguous matches, and extraction failures now stop the run.
- Removed optional collinearity plotting and added fold RMSE summary columns.
- Added focused requirements, data documentation, MIT licensing, citation
  metadata, and synthetic tests. No study inputs or saved predictions were copied.

## Verification

Run `python -m unittest discover -s tests -v`. Tests cover masking and
train/validation scaling, segment aggregation, audio filename mapping,
embedding coverage, model outputs, dataset-specific MixUp, and a temporary
end-to-end training/summary run with synthetic inputs. They do not replace
running the full study with the original data. See `VALIDATION.md` for the
checks actually performed when this package was prepared.
