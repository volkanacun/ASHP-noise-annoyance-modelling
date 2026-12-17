# Package Validation

Prepared and checked on **20 November 2026** in the existing Windows research
environment, using Python 3.11.9. This records package checks, not a rerun of
the manuscript experiments.

## Checks Performed

- **19 synthetic tests passed** with
  `python -m unittest discover -s tests -v`.
- All four regressors completed a two-fold, one-epoch CPU training exercise
  with synthetic 960-dimensional cached embeddings. Checkpoints, per-fold
  metrics, pooled predictions, gate weights, and CSV/Markdown summaries were
  generated and checked in temporary directories.
- A complete synthetic D1/D2 harmonization generated the columns required by
  the final feature configuration. Separate checks covered source column
  mappings, control exclusion, and site reference encoding.
- Collinearity and tonality command entry points produced their statistical
  outputs from synthetic data without plotting dependencies.
- Dataset checks covered observed-only emotional scaling, validation reuse
  of training scalers, missing-embedding policies, and D2 segment averaging.
- Audio checks covered stereo-to-mono conversion, resampling, padding,
  workbook-name cache mapping, ambiguous matches, and D1/D2 stem collisions.
- An integration check loaded the pinned local EfficientAT checkout and
  existing `mn10_as` weights, preprocessed a temporary synthetic WAV file, and
  produced a finite embedding of shape `(1, 960)`. No weights were copied
  into this repository and no new download was needed for this check.
- The current study workbook was inspected read-only for schema compatibility:
  23,160 rows (D1: 21,060; D2: 2,100), all required final-configuration columns
  present, and no observed D1 Arousal/Valence values. No rows were copied.
- Python AST comparison (excluding docstrings) confirmed that the dataset implementation and the
  core metrics, MixUp, training, and evaluation functions match the original
  working sources. Documented packaging changes are listed in the reproduction
  guide and original/packaged checksums are in `SOURCE_MANIFEST.json`.

## Reference Dependency Versions

```text
Python 3.11.9
torch 2.5.1+cu121
torchaudio 2.5.1+cu121
torchvision 0.20.1+cu121
numpy 2.3.5
pandas 3.0.0
scikit-learn 1.8.0
scipy 1.17.0
openpyxl 3.1.5
soundfile 0.13.1
tqdm 4.67.3
```

The requirements specify matching public PyTorch versions without a CUDA
suffix so that the CPU/CUDA wheel selection can be made during installation.

## Limits

Full training on the original study data, numerical recovery of historical
manuscript results, and a fresh isolated dependency installation were not
performed. The CPU workflow is supplied for future GitHub Actions execution;
it has not run on GitHub as part of this local preparation. Original acoustic
descriptor calculation and stimulus preparation are not included. See
`docs/DATA.md` and `docs/REPRODUCIBILITY.md` for scope and protocol limitations.

## December 2026 Revision Checks

- All 19 Python synthetic tests passed from a clean copy of the release files.
- The locally regenerated fold assignments matched the original assignments
  for all 320 participants across 23,160 responses.
- The three R analyses ran with authorised local inputs in R 4.5.3 and
  reproduced ten saved result tables to floating-point precision. The
  sound-level regression also ran with no neural prediction files present.
- The expanded acoustic configuration is included for reruns. Its saved
  study result was checked against the manuscript. Full neural training and
  feature extraction were outside the December validation.
