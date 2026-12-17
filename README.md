# ASHP Noise Annoyance Prediction

Research code accompanying **A Multimodal Deep Learning Framework for
Predicting Air Source Heat Pump Noise Annoyance**, by V. Acun and A. J. Torija.

The framework combines frozen EfficientAT audio embeddings with structured
predictors from two listening studies (D1 and D2). It compares Audio-Only,
Tabular-Only, Hybrid Concat, and Hybrid Gated regressors using participant-grouped
cross-validation. Arousal and Valence are available in D2 only; missing values
are represented by neutral zeros after scaling, with observation flags.

This is a curated source snapshot prepared for publication. It includes the
modelling pipeline and statistical analyses. Original participant records,
recordings, pretrained weights, trained checkpoints, manuscript drafts, and
plot-generation scripts are not distributed here. The complete manuscript
experiments have not been rerun as part of packaging this snapshot.

## Installation

Use **Python 3.11**. The reference working environment uses Python 3.11.9 and
PyTorch 2.5.1 with CUDA 12.1. A CPU can run the synthetic checks and training.

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell: `.\.venv\Scripts\Activate.ps1`

Linux/macOS: `source .venv/bin/activate`

For CPU installation on Windows/Linux:

```bash
python -m pip install torch==2.5.1 torchaudio==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

For the reference CUDA 12.1 installation, replace the index URL with
`https://download.pytorch.org/whl/cu121`. For other platforms consult the
[official PyTorch version-specific instructions](https://pytorch.org/get-started/previous-versions/#v251).
The requirements preserve the direct dependency versions from the working
environment; unrelated notebook and plotting packages have been omitted.

Only embedding extraction needs an additional
[EfficientAT checkout](https://github.com/fschmid56/EfficientAT/tree/a425fdce92572e602a1d5634799bd9f1f2efa806):

```bash
git clone https://github.com/fschmid56/EfficientAT.git EfficientAT
git -C EfficientAT checkout a425fdce92572e602a1d5634799bd9f1f2efa806
```

This pins the upstream revision present in the research workspace. The
extractor downloads `mn10_as` weights on first use; an internet connection is
needed for that step. Existing cached embeddings can be used without cloning
EfficientAT or downloading weights.

## Run the Pipeline

1. Obtain the study inputs separately. See [data requirements](docs/DATA.md).
   Place the curated source workbooks in `Data/` and the corresponding audio
   in `Audio/`.
2. Harmonize the source tables:

   ```bash
   python harmonize_datasets.py
   ```

3. Check audio coverage, then extract embeddings:

   ```bash
   python extract_embeddings_efficientat.py --dry-run
   python extract_embeddings_efficientat.py --model mn10_as
   ```

   Alternate audio folders can be supplied using `--d1-audio-dir` and
   `--d2-audio-dir`. The extractor converts audio to mono, resamples to 32 kHz,
   and trims or pads each supplied clip to 10 seconds. It does not split full
   20-second recordings: supply the prepared D2 segments described in the data
   guide. Skip extraction when matching cached embeddings are already available.

4. Train the four architectures with the final common predictor set:

   ```bash
   python train_all_combined.py --all --feature-config all_demog_site
   ```

5. Summarize the generated metrics:

   ```bash
   python summarize_combined_results.py --prefix Combined_D1_D2_EffAT_v4_mixup
   ```

For the manuscript ablations, statistical analyses, output interpretation, and
reproducibility limitations, see [reproduction instructions](docs/REPRODUCIBILITY.md).

## Check the Code Without Study Data

```bash
python -m unittest discover -s tests -v
```

The checks use temporary, synthetic records and embeddings, including a small
training run of each architecture. They require neither study data nor the
EfficientAT checkout or model download. They validate execution and important
data-handling rules, not the numerical results reported in the manuscript.

## Files

| File | Purpose |
| --- | --- |
| `harmonize_datasets.py` | Map the curated D1/D2 workbooks into a common schema |
| `extract_embeddings_efficientat.py` | Preprocess supplied clips and cache frozen audio embeddings |
| `datasets_combined_EffAT.py` | Load embeddings, scale features, and construct missingness masks |
| `baseline_models.py` | Define the four regression architectures |
| `config_combined.py` | Select feature sets, paths, and hyperparameters |
| `train_all_combined.py` | Train with grouped folds and save validation metrics |
| `summarize_combined_results.py` | Export aggregate CSV and Markdown summaries |
| `collinearity_comparison_paper.py` | Export correlations, VIFs, and statistical tables |
| `diagnose_tonality.py` | Run the supplementary tonality/redundancy screening |
| `generate_neural_cv_folds.py` | Recreate the participant-grouped fold assignments locally |
| `R/` | Run the sound-level regression, mixed-effects benchmark, and operating-condition analysis |
| `SOURCE_MANIFEST.json` | Record original and packaged source checksums |

## Data, License, and Citation

Participant data are confidential and cannot be shared. The repository
provides analysis code and synthetic tests. The study analyses require
locally available, authorised inputs. For questions about the code, contact
**Volkan Acun, V.Acun@salford.ac.uk**.

The original code in this package is licensed under the [MIT License](LICENSE).
EfficientAT and downloaded weights remain subject to their upstream terms;
see [third-party notices](THIRD_PARTY_NOTICES.md).

Use [CITATION.cff](CITATION.cff) for the software citation. The manuscript title
is provided above; no journal DOI or publication status is asserted here.
