# Data Requirements

Participant data are confidential and cannot be shared. The paths below
describe the expected layout for researchers who already have authorised local
access to study inputs. The synthetic test suite runs without these inputs.

## Expected Layout

```text
Data/
  acta_fusion_d1_final.xlsx
  acta_fusion_d2_final.xlsx
  combined_dataset_final.xlsx       # produced by harmonize_datasets.py
  neural_cv_folds.csv                # produced locally for the R analyses
  embeddings_d1_mn10/               # produced by the embedding extractor
    recording_name.pt
  embeddings_d2_mn10/
    recording_name_seg1.pt
    recording_name_seg2.pt
Audio/
  annex63_salford/                  # prepared D1 WAV clips
  segments_10s_p1_32k/              # prepared D2 WAV segments
```

`Data/`, `Audio/`, and generated `Results/` are ignored by Git. Do not place
original records in the repository's tracked documentation or tests.

The operating-condition analysis additionally reads the original operating
condition label from `Operating_Condition` in D1 and `Operating Condition`
in D2. Labels are joined to the combined workbook by dataset and recording.

## Input Workbooks

The harmonizer expects curated study workbooks, not arbitrary original survey
exports. Acoustic descriptors and composite PA must already be calculated.
Their upstream calculation and the original audio-stimulus construction are
outside the code supplied in this package.

The first worksheet is read by default. Source-to-common mappings are defined
in `COLUMN_MAP` in `harmonize_datasets.py`:

| Common field | D1 input | D2 input |
| --- | --- | --- |
| Recording | Recording | Recording |
| Universal_ID | Universal_ID | ID |
| Annoyance | Annoyance | Annoyance |
| Is_Control | Is_Control | Is_Control |
| Part | Part | Part |
| Loud_ECMA | Loud_ECMA | Loudness |
| Rough_ECMA | Rough_ECMA | Roughness |
| FlucStrength_ECMA | FlucStrength_ECMA | Fluctuation |
| Tonality_ECMA | Tonality_ECMA | Tonality |
| Sharp_DIN45692 | Sharp_DIN45692 | Sharpness |
| Level_A_weighted | Level_A_weighted | Sound level |
| PA | PA | PA |
| Ambient_Background_Level | Ambient_Background_Level | Ambient_Background_Level |
| Age | age | Age |
| noiseq | noiseq | noiseq |
| Gender | gender | Gender |
| Nationality | nationality | Nationality |
| dwelling_grouped | dwelling_grouped | dwelling_grouped |
| Area | Area | Area |
| noise_problems | noise_problems | noise_problems |
| Number_of_ASHPs | Number_of_Units | Number_of_Units |
| Arousal | absent (filled with NaN) | Arousal |
| Valence | absent (filled with NaN) | Valence |

Each row is one listening response. `Annoyance` is a numeric rating on the
study's 0-10 scale. Predictor units must match the study; do not rescale sound
levels or questionnaire scores before supplying the source workbooks.

`Is_Control == 1` rows are removed. `Universal_ID` must identify participants
uniquely across the combined data. D1 identifiers use `participant_site` format;
the site suffix is extracted and D2 is assigned to Salford. The harmonizer
does not automatically prefix dataset names onto participant IDs. Verify that
the source IDs represent the intended participants before training.

The harmonizer normalizes numeric fields, encodes categories, imputes missing
`noiseq` using participant means followed by a dataset-mean fallback, and
one-hot encodes Area, dwelling, site, and nationality. Nationality categories
below **1.2%** of combined rows are collapsed into `Other`. Site uses Salford
as its reference category. Gender and nationality remain available for
sensitivity runs, but are absent from the final core predictor set.

These harmonization operations occur before cross-validation, as in the
working pipeline. Continuous model-feature scaling is fitted separately
within each training fold. Changing the input cohort can change category
columns; compare the output against `FEATURE_CONFIGS` before using new data.

## Combined Training Schema

Alternatively, supply an already harmonized `combined_dataset_final.xlsx`.
All runs require `Recording`, `Universal_ID`, `Dataset` (`D1` or `D2`), and
numeric `Annoyance`. Include common predictors for the selected feature set.
Use NaN for absent D1 `Arousal` and `Valence`; D2 observed values are numeric.

The final `all_demog_site` condition requires:

```text
PA, Ambient_Background_Level, Age, noiseq, noise_problems,
Area_suburban, Area_urban,
Dwelling_detached, Dwelling_other, Dwelling_semi-detached, Dwelling_terraced,
Site_CETIM, Site_HEAD, Site_IBP, Site_ISF, Site_PEUTZ, Site_PolyMi,
Site_RISE, Site_RWTH, Site_UniCampania
```

Noncontinuous columns must already contain numeric binary/one-hot values.
Training drops rows missing a selected common predictor or the target.
Missing emotional-response values are masked rather than used for exclusion.

## Audio and Embeddings

Supply D1 and D2 clips/segments prepared for the study. D2 20-second recordings
must already have been split into their 10-second `_seg1` and `_seg2` clips.
Point the extractor at the supplied segment folder with `--d2-audio-dir` if it
differs from the default. The extractor handles mono conversion, resampling,
and trimming/padding of each supplied file; it does not calculate the acoustic
descriptors in the input workbooks.

`Recording` names are mapped to cached `.pt` files using their filename stems.
D1 accepts a unique partial audio-name match and saves the embedding under the
workbook's recording stem. Ambiguous matches are errors. D2 accepts
`<stem>_seg1`, `<stem>_seg2`, and `<stem>` and averages all available embeddings
for a recording. This preserves the loader's original averaging behavior;
avoid supplying a full clip together with its segments unless that is intended.

Each cache file is a trusted PyTorch tensor of 960 floating-point values for
`mn10_as` (a leading singleton dimension is also accepted by the loader).
Both datasets need embedding coverage even for Tabular-Only runs, because the
shared dataset loader checks audio coverage for every architecture. Missing
embeddings raise an error by default. Do not change this to zero-filling for a
manuscript reproduction.
