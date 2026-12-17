# harmonize_datasets.py
"""
Harmonize Dataset 1 and Dataset 2 into a unified format.

Updates in this version:
  - Added dwelling_grouped, Area, noise_problems, Nationality as new predictors
  - Extracted D1 listening site from Universal_ID and assigned D2 to Salford
  - Fixed D1 column case mismatch (age→Age, gender→Gender, nationality→Nationality)
  - Area one-hot encoded (Area_urban, Area_suburban, Area_rural)
  - Site one-hot encoded with Salford as the reference category
  - dwelling_grouped one-hot encoded dynamically from combined unique categories
  - noise_problems encoded as binary 0/1 (yes=1, no=0) or standardised if numeric
  - Nationality: threshold-based encoding — categories below NATIONALITY_THRESHOLD
    (default 1.2% of combined rows) are collapsed to "Other" before one-hot encoding.
    A full before/after report is saved to Data/nationality_encoding_report.txt.
  - Gender: Male=0, Female=1 (unchanged)
  - Age, noiseq: standardised per fold in training (raw values stored here)

Usage:
    python harmonize_datasets.py
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR          = Path(__file__).parent
D1_EXCEL          = BASE_DIR / "Data" / "acta_fusion_d1_final.xlsx"
D2_EXCEL          = BASE_DIR / "Data" / "acta_fusion_d2_final.xlsx"
COMBINED_EXCEL    = BASE_DIR / "Data" / "combined_dataset_final.xlsx"
NATIONALITY_REPORT = BASE_DIR / "Data" / "nationality_encoding_report.txt"

# ── Nationality threshold ──────────────────────────────────────────────────────
# Categories representing fewer than NATIONALITY_THRESHOLD of the combined dataset
# are collapsed into "Other" before one-hot encoding.
# Retain the threshold used by the working pipeline (1.2% of combined rows).
NATIONALITY_THRESHOLD = 0.012

# ── Column mapping: unified name → {d1 source name, d2 source name} ───────────
# D1 uses lowercase for age/gender/nationality — corrected here
COLUMN_MAP = {
    # Core identifiers
    'Recording':                {'d1': 'Recording',               'd2': 'Recording'},
    'Universal_ID':             {'d1': 'Universal_ID',            'd2': 'ID'},
    'Annoyance':                {'d1': 'Annoyance',               'd2': 'Annoyance'},
    'Is_Control':               {'d1': 'Is_Control',              'd2': 'Is_Control'},
    'Part':                     {'d1': 'Part',                    'd2': 'Part'},

    # SQMs
    'Loud_ECMA':                {'d1': 'Loud_ECMA',               'd2': 'Loudness'},
    'Rough_ECMA':               {'d1': 'Rough_ECMA',              'd2': 'Roughness'},
    'FlucStrength_ECMA':        {'d1': 'FlucStrength_ECMA',       'd2': 'Fluctuation'},
    'Tonality_ECMA':            {'d1': 'Tonality_ECMA',           'd2': 'Tonality'},
    'Sharp_DIN45692':           {'d1': 'Sharp_DIN45692',          'd2': 'Sharpness'},
    'Level_A_weighted':         {'d1': 'Level_A_weighted',        'd2': 'Sound level'},
    'PA':                       {'d1': 'PA',                      'd2': 'PA'},
    'Ambient_Background_Level': {'d1': 'Ambient_Background_Level','d2': 'Ambient_Background_Level'},

    # Individual differences — continuous
    'Age':                      {'d1': 'age',                     'd2': 'Age'},
    'noiseq':                   {'d1': 'noiseq',                  'd2': 'noiseq'},

    # Individual differences — binary/categorical (raw, encoded below)
    'Gender':                   {'d1': 'gender',                  'd2': 'Gender'},
    'Nationality':              {'d1': 'nationality',             'd2': 'Nationality'},
    'dwelling_grouped':         {'d1': 'dwelling_grouped',        'd2': 'dwelling_grouped'},
    'Area':                     {'d1': 'Area',                    'd2': 'Area'},
    'noise_problems':           {'d1': 'noise_problems',          'd2': 'noise_problems'},

    # Subjective responses — D2 only
    'Arousal':                  {'d1': None,                      'd2': 'Arousal'},
    'Valence':                  {'d1': None,                      'd2': 'Valence'},

    # Contextual Factors — D1 1-6 units, D2 only has a single unit
    'Number_of_ASHPs':                  {'d1': 'Number_of_Units',                      'd2': 'Number_of_Units'},
}

# ── Required features: must have no NaN after harmonisation ───────────────────
# Note: Nationality one-hot columns are added dynamically and appended to this
# list in main() after threshold-based encoding.
REQUIRED_FEATURES = [
    'Loud_ECMA', 'Rough_ECMA', 'FlucStrength_ECMA',
    'Tonality_ECMA', 'Sharp_DIN45692', 'Level_A_weighted', 'PA',
    'Ambient_Background_Level',
    'Age', 'Gender', 'noiseq',
    'dwelling_grouped', 'Area', 'noise_problems',
]

GROUP_COL = 'Universal_ID'


# ── Encoding helpers ───────────────────────────────────────────────────────────

def encode_gender(df):
    """Male → 0, Female → 1. Case-insensitive."""
    gender_map = {
        'Male': 0, 'male': 0, 'M': 0, 'm': 0, 0: 0,
        'Female': 1, 'female': 1, 'F': 1, 'f': 1, 1: 1,
    }
    df['Gender'] = df['Gender'].map(gender_map)
    n_missing = df['Gender'].isna().sum()
    if n_missing > 0:
        print(f"    WARNING: {n_missing} unmapped Gender values → NaN")
    counts = df['Gender'].value_counts()
    print(f"    Gender: 0 (Male) = {counts.get(0,0)}, 1 (Female) = {counts.get(1,0)}")
    return df


def encode_noise_problems(df):
    """
    Encode noise_problems as binary 0/1.
    If values are numeric (0/1 already), pass through.
    If string yes/no, map to 1/0.
    If Likert scale (e.g. 1-5), binarise at midpoint (>2 → 1).
    """
    col = df['noise_problems'].copy()

    # Already numeric
    if pd.api.types.is_numeric_dtype(col):
        unique_vals = sorted(col.dropna().unique())
        print(f"    noise_problems: numeric, unique values = {unique_vals}")
        if set(unique_vals).issubset({0, 1}):
            print("    → Binary 0/1, no transformation needed")
        elif max(unique_vals) > 1:
            # Likert scale — binarise at midpoint
            midpoint = (max(unique_vals) + min(unique_vals)) / 2
            df['noise_problems'] = (col > midpoint).astype(float)
            print(f"    → Likert scale, binarised at midpoint {midpoint:.1f}")
    else:
        # String encoding
        noise_map = {
            'yes': 1, 'Yes': 1, 'YES': 1, 'y': 1, 'Y': 1, True: 1, 1: 1,
            'no':  0, 'No':  0, 'NO':  0, 'n': 0, 'N': 0, False: 0, 0: 0,
        }
        df['noise_problems'] = col.map(noise_map)
        n_missing = df['noise_problems'].isna().sum()
        if n_missing > 0:
            print(f"    WARNING: {n_missing} unmapped noise_problems values → NaN")

    counts = df['noise_problems'].value_counts()
    print(f"    noise_problems: 0 (No) = {counts.get(0,0)}, 1 (Yes) = {counts.get(1,0)}")
    return df


def normalize_numeric_acoustic_column(df, column_name):
    """
    Strip unit text such as 'dBA' and coerce the column to numeric.

    Examples:
      '39 dBA' -> 39.0
      '45'     -> 45.0
    """
    if column_name not in df.columns:
        return df

    raw = df[column_name]
    cleaned = pd.to_numeric(
        raw.astype(str).str.extract(r'([-+]?\d*\.?\d+)')[0],
        errors='coerce'
    )
    n_changed = (
        raw.notna()
        & cleaned.notna()
        & (raw.astype(str).str.strip() != cleaned.astype(str).str.strip())
    ).sum()
    n_missing_after = cleaned.isna().sum()

    df[column_name] = cleaned.astype(float)
    print(
        f"    {column_name}: coerced to numeric"
        f" | changed={int(n_changed)}"
        f" | missing_after={int(n_missing_after)}"
    )
    return df


def onehot_area(df):
    """
    One-hot encode Area into binary columns.
    Normalises to lowercase, strips whitespace.
    'rural areas' is normalised to 'rural' before encoding.
    Creates columns: Area_urban, Area_suburban, Area_rural.
    Original Area column is dropped after encoding.
    """
    df['Area_clean'] = df['Area'].astype(str).str.strip().str.lower()
    # Merge 'rural areas' → 'rural'
    df['Area_clean'] = df['Area_clean'].replace('rural areas', 'rural')
    unique_areas = sorted(df['Area_clean'].dropna().unique())
    print(f"    Area unique values (after normalisation): {unique_areas}")

    dummies = pd.get_dummies(df['Area_clean'], prefix='Area', dtype=float,
                             drop_first=True)
    df = pd.concat([df, dummies], axis=1)
    df = df.drop(columns=['Area', 'Area_clean'])

    area_cols = [c for c in df.columns if c.startswith('Area_')]
    print(f"    Area one-hot columns created (k-1, reference = first alphabetically): {area_cols}")
    return df, area_cols


def onehot_dwelling(df):
    """
    One-hot encode dwelling_grouped.
    Normalises to lowercase, strips whitespace.
    Creates one column per unique dwelling category.
    Original dwelling_grouped column is retained then dropped.
    """
    df['dwelling_clean'] = df['dwelling_grouped'].astype(str).str.strip().str.lower()
    unique_dwellings = sorted(df['dwelling_clean'].dropna().unique())
    print(f"    dwelling_grouped unique values: {unique_dwellings}")

    dummies = pd.get_dummies(df['dwelling_clean'], prefix='Dwelling', dtype=float,
                             drop_first=True)
    df = pd.concat([df, dummies], axis=1)
    df = df.drop(columns=['dwelling_grouped', 'dwelling_clean'])

    dwelling_cols = [c for c in df.columns if c.startswith('Dwelling_')]
    print(f"    Dwelling one-hot columns created (k-1): {dwelling_cols}")
    return df, dwelling_cols


def add_site(df):
    """
    Add a harmonised Site column.

    For D1, site names are embedded in Universal_ID as ``participant_site``.
    For D2, all data come from Salford, so Site is set explicitly to Salford.
    """
    d1_mask = df['Dataset'] == 'D1'
    d2_mask = df['Dataset'] == 'D2'

    df.loc[d1_mask, 'Site'] = (
        df.loc[d1_mask, GROUP_COL]
        .astype(str)
        .str.extract(r'^[^_]+_(.+)$')[0]
        .str.strip()
    )
    df.loc[d2_mask, 'Site'] = 'Salford'

    missing_site = df['Site'].isna().sum()
    if missing_site > 0:
        print(f"    WARNING: {missing_site} rows have missing Site after extraction")

    print("    Site distribution:")
    print(pd.crosstab(df['Dataset'], df['Site'], dropna=False).to_string())
    return df


def onehot_site(df):
    """
    One-hot encode Site with Salford as the reference category.

    Salford appears in both D1 and D2. Dropping it as the reference avoids a
    Site_Salford dummy that would be 1 for every D2 row and could act as an
    obvious dataset proxy.
    """
    df['Site_clean'] = df['Site'].astype(str).str.strip()
    unique_sites = sorted(df['Site_clean'].dropna().unique())
    if 'Salford' not in unique_sites:
        raise ValueError("Expected 'Salford' in Site values for reference encoding")

    categories = ['Salford'] + [site for site in unique_sites if site != 'Salford']
    df['Site_clean'] = pd.Categorical(
        df['Site_clean'], categories=categories, ordered=True
    )
    print(f"    Site unique values: {categories}")

    dummies = pd.get_dummies(df['Site_clean'], prefix='Site', dtype=float,
                             drop_first=True)
    df = pd.concat([df, dummies], axis=1)
    df = df.drop(columns=['Site_clean'])

    site_cols = [c for c in df.columns if c.startswith('Site_')]
    print(f"    Site one-hot columns created (k-1, reference = Salford): {site_cols}")
    return df, site_cols


# ── Dataset loading ────────────────────────────────────────────────────────────

def load_and_select(excel_path, dataset_label):
    """Load Excel, filter controls, select and rename mapped columns."""
    print(f"\n{'='*60}")
    print(f"LOADING {dataset_label}")
    print(f"{'='*60}")

    df = pd.read_excel(excel_path)
    print(f"Loaded: {len(df)} rows, {len(df.columns)} columns")

    # Filter controls
    if 'Is_Control' in df.columns:
        before = len(df)
        df = df[df['Is_Control'] != 1].copy()
        print(f"Removed {before - len(df)} control stimuli → {len(df)} rows remain")

    # Build source→unified column map for this dataset
    key = 'd1' if dataset_label == 'D1' else 'd2'
    src_to_unified = {
        v[key]: unified
        for unified, v in COLUMN_MAP.items()
        if v[key] is not None
    }

    # Check all source columns exist
    missing_src = [s for s in src_to_unified if s not in df.columns]
    if missing_src:
        print(f"  WARNING: source columns not found in {dataset_label}: {missing_src}")
        src_to_unified = {s: u for s, u in src_to_unified.items() if s in df.columns}

    df_out = df[list(src_to_unified.keys())].rename(columns=src_to_unified).copy()
    df_out['Dataset'] = dataset_label

    # Add NaN for D2-only columns if loading D1
    if dataset_label == 'D1':
        df_out['Arousal'] = np.nan
        df_out['Valence'] = np.nan

    print(f"{dataset_label} selected: {len(df_out)} rows, {len(df_out.columns)} columns")
    return df_out


def encode_nationality(df, threshold, report_lines):
    """
    Threshold-based nationality encoding.

    1. Normalises nationality strings (strip, title-case).
    2. Computes proportion of each nationality in the combined dataset.
    3. Nationalities below `threshold` are relabelled 'Other'.
    4. One-hot encodes the resulting categories.
    5. Appends full before/after information to report_lines.

    Parameters
    ----------
    df          : combined DataFrame (D1 + D2 already concatenated)
    threshold   : float, minimum proportion to retain a nationality category
    report_lines: list of strings — lines appended to the txt report

    Returns
    -------
    df            : DataFrame with Nationality_* one-hot columns added
    nat_cols      : list of new column names
    report_lines  : updated report lines
    """
    total_rows   = len(df)
    min_count    = threshold * total_rows

    # ── Normalise raw values ───────────────────────────────────────────────────
    df['Nationality_raw'] = df['Nationality'].astype(str).str.strip().str.title()

    # ── Before: raw distribution per dataset ──────────────────────────────────
    raw_d1 = df[df['Dataset']=='D1']['Nationality_raw'].value_counts(dropna=False)
    raw_d2 = df[df['Dataset']=='D2']['Nationality_raw'].value_counts(dropna=False)
    raw_combined = df['Nationality_raw'].value_counts(dropna=False)

    print(f"\n--- Nationality: raw values BEFORE thresholding ---")
    print(f"  Threshold: {threshold*100:.1f}% of {total_rows:,} rows "
          f"= {min_count:.0f} rows minimum per category")
    print(f"\n  D1 raw distribution:")
    for nat, cnt in raw_d1.items():
        pct = cnt / total_rows * 100
        print(f"    {nat:<25} {cnt:>6}  ({pct:.2f}%)")
    print(f"\n  D2 raw distribution:")
    for nat, cnt in raw_d2.items():
        pct = cnt / total_rows * 100
        print(f"    {nat:<25} {cnt:>6}  ({pct:.2f}%)")
    print(f"\n  Combined raw distribution:")
    for nat, cnt in raw_combined.items():
        pct = cnt / total_rows * 100
        flag = "  BELOW THRESHOLD → Other" if cnt < min_count else ""
        print(f"    {nat:<25} {cnt:>6}  ({pct:.2f}%){flag}")

    # ── Apply threshold ────────────────────────────────────────────────────────
    keep_cats = raw_combined[raw_combined >= min_count].index.tolist()
    df['Nationality_grouped'] = df['Nationality_raw'].apply(
        lambda x: x if x in keep_cats else 'Other'
    )

    # ── After: grouped distribution ───────────────────────────────────────────
    grouped_combined = df['Nationality_grouped'].value_counts(dropna=False)
    grouped_d1 = df[df['Dataset']=='D1']['Nationality_grouped'].value_counts(dropna=False)
    grouped_d2 = df[df['Dataset']=='D2']['Nationality_grouped'].value_counts(dropna=False)

    print(f"\n  Combined distribution AFTER thresholding:")
    for nat, cnt in grouped_combined.items():
        pct = cnt / total_rows * 100
        print(f"    {nat:<25} {cnt:>6}  ({pct:.2f}%)")

    # ── One-hot encode (k-1 to avoid dummy variable trap) ─────────────────────
    dummies  = pd.get_dummies(df['Nationality_grouped'], prefix='Nat', dtype=float,
                              drop_first=True)
    df       = pd.concat([df, dummies], axis=1)
    nat_cols = sorted([c for c in df.columns if c.startswith('Nat_')])
    df       = df.drop(columns=['Nationality_raw', 'Nationality_grouped'])

    print(f"\n  Nationality one-hot columns created ({len(nat_cols)}, k-1): {nat_cols}")

    # ── Build report lines ─────────────────────────────────────────────────────
    report_lines += [
        "=" * 68,
        "NATIONALITY ENCODING REPORT",
        "=" * 68,
        f"Threshold:       {threshold*100:.1f}% of combined rows",
        f"Combined rows:   {total_rows:,}",
        f"Min count:       {min_count:.0f} rows",
        f"Categories kept: {[c for c in keep_cats]}",
        f"Collapsed to Other: {[c for c in raw_combined.index if c not in keep_cats]}",
        "",
        "─" * 68,
        "BEFORE THRESHOLDING — D1 raw distribution",
        "─" * 68,
    ]
    for nat, cnt in raw_d1.items():
        pct = cnt / total_rows * 100
        report_lines.append(f"  {nat:<30} {cnt:>6} rows  ({pct:.2f}% of combined)")

    report_lines += [
        "",
        "─" * 68,
        "BEFORE THRESHOLDING — D2 raw distribution",
        "─" * 68,
    ]
    for nat, cnt in raw_d2.items():
        pct = cnt / total_rows * 100
        report_lines.append(f"  {nat:<30} {cnt:>6} rows  ({pct:.2f}% of combined)")

    report_lines += [
        "",
        "─" * 68,
        "BEFORE THRESHOLDING — Combined distribution",
        "─" * 68,
    ]
    for nat, cnt in raw_combined.items():
        pct  = cnt / total_rows * 100
        flag = "  → Other" if cnt < min_count else ""
        report_lines.append(
            f"  {nat:<30} {cnt:>6} rows  ({pct:.2f}% of combined){flag}"
        )

    report_lines += [
        "",
        "─" * 68,
        "AFTER THRESHOLDING — Combined distribution",
        "─" * 68,
    ]
    for nat, cnt in grouped_combined.items():
        pct = cnt / total_rows * 100
        report_lines.append(f"  {nat:<30} {cnt:>6} rows  ({pct:.2f}% of combined)")

    report_lines += [
        "",
        "─" * 68,
        "AFTER THRESHOLDING — D1 distribution",
        "─" * 68,
    ]
    for nat, cnt in grouped_d1.items():
        pct = cnt / total_rows * 100
        report_lines.append(f"  {nat:<30} {cnt:>6} rows  ({pct:.2f}% of combined)")

    report_lines += [
        "",
        "─" * 68,
        "AFTER THRESHOLDING — D2 distribution",
        "─" * 68,
    ]
    for nat, cnt in grouped_d2.items():
        pct = cnt / total_rows * 100
        report_lines.append(f"  {nat:<30} {cnt:>6} rows  ({pct:.2f}% of combined)")

    report_lines += [
        "",
        "─" * 68,
        f"One-hot columns created ({len(nat_cols)}):",
        "─" * 68,
    ]
    for c in nat_cols:
        report_lines.append(f"  {c}")

    return df, nat_cols, report_lines


# ── Main harmonisation ─────────────────────────────────────────────────────────

def main():
    print("="*60)
    print("DATASET HARMONISATION — EXTENDED DEMOGRAPHICS")
    print("="*60)

    report_lines = []   # accumulates lines for the nationality txt report

    # ── Load and select columns ────────────────────────────────────────────────
    df_d1 = load_and_select(D1_EXCEL, 'D1')
    df_d2 = load_and_select(D2_EXCEL, 'D2')

    # ── Print raw Nationality values per dataset BEFORE any processing ─────────
    print("\n--- Nationality: raw values per dataset (before encoding) ---")
    print("  D1 raw Nationality:")
    print(df_d1['Nationality'].value_counts(dropna=False).to_string())
    print("\n  D2 raw Nationality:")
    print(df_d2['Nationality'].value_counts(dropna=False).to_string())

    # ── Encode Gender ──────────────────────────────────────────────────────────
    print("\n--- Encoding: Gender ---")
    print("  D1:"); df_d1 = encode_gender(df_d1)
    print("  D2:"); df_d2 = encode_gender(df_d2)
    print("\n--- Normalizing: Ambient_Background_Level ---")
    print("  D1:"); df_d1 = normalize_numeric_acoustic_column(df_d1, 'Ambient_Background_Level')
    print("  D2:"); df_d2 = normalize_numeric_acoustic_column(df_d2, 'Ambient_Background_Level')

    # ── Encode noise_problems ──────────────────────────────────────────────────
    print("\n--- Encoding: noise_problems ---")
    print("  D1:"); df_d1 = encode_noise_problems(df_d1)
    print("  D2:"); df_d2 = encode_noise_problems(df_d2)

    # ── Combine before one-hot encoding (ensures identical columns) ────────────
    print("\n--- Combining D1 + D2 ---")
    df = pd.concat([df_d1, df_d2], ignore_index=True)
    df[GROUP_COL] = df[GROUP_COL].astype(str)
    total_rows = len(df)
    print(f"  Combined: {total_rows:,} rows")
    print(f"  D1: {(df['Dataset']=='D1').sum():,}, "
          f"D2: {(df['Dataset']=='D2').sum():,}")
    print(f"\n  Nationality threshold: {NATIONALITY_THRESHOLD*100:.1f}% "
          f"of {total_rows:,} rows = {NATIONALITY_THRESHOLD*total_rows:.0f} "
          f"rows minimum per category")

    # ── Extract Site ──────────────────────────────────────────────────────────
    print("\n--- Extracting: Site ---")
    df = add_site(df)

    # ── Handle missing noiseq values ──────────────────────────────────────────
    IMPUTE_NOISEQ = True
    n_missing_noiseq = df['noiseq'].isna().sum()
    if n_missing_noiseq > 0:
        if IMPUTE_NOISEQ:
            df['noiseq'] = df.groupby(GROUP_COL)['noiseq'].transform(
                lambda x: x.fillna(x.mean())
            )
            # Fallback: participants with no noiseq at all → impute with dataset-level mean
            dataset_means = df.groupby('Dataset')['noiseq'].transform('mean')
            df['noiseq'] = df['noiseq'].fillna(dataset_means)
            still_missing = df['noiseq'].isna().sum()
            print(f"\n--- noiseq imputation (participant mean) ---")
            print(f"  Before: {n_missing_noiseq} missing")
            print(f"  After:  {still_missing} missing"
                  f" (participants with no noiseq at all)")
        else:
            print(f"\n--- noiseq: {n_missing_noiseq} missing values "
                  f"(will be dropped during training) ---")

    # ── One-hot encode Area ────────────────────────────────────────────────────
    print("\n--- Encoding: Area (one-hot) ---")
    df, area_cols = onehot_area(df)

    # ── One-hot encode dwelling_grouped ────────────────────────────────────────
    print("\n--- Encoding: dwelling_grouped (one-hot) ---")
    df, dwelling_cols = onehot_dwelling(df)

    # ── One-hot encode Site ──────────────────────────────────────────────────
    print("\n--- Encoding: Site (one-hot, Salford reference) ---")
    df, site_cols = onehot_site(df)

    # ── Threshold-based nationality encoding ───────────────────────────────────
    df, nat_cols, report_lines = encode_nationality(
        df, NATIONALITY_THRESHOLD, report_lines
    )

    # ── Continuous variables summary ───────────────────────────────────────────
    print("\n--- Continuous variables (raw — standardised per fold in training) ---")
    for col in ['Age', 'noiseq']:
        desc = df[col].describe()
        print(f"  {col}: mean={desc['mean']:.2f}, std={desc['std']:.2f}, "
              f"min={desc['min']:.2f}, max={desc['max']:.2f}")

    # ── Summary of all new demographic columns ─────────────────────────────────
    new_cols = area_cols + dwelling_cols + site_cols + nat_cols + ['noise_problems', 'Gender']
    print(f"\n--- New demographic columns added ({len(new_cols)}) ---")
    for c in new_cols:
        n_missing = df[c].isna().sum()
        status = f"  ⚠ {n_missing} missing" if n_missing > 0 else "  ✓ complete"
        print(f"  {c}{status}")

    # ── Final validation ───────────────────────────────────────────────────────
    print("\n--- Final validation ---")
    sqm_cols = [
        'Loud_ECMA', 'Rough_ECMA', 'FlucStrength_ECMA',
        'Tonality_ECMA', 'Sharp_DIN45692', 'Level_A_weighted',
        'PA', 'Ambient_Background_Level'
    ]
    check_cols = (sqm_cols + ['Age', 'noiseq', 'noise_problems']
                  + area_cols + dwelling_cols + site_cols)
    missing = df[check_cols].isna().sum()
    if missing.sum() > 0:
        print("  WARNING — missing values detected:")
        print(missing[missing > 0].to_string())
    else:
        print("  All required columns complete — no missing values")

    # ── Print config block ─────────────────────────────────────────────────────
    core_common = ["PA", "Ambient_Background_Level", "Age", "noiseq", "noise_problems"]
    n_common = len(core_common) + len(area_cols) + len(dwelling_cols)
    print("\n--- CORE CONFIG FOR config_combined.py ---")
    print("COMMON_TAB_FEATURES = [")
    for feat in (core_common + area_cols + dwelling_cols):
        print(f'    "{feat}",')
    print("]")
    print(f"TAB_INPUT_DIM = {n_common} (common) + 2 masked + 2 flags"
          f" = {n_common + 4}")
    print("\nOptional sensitivity features:")
    print("  Site context:")
    for c in site_cols:
        print(f"    {c}")
    print("  Gender")
    print("  Nationality:")
    for c in nat_cols:
        print(f"    {c}")

    # ── Save combined dataset ──────────────────────────────────────────────────
    df.to_excel(COMBINED_EXCEL, index=False)
    print(f"\n✓ Combined dataset saved to: {COMBINED_EXCEL}")
    print(f"  Rows: {len(df):,}, Columns: {len(df.columns)}")

    # ── Save nationality report ────────────────────────────────────────────────
    with open(NATIONALITY_REPORT, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    print(f"✓ Nationality report saved to: {NATIONALITY_REPORT}")

    print("\nNext steps:")
    print("  1. Review Data/nationality_encoding_report.txt")
    print("  2. Check the generated columns against FEATURE_CONFIGS in config_combined.py")
    print("  3. Select a feature configuration with --feature-config when training")
    print("  4. See docs/REPRODUCIBILITY.md for the manuscript experiment commands")


if __name__ == "__main__":
    main()
