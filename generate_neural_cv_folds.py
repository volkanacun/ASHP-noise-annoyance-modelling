"""Recreate participant folds locally for the manuscript's statistical analyses."""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from config_combined import COMBINED_EXCEL_PATH, FEATURE_CONFIGS, GROUP_COL, N_FOLDS, TARGET_COL


def main():
    if not COMBINED_EXCEL_PATH.is_file():
        raise SystemExit("Supply the authorised combined workbook in Data/ first.")

    features = FEATURE_CONFIGS["all_demog_site"]["features"]
    required = ["Dataset", GROUP_COL, TARGET_COL, "Level_A_weighted", *features]
    rows = pd.read_excel(COMBINED_EXCEL_PATH, usecols=required)
    if rows.isna().any().any():
        raise SystemExit(
            "The statistical analyses require the same complete cohort for the "
            "final neural configuration and the sound-level benchmark."
        )
    rows[GROUP_COL] = rows[GROUP_COL].astype(str)
    participants = rows[["Dataset", GROUP_COL]].drop_duplicates()
    if participants[GROUP_COL].duplicated().any():
        raise SystemExit("Each participant ID must belong to exactly one dataset.")
    if len(participants) < N_FOLDS:
        raise SystemExit(f"At least {N_FOLDS} distinct participants are required.")

    folds = np.zeros(len(rows), dtype=int)
    splitter = GroupKFold(n_splits=N_FOLDS)
    for fold, (_, indices) in enumerate(
        splitter.split(rows.index, rows[TARGET_COL], rows[GROUP_COL]), start=1
    ):
        folds[indices] = fold
    assignments = rows[["Dataset", GROUP_COL]].assign(Fold=folds).drop_duplicates()
    output_path = COMBINED_EXCEL_PATH.with_name("neural_cv_folds.csv")
    assignments.to_csv(output_path, index=False)
    print(f"Wrote {len(assignments)} participant fold assignments to {output_path.name}.")


if __name__ == "__main__":
    main()
