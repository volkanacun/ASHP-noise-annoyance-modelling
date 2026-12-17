# datasets_combined_EffAT.py
"""
Dataset class for combined D1+D2 training using EfficientAT embeddings.

Key design:
  - Loads cached EfficientAT embeddings (960-dim) from separate D1/D2 embedding directories
  - Handles masked Arousal/Valence (NaN → 0, plus binary mask flags)
  - Only applies StandardScaler to continuous features (PA, ABN, Age, noiseq,
    Arousal, Valence). Binary and one-hot encoded features (Gender,
    noise_problems, Area_*, Dwelling_*, Nat_*) are passed through unchanged.
  - Exposes mask flags to the model so it can learn to weight observed vs masked
  - Identical GroupKFold splits ensure all participant responses stay in same fold
"""

import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
from pathlib import Path


class CombinedDataset(Dataset):
    """
    Dataset for combined D1 + D2 training.

    Tabular input to model = [
        continuous common features (standardised),
        binary/categorical common features (passed through as-is),
        Arousal (0 if D1, standardised real value if D2),
        Valence (0 if D1, standardised real value if D2),
        Arousal_mask (1 if D2, 0 if D1),
        Valence_mask (1 if D2, 0 if D1),
    ]
    Total tabular dim = len(COMMON_TAB_FEATURES) + len(MASKED_FEATURES) + 2 flags
    """

    def __init__(self, df, d1_emb_dir, d2_emb_dir,
                 common_features, masked_features,
                 continuous_features=None,
                 tab_scaler=None, target_col='Annoyance',
                 filename_col='Recording', dataset_flag_col='Dataset',
                 training=True, audio_emb_dim=960,
                 missing_embedding_policy='error'):
        """
        Args:
            df                  : Combined DataFrame (D1 + D2 rows)
            d1_emb_dir          : Path to D1 EfficientAT embedding .pt files
            d2_emb_dir          : Path to D2 EfficientAT embedding .pt files
            common_features     : All tabular feature column names
            masked_features     : Subjective feature names (D2 only: Arousal, Valence)
            continuous_features : Subset of common_features that are continuous
                                  and should be standardised. If None, ALL
                                  common_features are standardised (old behaviour).
            tab_scaler          : Pre-fitted StandardScaler (pass for val/test sets)
            training            : If True, fits the scaler on this split
            audio_emb_dim       : Expected embedding dimension for fallback tensors
            missing_embedding_policy : One of:
                                  'error'   -> raise if any embedding is missing
                                  'exclude' -> remove rows with missing embeddings
                                  'zero'    -> log and use zero vectors
        """
        if missing_embedding_policy not in {'error', 'exclude', 'zero'}:
            raise ValueError(
                "missing_embedding_policy must be one of: 'error', 'exclude', 'zero'"
            )

        self.df              = df.reset_index(drop=True)
        self.d1_emb_dir      = Path(d1_emb_dir)
        self.d2_emb_dir      = Path(d2_emb_dir)
        self.common_features = common_features
        self.masked_features = masked_features
        self.target_col      = target_col
        self.filename_col    = filename_col
        self.dataset_flag_col = dataset_flag_col
        self.training        = training
        self.audio_emb_dim   = int(audio_emb_dim)
        self.missing_embedding_policy = missing_embedding_policy
        self._warned_missing_embeddings = set()

        missing = self._find_missing_embeddings(self.df)
        if missing:
            preview = "\n".join(
                f"  [{m['dataset']}] {m['filename']} -> checked {m['checked_paths']}"
                for m in missing[:10]
            )
            message = (
                f"{len(missing)} rows are missing EfficientAT embeddings.\n"
                f"Examples:\n{preview}"
            )
            if missing_embedding_policy == 'error':
                raise FileNotFoundError(message)
            if missing_embedding_policy == 'exclude':
                missing_idx = {m['index'] for m in missing}
                print(f"WARNING: excluding {len(missing_idx)} rows with missing embeddings.")
                self.df = self.df.drop(index=list(missing_idx)).reset_index(drop=True)
            else:
                print(f"WARNING: {message}\nUsing zero-vector fallback by explicit policy.")

        df = self.df

        # Determine which features are continuous (to be scaled) vs binary/categorical
        if continuous_features is None:
            # Fallback: scale everything (original behaviour, not recommended)
            continuous_features = common_features

        self.continuous_features    = continuous_features
        self.noncontinuous_features = [f for f in common_features
                                       if f not in continuous_features]

        # ── Build tabular array ──────────────────────────────────────────────

        # Continuous common features — will be standardised
        cont_idx   = [common_features.index(f) for f in self.continuous_features]
        nonc_idx   = [common_features.index(f) for f in self.noncontinuous_features]

        all_common_vals = df[common_features].values.astype(np.float32)
        all_common_vals = np.nan_to_num(all_common_vals, nan=0.0)

        cont_vals = all_common_vals[:, cont_idx]   # shape (N, n_continuous)
        nonc_vals = all_common_vals[:, nonc_idx]   # shape (N, n_noncontinuous)

        # Masked features (Arousal, Valence): keep NaN during scaling so D1
        # placeholder zeros do not distort D2-only feature means/variances.
        masked_vals = np.full((len(df), len(masked_features)), np.nan, dtype=np.float32)
        mask_flags  = np.zeros((len(df), len(masked_features)), dtype=np.float32)

        for i, feat in enumerate(masked_features):
            if feat in df.columns:
                values   = df[feat].values.astype(np.float32)
                observed = ~np.isnan(values)
                masked_vals[:, i] = np.where(observed, values, np.nan)
                mask_flags[:, i]  = observed.astype(np.float32)

        # Standardise continuous features and observed masked values together.
        # StandardScaler ignores NaNs during fit and preserves them at transform;
        # unobserved masked features are then set back to the neutral value 0.
        scalable = np.concatenate([cont_vals, masked_vals], axis=1)

        if training:
            self.scaler = StandardScaler()
            scalable    = self.scaler.fit_transform(scalable)
        else:
            self.scaler = tab_scaler
            if self.scaler is not None:
                scalable = self.scaler.transform(scalable)

        # For masked (NaN) rows: force masked positions back to 0 after scaling
        # so the model receives a consistent neutral signal.
        for i in range(len(masked_features)):
            unobserved = mask_flags[:, i] == 0
            scalable[:, len(self.continuous_features) + i][unobserved] = 0.0
        scalable = np.nan_to_num(scalable, nan=0.0)

        # Reconstruct full tabular input:
        # [scaled_continuous | noncontinuous (as-is) | scaled_masked | mask_flags]
        self.tabs = np.concatenate(
            [scalable[:, :len(self.continuous_features)],   # scaled continuous
             nonc_vals,                                      # binary/categorical unchanged
             scalable[:, len(self.continuous_features):],   # scaled masked features
             mask_flags],                                    # binary mask flags
            axis=1
        ).astype(np.float32)

        # ── Targets and metadata ─────────────────────────────────────────────
        self.targets   = df[target_col].values.astype(np.float32)
        self.filenames = df[filename_col].values
        self.datasets  = df[dataset_flag_col].values    # 'D1' or 'D2'

    def _embedding_candidates(self, fname, dataset):
        stem = Path(str(fname)).stem
        if dataset == 'D2':
            return [self.d2_emb_dir / f"{stem}{suffix}.pt"
                    for suffix in ['_seg1', '_seg2', '']]
        return [self.d1_emb_dir / f"{stem}.pt"]

    def _find_missing_embeddings(self, df):
        missing = []
        for idx, row in df.iterrows():
            candidates = self._embedding_candidates(
                row[self.filename_col], row[self.dataset_flag_col]
            )
            if not any(path.exists() for path in candidates):
                missing.append({
                    'index': idx,
                    'dataset': row[self.dataset_flag_col],
                    'filename': row[self.filename_col],
                    'checked_paths': ", ".join(str(p) for p in candidates),
                })
        return missing

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        fname = str(self.filenames[idx])

        embs = []
        candidates = self._embedding_candidates(fname, self.datasets[idx])
        for cand_path in candidates:
            if cand_path.exists():
                e = torch.load(cand_path, map_location='cpu', weights_only=False)
                if e.dim() == 2: e = e.squeeze(0)
                embs.append(e)

        if embs:
            audio_emb = torch.stack(embs).mean(dim=0)
        else:
            if self.missing_embedding_policy != 'zero':
                raise FileNotFoundError(
                    f"No EfficientAT embedding found for {self.datasets[idx]} recording "
                    f"{fname}. Checked: {', '.join(str(p) for p in candidates)}"
                )
            if fname not in self._warned_missing_embeddings:
                print(f"WARNING: using zero embedding for missing recording {fname}")
                self._warned_missing_embeddings.add(fname)
            audio_emb = torch.zeros(self.audio_emb_dim)

        tabular = torch.tensor(self.tabs[idx],    dtype=torch.float32)
        target  = torch.tensor(self.targets[idx], dtype=torch.float32)

        return audio_emb, tabular, target


if __name__ == "__main__":
    from config_combined import *

    print("Testing CombinedDataset (EffAT) with selective scaling...")
    df = pd.read_excel(COMBINED_EXCEL_PATH)
    df = df.dropna(subset=COMMON_TAB_FEATURES + [TARGET_COL]).reset_index(drop=True)

    ds = CombinedDataset(
        df, D1_EMBEDDING_DIR, D2_EMBEDDING_DIR,
        COMMON_TAB_FEATURES, MASKED_FEATURES,
        continuous_features=CONTINUOUS_FEATURES,
        training=True
    )

    audio_emb, tab, target = ds[0]
    print(f"Audio embedding shape: {audio_emb.shape}")   # (960,)
    print(f"Tabular input shape:   {tab.shape}")          # (TAB_INPUT_DIM,)
    print(f"Target:                {target.item():.2f}")
    print(f"Dataset size:          {len(ds)}")

    # Verify binary features are still 0 or 1
    binary_start = len([f for f in COMMON_TAB_FEATURES
                        if f in CONTINUOUS_FEATURES])
    binary_end   = len(COMMON_TAB_FEATURES)
    binary_vals  = tab[binary_start:binary_end]
    unique_vals  = binary_vals.unique()
    print(f"\nBinary/categorical feature values (should be 0.0 or 1.0): {unique_vals}")

    print("\nDataset test passed!")
