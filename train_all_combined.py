# train_all_combined.py
"""
Train all four baseline models (A-D) on the combined D1+D2 dataset.

Models trained:
  A. Audio-Only
  B. Tabular-Only
  C. Hybrid-Concatenation
  D. Hybrid-Gated

For each model, we track:
  - Combined performance (all data)
  - D1-subset performance (rows without Arousal/Valence)
  - D2-subset performance (rows with Arousal/Valence)

Dataset-specific metrics describe performance on D1 and D2. Differences
between these datasets do not isolate the contribution of emotional responses.

Usage:
    python train_all_combined.py --all
    python train_all_combined.py --models audio_only hybrid_gated
    python train_all_combined.py --all --feature-configs all
"""

import json
import argparse
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr, pearsonr
from tqdm import tqdm
from pathlib import Path
import time

from config_combined import *
from datasets_combined_EffAT import CombinedDataset
from baseline_models import (
    AudioOnlyRegressor, TabularOnlyRegressor,
    HybridConcatRegressor, HybridGatedRegressor
)

warnings.filterwarnings("ignore")
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ── Model registry ────────────────────────────────────────────────────────────
MODEL_REGISTRY = {
    'audio_only': AudioOnlyRegressor,
    'tabular_only': TabularOnlyRegressor,
    'hybrid_concat': HybridConcatRegressor,
    'hybrid_gated': HybridGatedRegressor,
}

MODEL_DISPLAY_NAMES = {
    'audio_only': 'Audio-Only',
    'tabular_only': 'Tabular-Only',
    'hybrid_concat': 'Hybrid (Concat)',
    'hybrid_gated': 'Hybrid (Gated)',
}


def resolve_feature_configs(args):
    """Return the feature configuration keys requested for this run."""
    if args.feature_configs:
        if 'all' in args.feature_configs:
            return list(FEATURE_CONFIGS.keys())
        return args.feature_configs
    return [args.feature_config]


def make_results_dir(feature_key):
    """Create a feature-specific results directory."""
    cfg = FEATURE_CONFIGS[feature_key]
    results_dir = BASE_DIR / "Results" / f"{EXPERIMENT_NAME}_{cfg['result_suffix']}"
    for subdir in ["models", "metrics", "figures"]:
        (results_dir / subdir).mkdir(parents=True, exist_ok=True)
    return results_dir


# ── Metrics ────────────────────────────────────────────────────────────────────
def compute_metrics(predictions, targets):
    """Compute all evaluation metrics."""
    predictions = np.array(predictions, dtype=float)
    targets = np.array(targets, dtype=float)

    mse = float(np.mean((predictions - targets) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(predictions - targets)))

    ss_res = np.sum((targets - predictions) ** 2)
    ss_tot = np.sum((targets - np.mean(targets)) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    spearman_rho, _ = spearmanr(predictions, targets)
    pearson_r, _ = pearsonr(predictions, targets)

    errors = np.abs(predictions - targets)

    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2': float(r2),
        'spearman': float(spearman_rho),
        'pearson': float(pearson_r),
        'within_jnd_1': float(np.mean(errors <= 1.0) * 100),
        'within_jnd_2': float(np.mean(errors <= 2.0) * 100),
    }


# ── Training loops ─────────────────────────────────────────────────────────────
def apply_mixup(audio_emb, tab, targets, dataset_flags, tab_mix_indices):
    """Apply conservative within-dataset mixup to training batches only."""
    if not USE_MIXUP or np.random.rand() > MIXUP_PROB:
        return audio_emb, tab, targets
    if dataset_flags is None or audio_emb.size(0) < 2:
        return audio_emb, tab, targets

    flags = np.asarray(dataset_flags)
    mixed_audio = audio_emb.clone()
    mixed_tab = tab.clone()
    mixed_targets = targets.clone()
    tab_mix_idx = torch.tensor(tab_mix_indices, device=tab.device, dtype=torch.long)

    for dataset_name in np.unique(flags):
        if MIXUP_WITHIN_DATASET:
            group_idx = np.where(flags == dataset_name)[0]
        else:
            group_idx = np.arange(len(flags))

        if len(group_idx) < 2:
            continue

        group_idx = torch.as_tensor(group_idx, device=audio_emb.device, dtype=torch.long)
        shuffled = group_idx[torch.randperm(len(group_idx), device=audio_emb.device)]
        partners = torch.roll(shuffled, shifts=1)

        lam_np = np.random.beta(MIXUP_ALPHA, MIXUP_ALPHA, size=len(shuffled)).astype(np.float32)
        lam_np = np.maximum(lam_np, 1.0 - lam_np)
        lam = torch.from_numpy(lam_np).to(audio_emb.device).unsqueeze(1)

        mixed_audio[shuffled] = lam * audio_emb[shuffled] + (1.0 - lam) * audio_emb[partners]
        mixed_targets[shuffled] = lam * targets[shuffled] + (1.0 - lam) * targets[partners]

        if MIXUP_TABULAR_MODE == "continuous" and len(tab_mix_indices) > 0:
            group_tab = mixed_tab[shuffled].clone()
            group_tab[:, tab_mix_idx] = (
                lam * tab[shuffled][:, tab_mix_idx]
                + (1.0 - lam) * tab[partners][:, tab_mix_idx]
            )
            mixed_tab[shuffled] = group_tab
        elif MIXUP_TABULAR_MODE == "all":
            mixed_tab[shuffled] = lam * tab[shuffled] + (1.0 - lam) * tab[partners]

        if not MIXUP_WITHIN_DATASET:
            break

    return mixed_audio, mixed_tab, mixed_targets


def train_epoch(model, loader, optimizer, criterion, epoch_num, total_epochs,
                model_name, tab_mix_indices=None):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    pbar = tqdm(loader, desc=f"Epoch {epoch_num}/{total_epochs}", leave=False, position=2)

    for batch in pbar:
        # Unpack batch based on dataset type
        dataset_flags = None
        if len(batch) == 4:
            audio_emb, tab, targets, dataset_flags = batch
            audio_emb = audio_emb.to(DEVICE)
            tab = tab.to(DEVICE)
            targets = targets.to(DEVICE).unsqueeze(1)
        elif len(batch) == 3:
            audio_emb, tab, targets = batch
            audio_emb = audio_emb.to(DEVICE)
            tab = tab.to(DEVICE)
            targets = targets.to(DEVICE).unsqueeze(1)

        if len(batch) in (3, 4):
            if tab_mix_indices is not None:
                audio_emb, tab, targets = apply_mixup(
                    audio_emb, tab, targets, dataset_flags, tab_mix_indices
                )

            # Route to correct model input based on model type
            if model_name == 'audio_only':
                pred, _ = model(audio_emb)
            elif model_name == 'tabular_only':
                pred, _ = model(tab)
            else:  # hybrid models
                pred, _ = model(audio_emb, tab)
        else:
            # Tabular-only dataset (2 items)
            inputs, targets = batch
            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE).unsqueeze(1)
            pred, _ = model(inputs)

        optimizer.zero_grad()
        loss = criterion(pred, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    return total_loss / len(loader)


def evaluate(model, loader, criterion, model_name, return_predictions=False, desc="Validating"):
    """Evaluate model on dataset."""
    model.eval()
    total_loss = 0
    all_preds = []
    all_targets = []
    all_gates = []

    pbar = tqdm(loader, desc=desc, leave=False, position=2)

    with torch.no_grad():
        for batch in pbar:
            # Unpack batch based on dataset type
            if len(batch) == 4:
                audio_emb, tab, targets, _ = batch
                audio_emb = audio_emb.to(DEVICE)
                tab = tab.to(DEVICE)
                targets = targets.to(DEVICE).unsqueeze(1)
            elif len(batch) == 3:
                audio_emb, tab, targets = batch
                audio_emb = audio_emb.to(DEVICE)
                tab = tab.to(DEVICE)
                targets = targets.to(DEVICE).unsqueeze(1)

            if len(batch) in (3, 4):
                # Route to correct model input
                if model_name == 'audio_only':
                    pred, gates = model(audio_emb)
                elif model_name == 'tabular_only':
                    pred, gates = model(tab)
                else:  # hybrid models
                    pred, gates = model(audio_emb, tab)
            else:
                # Tabular-only dataset (2 items)
                inputs, targets = batch
                inputs = inputs.to(DEVICE)
                targets = targets.to(DEVICE).unsqueeze(1)
                pred, gates = model(inputs)

            loss = criterion(pred, targets)
            total_loss += loss.item()

            all_preds.extend(pred.cpu().numpy().flatten().tolist())
            all_targets.extend(targets.cpu().numpy().flatten().tolist())
            if gates is not None:
                all_gates.extend(gates.cpu().numpy().tolist())

            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    avg_loss = total_loss / len(loader)
    metrics = compute_metrics(all_preds, all_targets)

    if return_predictions:
        return avg_loss, metrics, all_preds, all_targets, all_gates
    return avg_loss, metrics


# ── Dataset class with dataset flag ───────────────────────────────────────────
class CombinedDatasetWithFlag(CombinedDataset):
    """Extended dataset that also returns dataset flag for stratified metrics."""
    def __getitem__(self, idx):
        audio_emb, tab, target = super().__getitem__(idx)
        return audio_emb, tab, target, self.datasets[idx]


# ── Main training function ────────────────────────────────────────────────────
def train_model(model_name, df, fold_splits, results_dir,
                common_tab_features, continuous_features, tab_input_dim):
    """
    Train a single model on combined dataset with per-dataset tracking.

    Returns dict with:
      - fold_results: list of per-fold metrics (combined + D1 + D2)
      - aggregate_metrics: mean/std across folds
      - overall_metrics: metrics on concatenated predictions
      - per_dataset_overall: D1 and D2 overall metrics
      - predictions: all predictions, targets, dataset flags, gates
    """
    print(f"\n{'='*60}")
    print(f"TRAINING: {MODEL_DISPLAY_NAMES[model_name]}")
    print(f"{'='*60}")

    fold_results = []
    all_preds = []
    all_targets = []
    all_ds_flags = []
    all_gates = []

    model_dir = results_dir / 'models'
    model_dir.mkdir(exist_ok=True)

    common_tab_dim = tab_input_dim - len(MASKED_FEATURES) * 2
    tab_mix_indices = (
        list(range(len(continuous_features)))
        + list(range(common_tab_dim, common_tab_dim + len(MASKED_FEATURES)))
    )

    fold_pbar = tqdm(enumerate(fold_splits), total=len(fold_splits),
                     desc=f"Training {model_name}", position=0)

    for fold, (train_idx, val_idx) in fold_pbar:
        tqdm.write(f"\n--- Fold {fold+1}/{len(fold_splits)} ---")

        train_df = df.iloc[train_idx].copy()
        val_df = df.iloc[val_idx].copy()

        # Create datasets based on model type
        # All models use CombinedDataset with masked features on combined dataset
        train_dataset_cls = CombinedDatasetWithFlag if USE_MIXUP else CombinedDataset
        train_ds = train_dataset_cls(
            train_df, D1_EMBEDDING_DIR, D2_EMBEDDING_DIR,
            common_tab_features, MASKED_FEATURES, training=True,
            continuous_features=continuous_features,
            audio_emb_dim=AUDIO_EMB_DIM,
            missing_embedding_policy=MISSING_EMBEDDING_POLICY
        )
        val_ds = CombinedDataset(
            val_df, D1_EMBEDDING_DIR, D2_EMBEDDING_DIR,
            common_tab_features, MASKED_FEATURES,
            tab_scaler=train_ds.scaler, training=False,
            continuous_features=continuous_features,
            audio_emb_dim=AUDIO_EMB_DIM,
            missing_embedding_policy=MISSING_EMBEDDING_POLICY
        )

        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                                  num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                                num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

        # Create model
        if model_name == 'audio_only':
            model = MODEL_REGISTRY[model_name](
                audio_emb_dim=AUDIO_EMB_DIM,
                hidden_dim=HIDDEN_DIM,
                dropout=DROPOUT_RATE
            )
        elif model_name == 'tabular_only':
            model = MODEL_REGISTRY[model_name](
                tab_dim=tab_input_dim,
                hidden_dim=HIDDEN_DIM,
                dropout=DROPOUT_RATE
            )
        else:  # hybrid models
            model = MODEL_REGISTRY[model_name](
                audio_emb_dim=AUDIO_EMB_DIM,
                tab_dim=tab_input_dim,
                hidden_dim=HIDDEN_DIM,
                dropout=DROPOUT_RATE
            )

        model = model.to(DEVICE)

        if fold == 0:
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            tqdm.write(f"  Parameters: {n_params:,}")
            tqdm.write(
                f"  MixUp: {'enabled' if USE_MIXUP else 'disabled'} "
                f"(alpha={MIXUP_ALPHA}, prob={MIXUP_PROB}, "
                f"within_dataset={MIXUP_WITHIN_DATASET}, tabular={MIXUP_TABULAR_MODE})"
            )

        optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
        criterion = nn.MSELoss()

        best_val_loss = float('inf')
        patience_counter = 0

        epoch_pbar = tqdm(range(EPOCHS), desc=f"Fold {fold+1}", position=1, leave=False)

        for epoch in epoch_pbar:
            train_loss = train_epoch(model, train_loader, optimizer, criterion,
                                     epoch + 1, EPOCHS, model_name,
                                     tab_mix_indices=tab_mix_indices)
            val_loss, val_metrics = evaluate(model, val_loader, criterion, model_name,
                                             desc=f"Val Fold {fold+1}")

            epoch_pbar.set_postfix({
                'tr': f'{train_loss:.3f}',
                'val': f'{val_loss:.3f}',
                'r2': f'{val_metrics["r2"]:.3f}',
                'best': f'{best_val_loss:.3f}'
            })

            if epoch % 10 == 0:
                tqdm.write(f"  Epoch {epoch+1:3d}: train={train_loss:.4f}, "
                           f"val={val_loss:.4f}, R²={val_metrics['r2']:.4f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'val_loss': val_loss,
                    'val_metrics': val_metrics,
                    'epoch': epoch
                }, model_dir / f"{model_name}_fold{fold+1}.pth")
            else:
                patience_counter += 1
                if patience_counter >= PATIENCE:
                    tqdm.write(f"  Early stopping at epoch {epoch+1}")
                    break

        # Load best model and evaluate with predictions
        checkpoint = torch.load(model_dir / f"{model_name}_fold{fold+1}.pth",
                                map_location=DEVICE)
        model.load_state_dict(checkpoint['model_state_dict'])

        val_loss, val_metrics, preds, targets, gates = evaluate(
            model, val_loader, criterion, model_name, return_predictions=True,
            desc=f"Final Fold {fold+1}"
        )

        # Compute per-dataset metrics
        ds_flags_val = np.asarray(val_ds.datasets)
        d1_mask = ds_flags_val == 'D1'
        d2_mask = ds_flags_val == 'D2'

        preds_arr = np.array(preds)
        targets_arr = np.array(targets)

        d1_metrics = compute_metrics(preds_arr[d1_mask], targets_arr[d1_mask]) if d1_mask.any() else {}
        d2_metrics = compute_metrics(preds_arr[d2_mask], targets_arr[d2_mask]) if d2_mask.any() else {}

        tqdm.write(f"\n  Fold {fold+1} Results:")
        tqdm.write(f"    Combined: R²={val_metrics['r2']:.4f}, RMSE={val_metrics['rmse']:.4f}")
        if d1_metrics:
            tqdm.write(f"    D1 only:  R²={d1_metrics['r2']:.4f}, RMSE={d1_metrics['rmse']:.4f}")
        if d2_metrics:
            tqdm.write(f"    D2 only:  R²={d2_metrics['r2']:.4f}, RMSE={d2_metrics['rmse']:.4f}")

        fold_pbar.set_postfix({
            'r2': f'{val_metrics["r2"]:.4f}',
            'rmse': f'{val_metrics["rmse"]:.4f}'
        })

        fold_results.append({
            'fold': fold + 1,
            **{f'combined_{k}': v for k, v in val_metrics.items()},
            **{f'd1_{k}': v for k, v in d1_metrics.items()},
            **{f'd2_{k}': v for k, v in d2_metrics.items()},
        })

        all_preds.extend([float(p) for p in preds])
        all_targets.extend([float(t) for t in targets])
        all_ds_flags.extend(ds_flags_val.tolist())
        if gates:
            all_gates.extend(gates)

    # Aggregate metrics
    def agg(key):
        vals = [f[key] for f in fold_results if key in f]
        return float(np.mean(vals)), float(np.std(vals))

    metric_keys = ['r2', 'rmse', 'mae', 'spearman']
    prefixes = ['combined', 'd1', 'd2']

    aggregate = {}
    for prefix in prefixes:
        for m in metric_keys:
            key = f'{prefix}_{m}'
            mean, std = agg(key)
            aggregate[f'{key}_mean'] = mean
            aggregate[f'{key}_std'] = std

    # Overall metrics
    overall = compute_metrics(all_preds, all_targets)

    all_ds_arr = np.array(all_ds_flags)
    all_preds_arr = np.array(all_preds)
    all_targets_arr = np.array(all_targets)

    d1_overall = compute_metrics(all_preds_arr[all_ds_arr == 'D1'],
                                  all_targets_arr[all_ds_arr == 'D1'])
    d2_overall = compute_metrics(all_preds_arr[all_ds_arr == 'D2'],
                                  all_targets_arr[all_ds_arr == 'D2'])

    results = {
        'model_name': model_name,
        'display_name': MODEL_DISPLAY_NAMES[model_name],
        'training_config': {
            'use_mixup': USE_MIXUP,
            'mixup_alpha': MIXUP_ALPHA,
            'mixup_prob': MIXUP_PROB,
            'mixup_within_dataset': MIXUP_WITHIN_DATASET,
            'mixup_tabular_mode': MIXUP_TABULAR_MODE,
            'mixed_tabular_indices': tab_mix_indices,
        },
        'fold_results': fold_results,
        'aggregate_metrics': aggregate,
        'overall_metrics': overall,
        'per_dataset_overall': {'D1': d1_overall, 'D2': d2_overall},
        'predictions': {
            'preds': all_preds,
            'targets': all_targets,
            'datasets': all_ds_flags,
            'gates': all_gates if all_gates else None,
        }
    }

    # Save
    metrics_dir = results_dir / 'metrics'
    metrics_dir.mkdir(exist_ok=True)
    with open(metrics_dir / f"{model_name}_combined_results.json", 'w') as f:
        json.dump(results, f, indent=2)

    return results


# ── Summary printing ──────────────────────────────────────────────────────────
def print_summary(all_results):
    """Print comparison table of all models."""
    print(f"\n{'='*80}")
    print("COMBINED DATASET RESULTS SUMMARY")
    print(f"{'='*80}")

    print(f"\n{'Model':<20} {'Combined R²':<18} {'D1-only R²':<18} {'D2-only R²':<18}")
    print("-" * 80)

    for model_name in ['audio_only', 'tabular_only', 'hybrid_concat', 'hybrid_gated']:
        if model_name not in all_results:
            continue

        res = all_results[model_name]
        agg = res['aggregate_metrics']

        combined_str = f"{agg['combined_r2_mean']:.4f} ± {agg['combined_r2_std']:.4f}"
        d1_str = f"{agg.get('d1_r2_mean', 0):.4f} ± {agg.get('d1_r2_std', 0):.4f}"
        d2_str = f"{agg.get('d2_r2_mean', 0):.4f} ± {agg.get('d2_r2_std', 0):.4f}"

        print(f"{MODEL_DISPLAY_NAMES[model_name]:<20} {combined_str:<18} {d1_str:<18} {d2_str:<18}")

    print("\nD1/D2 differences are dataset-specific diagnostics, not causal effects.")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Train all models on combined dataset")
    parser.add_argument('--models', nargs='+', choices=list(MODEL_REGISTRY.keys()),
                       help='Specific models to train')
    parser.add_argument('--all', action='store_true',
                       help='Train all models')
    parser.add_argument('--feature-config', default=DEFAULT_FEATURE_CONFIG,
                       choices=list(FEATURE_CONFIGS.keys()),
                       help='Single tabular feature configuration to train')
    parser.add_argument('--feature-configs', nargs='+',
                       choices=list(FEATURE_CONFIGS.keys()) + ['all'],
                       help='Train multiple tabular feature configurations')
    args = parser.parse_args()

    if args.all:
        models_to_train = list(MODEL_REGISTRY.keys())
    elif args.models:
        models_to_train = args.models
    else:
        print("Specify --all or --models <model_name>")
        return
    feature_keys = resolve_feature_configs(args)

    print("="*60)
    print("COMBINED DATASET TRAINING")
    print("="*60)
    print(f"Models: {[MODEL_DISPLAY_NAMES[m] for m in models_to_train]}")
    print(f"Feature configs: {[FEATURE_CONFIGS[k]['label'] for k in feature_keys]}")
    print(f"Device: {DEVICE}")
    print(f"Missing embedding policy: {MISSING_EMBEDDING_POLICY}")
    print(f"MixUp: {'enabled' if USE_MIXUP else 'disabled'}")
    if USE_MIXUP:
        print(f"  alpha={MIXUP_ALPHA}, prob={MIXUP_PROB}, "
              f"within_dataset={MIXUP_WITHIN_DATASET}, tabular={MIXUP_TABULAR_MODE}")

    # Load combined dataset
    print(f"\nLoading combined dataset from {COMBINED_EXCEL_PATH}...")
    df_all = pd.read_excel(COMBINED_EXCEL_PATH)
    df_all[GROUP_COL] = df_all[GROUP_COL].astype(str)  # Handle mixed int/str IDs

    grand_start = time.time()

    for feature_key in feature_keys:
        feature_cfg = FEATURE_CONFIGS[feature_key]
        common_tab_features = list(feature_cfg["features"])
        continuous_features = list(feature_cfg["continuous"])
        tab_input_dim = len(common_tab_features) + len(MASKED_FEATURES) * 2
        results_dir = make_results_dir(feature_key)

        missing_cols = [c for c in common_tab_features + [TARGET_COL] if c not in df_all.columns]
        if missing_cols:
            raise KeyError(
                f"Feature config '{feature_key}' references missing columns: {missing_cols}"
            )

        df = df_all.dropna(subset=common_tab_features + [TARGET_COL]).reset_index(drop=True)

        print(f"\n{'='*60}")
        print(f"FEATURE CONFIG: {feature_cfg['label']} ({feature_key})")
        print(f"{'='*60}")
        print(f"Features: {common_tab_features}")
        print(f"Continuous: {continuous_features}")
        print(f"Tabular dim: {tab_input_dim}")
        print(f"Results: {results_dir}")
        print(f"Total samples: {len(df):,}")
        print(f"  D1: {(df['Dataset']=='D1').sum():,}")
        print(f"  D2: {(df['Dataset']=='D2').sum():,}")
        print(f"  Unique participants: {df[GROUP_COL].nunique()}")

        # Create GroupKFold splits per feature config because missing rows can differ.
        gkf = GroupKFold(n_splits=N_FOLDS)
        groups = df[GROUP_COL].values
        fold_splits = list(gkf.split(df.index.values, df[TARGET_COL].values, groups))

        all_results = {}
        feature_start = time.time()

        for model_name in models_to_train:
            model_start = time.time()
            results = train_model(
                model_name, df, fold_splits, results_dir,
                common_tab_features, continuous_features, tab_input_dim
            )
            all_results[model_name] = results

            elapsed = (time.time() - model_start) / 60
            print(f"\n{MODEL_DISPLAY_NAMES[model_name]} completed in {elapsed:.1f} minutes")
        feature_elapsed = (time.time() - feature_start) / 60

        # Print summary
        print_summary(all_results)

        print(f"\nFeature config completed in {feature_elapsed:.1f} minutes")
        print(f"\nResults saved to: {results_dir}")

    total_elapsed = (time.time() - grand_start) / 60
    print(f"\nTotal training time: {total_elapsed:.1f} minutes")
    print("\nSummarize saved results: python summarize_combined_results.py")


if __name__ == "__main__":
    main()
