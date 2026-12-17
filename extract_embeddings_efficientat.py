# extract_embeddings_efficientat.py
"""
Extract audio embeddings from D1 and D2 recordings using EfficientAT MobileNetV3
models pre-trained on AudioSet, as a drop-in replacement for CNN14 embeddings.

The model's forward() returns (logits, features), where features is the
global-average-pooled output of the final convolutional block.

Prerequisites:
  1. Clone EfficientAT into a sibling folder called 'EfficientAT':
         git clone https://github.com/fschmid56/EfficientAT
  2. Install EfficientAT dependencies:
         pip install timm torch torchaudio torchvision
"""

from __future__ import annotations

import sys
import os
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchaudio

warnings.filterwarnings("ignore")

# ── Locate project and EfficientAT ────────────────────────────────────────────

BASE_DIR       = Path(__file__).parent.absolute()
EFFICIENTAT_DIR = BASE_DIR / "EfficientAT"

def efficientat_components():
    """Load the optional upstream checkout only when extracting embeddings."""
    if not EFFICIENTAT_DIR.is_dir():
        raise FileNotFoundError(
            f"EfficientAT not found at {EFFICIENTAT_DIR}. "
            "Follow the checkout instructions in README.md."
        )
    checkout = str(EFFICIENTAT_DIR.resolve())
    if checkout not in sys.path:
        sys.path.insert(0, checkout)
    # Upstream helpers read metadata using paths relative to their checkout.
    original_cwd = Path.cwd()
    try:
        os.chdir(checkout)
        from models.mn.model import get_model
        from models.preprocess import AugmentMelSTFT
        from helpers.utils import NAME_TO_WIDTH
    finally:
        os.chdir(original_cwd)

    return get_model, AugmentMelSTFT, NAME_TO_WIDTH


# ── Import project config ──────────────────────────────────────────────────────

try:
    from config_combined import (
        COMBINED_EXCEL_PATH,
        AUDIO_FILENAME_COL,
        DATASET_FLAG_COL,
        SAMPLE_RATE,
        EXPECTED_SECONDS,
        DEVICE,
    )
except ImportError:
    print("[ERROR] Could not import config_combined.py. Ensure this script is in the project root.")
    sys.exit(1)


# ── Audio preprocessing ────────────────────────────────────────────────────────

MEL_SAMPLE_RATE = 32_000      # EfficientAT default
EXPECTED_SAMPLES = int(EXPECTED_SECONDS * MEL_SAMPLE_RATE)   # 320,000 for 10s

def load_and_preprocess(
    audio_path: Path,
    mel_transform: AugmentMelSTFT,
    device: torch.device,
) -> torch.Tensor:
    """
    Load audio and use official EfficientAT preprocessor for consistency.
    """
    waveform, sr = torchaudio.load(str(audio_path))

    # Convert to mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Resample if needed
    if sr != MEL_SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=MEL_SAMPLE_RATE)
        waveform = resampler(waveform)

    # Pad or trim to EXPECTED_SAMPLES
    n_samples = waveform.shape[-1]
    if n_samples < EXPECTED_SAMPLES:
        pad_amount = EXPECTED_SAMPLES - n_samples
        waveform = torch.nn.functional.pad(waveform, (0, pad_amount))
    elif n_samples > EXPECTED_SAMPLES:
        waveform = waveform[..., :EXPECTED_SAMPLES]

    waveform = waveform.to(device)

    # Use official preprocessor (handles log-mel and normalization)
    # Mel transform expects (batch, time)
    log_mel = mel_transform(waveform)  # (1, n_mels, n_frames)

    # Model expects (batch, 1, n_mels, n_frames)
    log_mel = log_mel.unsqueeze(1)

    return log_mel


# ── Model loader ───────────────────────────────────────────────────────────────

def load_efficientat(model_name: str, device: torch.device) -> torch.nn.Module:
    """Load model and determine embedding dimension."""
    get_model, _, NAME_TO_WIDTH = efficientat_components()
    width_mult = NAME_TO_WIDTH(model_name)

    print(f"Loading EfficientAT model: {model_name} (width_mult={width_mult})")

    # AudioSet default settings
    model = get_model(
        pretrained_name=model_name,
        width_mult=width_mult,
        num_classes=527,
        head_type="mlp",
        input_dim_f=128,
        input_dim_t=1000,
    )
    model.eval()
    model.to(device)

    with torch.no_grad():
        dummy = torch.zeros(1, 1, 128, 1000, device=device)
        _, features = model(dummy)
        emb_dim = features.shape[-1]

    print(f"  Embedding dimension: {emb_dim}")
    return model, emb_dim


# ── File discovery ─────────────────────────────────────────────────────────────

def discover_audio_files(df: pd.DataFrame, d1_audio_dir: Path, d2_audio_dir: Path) -> tuple:
    """
    Build a mapping keyed by (dataset, output_stem).

    Handles:
      - D1 naming variations (fuzzy matching in annex63_salford)
      - D2 segmentation (_seg1, _seg2 suffixes)
    """
    records = {}
    missing = []

    # 1. Pre-scan D1 directory for fast lookup
    print(f"  Scanning D1 directory: {d1_audio_dir}")
    d1_files = list(d1_audio_dir.glob("*.wav"))
    d1_lookup = {f.stem.lower(): f for f in d1_files}
    print(f"  Found {len(d1_files)} files in D1 audio dir.")

    # 2. Pre-scan D2 directory
    print(f"  Scanning D2 directory: {d2_audio_dir}")
    d2_files = list(d2_audio_dir.glob("*.wav"))
    d2_lookup = {f.stem.lower(): f for f in d2_files}
    print(f"  Found {len(d2_files)} files in D2 audio dir.")

    unique_recordings = df.drop_duplicates(subset=[AUDIO_FILENAME_COL, DATASET_FLAG_COL])

    for _, row in unique_recordings.iterrows():
        recording = str(row[AUDIO_FILENAME_COL])
        dataset   = str(row[DATASET_FLAG_COL])

        # Strip extension if present
        base = Path(recording).stem
        base_low = base.lower()

        if dataset == "D1":
            # Try direct match, then fuzzy match for D1
            if base_low in d1_lookup:
                audio_path = d1_lookup[base_low]
                records[(dataset, base)] = {"audio_path": audio_path, "dataset": "D1"}
            else:
                # Try more aggressive fuzzy matching for D1 (e.g. partial strings)
                matches = [path for stem_low, path in d1_lookup.items()
                           if base_low in stem_low or stem_low in base_low]
                if len(matches) > 1:
                    raise ValueError(f"Ambiguous D1 audio match for {recording}: {matches}")
                if matches:
                    records[(dataset, base)] = {"audio_path": matches[0], "dataset": "D1"}
                else:
                    missing.append((dataset, recording))

        elif dataset == "D2":
            # For D2, we check for _seg1 and _seg2
            found_any = False
            for suffix in ["", "_seg1", "_seg2"]:
                cand = (base + suffix).lower()
                if cand in d2_lookup:
                    audio_path = d2_lookup[cand]
                    records[(dataset, base + suffix)] = {"audio_path": audio_path, "dataset": "D2"}
                    found_any = True

            if not found_any:
                missing.append((dataset, recording))
        else:
            raise ValueError(f"Unknown dataset label: {dataset!r}; expected D1 or D2")

    return records, missing


# ── Embedding extraction ───────────────────────────────────────────────────────

def extract_embeddings(records, model, mel_transform, d1_out_dir, d2_out_dir, device, overwrite=False):
    summary = {"processed": 0, "skipped": 0, "failed": 0, "failed_files": []}
    total = len(records)

    for i, ((_, stem), info) in enumerate(records.items(), start=1):
        dataset   = info["dataset"]
        audio_path = info["audio_path"]
        out_dir   = d1_out_dir if dataset == "D1" else d2_out_dir
        out_path  = out_dir / f"{stem}.pt"

        prefix = f"[{i:>5}/{total}] {dataset} {stem}"

        if out_path.exists() and not overwrite:
            summary["skipped"] += 1
            continue

        try:
            with torch.no_grad():
                log_mel = load_and_preprocess(audio_path, mel_transform, device)
                _, features = model(log_mel)
                embedding = features.squeeze(0).cpu()

            torch.save(embedding, out_path)
            print(f"{prefix} -> saved {tuple(embedding.shape)}")
            summary["processed"] += 1
        except Exception as exc:
            print(f"{prefix} -> FAILED: {exc}")
            summary["failed"] += 1
            summary["failed_files"].append(str(audio_path))

    return summary


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Extract EfficientAT embeddings.")
    parser.add_argument("--model", default="mn10_as", help="Model variant (default: mn10_as)")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing files")
    parser.add_argument("--dry-run", action="store_true", help="Dry run only")
    parser.add_argument("--d1-audio-dir", type=Path,
                        default=BASE_DIR / "Audio" / "annex63_salford")
    parser.add_argument("--d2-audio-dir", type=Path,
                        default=BASE_DIR / "Audio" / "segments_10s_p1_32k")
    args = parser.parse_args()

    d1_audio_dir = args.d1_audio_dir
    d2_audio_dir = args.d2_audio_dir

    model_tag = args.model.replace("_as", "").replace("_", "")
    d1_out_dir = BASE_DIR / "Data" / f"embeddings_d1_{model_tag}"
    d2_out_dir = BASE_DIR / "Data" / f"embeddings_d2_{model_tag}"

    print("=" * 70)
    print("EFFICIENTAT EMBEDDING EXTRACTION")
    print("=" * 70)
    print(f"  Model:      {args.model}")
    print(f"  D1 Audio:   {d1_audio_dir}")
    print(f"  D2 Audio:   {d2_audio_dir}")
    print(f"  D1 Output:  {d1_out_dir}")
    print(f"  D2 Output:  {d2_out_dir}")

    if not COMBINED_EXCEL_PATH.exists():
        print(f"[ERROR] Excel not found: {COMBINED_EXCEL_PATH}")
        sys.exit(1)

    df = pd.read_excel(COMBINED_EXCEL_PATH)
    records, missing = discover_audio_files(df, d1_audio_dir, d2_audio_dir)

    print(f"  Found: {len(records)} | Missing: {len(missing)}")
    if missing:
        for dataset, recording in missing:
            print(f"  [{dataset}] {recording}")
        raise SystemExit("Missing audio recordings; resolve coverage before extraction.")
    if not records:
        raise SystemExit("No audio recordings found.")

    if args.dry_run:
        print("\nDry run complete.")
        return

    d1_out_dir.mkdir(parents=True, exist_ok=True)
    d2_out_dir.mkdir(parents=True, exist_ok=True)

    model, emb_dim = load_efficientat(args.model, DEVICE)

    # Initialize official preprocessor
    _, AugmentMelSTFT, _ = efficientat_components()
    mel_transform = AugmentMelSTFT(n_mels=128, sr=MEL_SAMPLE_RATE, win_length=800, hopsize=320)
    mel_transform.to(DEVICE)
    mel_transform.eval()

    summary = extract_embeddings(records, model, mel_transform, d1_out_dir, d2_out_dir, DEVICE, args.overwrite)

    print("\nExtraction Summary:")
    print(f"  Processed: {summary['processed']} | Skipped: {summary['skipped']} | Failed: {summary['failed']}")

    print(f"\nUpdate config_combined.py with:")
    print(f"  AUDIO_EMB_DIM = {emb_dim}")
    print(f"  D1_EMBEDDING_DIR = BASE_DIR / 'Data' / 'embeddings_d1_{model_tag}'")
    print(f"  D2_EMBEDDING_DIR = BASE_DIR / 'Data' / 'embeddings_d2_{model_tag}'")
    if summary["failed"]:
        raise SystemExit("Embedding extraction failed for one or more recordings.")

if __name__ == "__main__":
    main()
