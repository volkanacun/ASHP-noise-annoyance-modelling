# baseline_models.py
"""
Model architectures for baseline comparison study.

Models:
  A. Audio-only: EfficientAT embedding → regressor
  B. Tabular-only: Structured predictors → regressor
  C. Hybrid-Concat: Simple concatenation of audio and tabular
  D. Hybrid-Gated: Gated fusion of projected audio and tabular features
"""

import torch
import torch.nn as nn


class AudioOnlyRegressor(nn.Module):
    """
    Model A: Audio-only baseline.
    Takes pre-computed EfficientAT embeddings and predicts annoyance.

    Architecture:
        Audio Embedding (960) → Projection → Regressor → Annoyance (1)
    """

    def __init__(self, audio_emb_dim=960, hidden_dim=64, dropout=0.3):
        super().__init__()

        self.projection = nn.Sequential(
            nn.Linear(audio_emb_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout)
        )

        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(self, audio_emb):
        """
        Args:
            audio_emb: (batch_size, audio_emb_dim) pre-computed embeddings

        Returns:
            pred: (batch_size, 1) annoyance predictions
            None: placeholder for gate weights (for consistent API)
        """
        h = self.projection(audio_emb)
        pred = self.regressor(h)
        return pred, None


class TabularOnlyRegressor(nn.Module):
    """
    Model B: Tabular-only baseline.
    Takes psychoacoustic features and predicts annoyance.

    Architecture:
        Tabular Features (tab_dim) → Projection → Regressor → Annoyance (1)
    """

    def __init__(self, tab_dim=8, hidden_dim=64, dropout=0.3):
        super().__init__()

        self.projection = nn.Sequential(
            nn.Linear(tab_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout)
        )

        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(self, tab_features):
        """
        Args:
            tab_features: (batch_size, tab_dim) psychoacoustic features

        Returns:
            pred: (batch_size, 1) annoyance predictions
            None: placeholder for gate weights
        """
        h = self.projection(tab_features)
        pred = self.regressor(h)
        return pred, None


class HybridConcatRegressor(nn.Module):
    """
    Model C: Hybrid with simple concatenation.
    Concatenates audio and tabular features without learned weighting.

    Architecture:
        Audio (960) → Projection (64) ┐
                                        ├→ Concat (128) → Regressor → Annoyance
        Tabular (tab_dim) → Projection (64) ┘
    """

    def __init__(self, audio_emb_dim=960, tab_dim=8, hidden_dim=64, dropout=0.3):
        super().__init__()

        # Separate projection heads
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_emb_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout)
        )

        self.tab_proj = nn.Sequential(
            nn.Linear(tab_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout)
        )

        # Regressor on concatenated features
        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, audio_emb, tab_features):
        """
        Args:
            audio_emb: (batch_size, audio_emb_dim)
            tab_features: (batch_size, tab_dim)

        Returns:
            pred: (batch_size, 1)
            None: placeholder for gate weights
        """
        audio_h = self.audio_proj(audio_emb)
        tab_h = self.tab_proj(tab_features)

        # Simple concatenation
        combined = torch.cat([audio_h, tab_h], dim=1)
        pred = self.regressor(combined)

        return pred, None


class HybridGatedRegressor(nn.Module):
    """
    Model D: Hybrid with gated fusion (current approach).
    Uses learned attention gates to weight audio vs. tabular pathways.

    Architecture:
        Audio (960) → Projection (64) ┐
                                        ├→ Gate Network → Weighted Fusion → Regressor
        Tabular (tab_dim) → Projection (64) ┘

    Uses cached audio embeddings and the selected structured predictor set.
    """

    def __init__(self, audio_emb_dim=960, tab_dim=8, hidden_dim=64, dropout=0.3):
        super().__init__()

        # Projection heads
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_emb_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout)
        )

        self.tab_proj = nn.Sequential(
            nn.Linear(tab_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout)
        )

        # Gated attention network
        self.gate_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
            nn.Softmax(dim=1)  # Output: (gate_audio, gate_tab)
        )

        # Final regressor
        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, audio_emb, tab_features):
        """
        Args:
            audio_emb: (batch_size, audio_emb_dim)
            tab_features: (batch_size, tab_dim)

        Returns:
            pred: (batch_size, 1) annoyance predictions
            gates: (batch_size, 2) gate weights [audio_weight, tabular_weight]
        """
        # Project both modalities
        audio_h = self.audio_proj(audio_emb)
        tab_h = self.tab_proj(tab_features)

        # Compute gates
        combined = torch.cat([audio_h, tab_h], dim=1)
        gates = self.gate_net(combined)  # (batch, 2)

        # Apply gating
        gate_audio = gates[:, 0:1]  # (batch, 1)
        gate_tab = gates[:, 1:2]    # (batch, 1)

        fused_h = (gate_audio * audio_h) + (gate_tab * tab_h)

        # Prediction
        pred = self.regressor(fused_h)

        return pred, gates


def get_model(model_name, **kwargs):
    """
    Factory function to create models.

    Args:
        model_name: One of ['audio_only', 'tabular_only', 'hybrid_concat', 'hybrid_gated']
        **kwargs: Model-specific arguments

    Returns:
        Model instance
    """
    models = {
        'audio_only': AudioOnlyRegressor,
        'tabular_only': TabularOnlyRegressor,
        'hybrid_concat': HybridConcatRegressor,
        'hybrid_gated': HybridGatedRegressor,
    }

    if model_name not in models:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(models.keys())}")

    return models[model_name](**kwargs)


def count_parameters(model):
    """Count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    print("Testing model architectures...\n")

    batch_size = 8
    audio_emb_dim = 960
    tab_dim = 8

    # Test Model A: Audio-only
    print("=" * 50)
    print("Model A: Audio-only")
    print("=" * 50)
    model_a = AudioOnlyRegressor(audio_emb_dim=audio_emb_dim)
    audio_emb = torch.randn(batch_size, audio_emb_dim)
    pred, gates = model_a(audio_emb)
    print(f"Input: {audio_emb.shape}")
    print(f"Output: {pred.shape}")
    print(f"Parameters: {count_parameters(model_a):,}")
    print(f"Gates: {gates}\n")

    # Test Model B: Tabular-only
    print("=" * 50)
    print("Model B: Tabular-only")
    print("=" * 50)
    model_b = TabularOnlyRegressor(tab_dim=tab_dim)
    tab = torch.randn(batch_size, tab_dim)
    pred, gates = model_b(tab)
    print(f"Input: {tab.shape}")
    print(f"Output: {pred.shape}")
    print(f"Parameters: {count_parameters(model_b):,}")
    print(f"Gates: {gates}\n")

    # Test Model C: Hybrid-Concat
    print("=" * 50)
    print("Model C: Hybrid-Concat")
    print("=" * 50)
    model_c = HybridConcatRegressor(audio_emb_dim=audio_emb_dim, tab_dim=tab_dim)
    pred, gates = model_c(audio_emb, tab)
    print(f"Input: audio={audio_emb.shape}, tab={tab.shape}")
    print(f"Output: {pred.shape}")
    print(f"Parameters: {count_parameters(model_c):,}")
    print(f"Gates: {gates}\n")

    # Test Model D: Hybrid-Gated
    print("=" * 50)
    print("Model D: Hybrid-Gated")
    print("=" * 50)
    model_d = HybridGatedRegressor(audio_emb_dim=audio_emb_dim, tab_dim=tab_dim)
    pred, gates = model_d(audio_emb, tab)
    print(f"Input: audio={audio_emb.shape}, tab={tab.shape}")
    print(f"Output: {pred.shape}")
    print(f"Parameters: {count_parameters(model_d):,}")
    print(f"Gate weights shape: {gates.shape}")
    print(f"Sample gates (first 3): {gates[:3]}\n")

    print("✓ All model tests passed!")
