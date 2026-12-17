"""Synthetic checks; no study records, audio, or pretrained weights required."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from sklearn.model_selection import GroupKFold

import baseline_models as models
import config_combined as config
from datasets_combined_EffAT import CombinedDataset
import extract_embeddings_efficientat as extraction
import harmonize_datasets as harmonization
import collinearity_comparison_paper as collinearity
import diagnose_tonality as tonality
import summarize_combined_results as summary
import train_all_combined as training


def synthetic_data(root):
    d1, d2 = root / "d1", root / "d2"
    d1.mkdir()
    d2.mkdir()
    rows = []
    for i in range(16):
        dataset = "D1" if i < 8 else "D2"
        recording = f"clip_{i}"
        rows.append({
            "Recording": recording + ".wav",
            "Universal_ID": f"synthetic_{i // 2}",
            "Dataset": dataset,
            "Annoyance": float(1 + i % 9),
            "PA": float(i + 1),
            "binary": float(i % 2),
            "Arousal": np.nan if dataset == "D1" else float(i - 6),
            "Valence": np.nan if dataset == "D1" else float(20 - i),
        })
        if dataset == "D1":
            torch.save(torch.full((960,), float(i)), d1 / f"{recording}.pt")
        else:
            for segment, offset in [(1, 0.0), (2, 2.0)]:
                torch.save(torch.full((960,), i + offset),
                           d2 / f"{recording}_seg{segment}.pt")
    return pd.DataFrame(rows), d1, d2


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.df, self.d1, self.d2 = synthetic_data(Path(self.temp.name))

    def dataset(self, df=None, **kwargs):
        return CombinedDataset(
            self.df if df is None else df, self.d1, self.d2,
            ["PA", "binary"], ["Arousal", "Valence"],
            continuous_features=["PA"], **kwargs,
        )

    def test_masked_scaling_uses_observed_values_only(self):
        dataset = self.dataset()
        np.testing.assert_allclose(dataset.tabs[:8, 2:], 0.0)
        np.testing.assert_allclose(dataset.tabs[8:, -2:], 1.0)
        np.testing.assert_allclose(dataset.scaler.mean_, [8.5, 5.5, 8.5])
        np.testing.assert_allclose(dataset.tabs[:, 1], self.df["binary"])
        np.testing.assert_allclose(dataset.tabs[8:, 2:4].mean(axis=0), 0.0, atol=1e-6)

    def test_validation_reuses_training_scaler(self):
        train_ds = self.dataset(self.df.iloc[[0, 1, 8, 9]])
        means = train_ds.scaler.mean_.copy()
        val_df = self.df.iloc[[2, 10]].copy()
        val_df["PA"] = 1000.0
        val_ds = self.dataset(val_df, training=False, tab_scaler=train_ds.scaler)
        np.testing.assert_array_equal(train_ds.scaler.mean_, means)
        expected = (1000.0 - means[0]) / train_ds.scaler.scale_[0]
        np.testing.assert_allclose(val_ds.tabs[:, 0], expected, rtol=1e-6)

    def test_d2_segments_are_averaged(self):
        embedding, _, _ = self.dataset()[8]
        torch.testing.assert_close(embedding, torch.full((960,), 9.0))

    def test_missing_embedding_policy(self):
        (self.d1 / "clip_0.pt").unlink()
        with self.assertRaises(FileNotFoundError):
            self.dataset()
        with contextlib.redirect_stdout(io.StringIO()):
            excluded = self.dataset(missing_embedding_policy="exclude")
            zeroed = self.dataset(missing_embedding_policy="zero")
            embedding, _, _ = zeroed[0]
        self.assertEqual(len(excluded), 15)
        torch.testing.assert_close(embedding, torch.zeros(960))

    def test_grouped_folds_keep_participants_together(self):
        for train_indices, val_indices in GroupKFold(n_splits=2).split(
            self.df, groups=self.df["Universal_ID"]
        ):
            self.assertTrue(set(self.df.iloc[train_indices]["Universal_ID"]).isdisjoint(
                self.df.iloc[val_indices]["Universal_ID"]
            ))


class ExtractionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.d1, self.d2 = self.root / "d1", self.root / "d2"
        self.d1.mkdir()
        self.d2.mkdir()

    def discover(self, rows):
        with contextlib.redirect_stdout(io.StringIO()):
            return extraction.discover_audio_files(pd.DataFrame(rows), self.d1, self.d2)

    def test_same_recording_stem_in_both_datasets_is_preserved(self):
        (self.d1 / "same.wav").touch()
        (self.d2 / "same.wav").touch()
        records, missing = self.discover([
            {"Recording": "same.wav", "Dataset": "D1"},
            {"Recording": "same.wav", "Dataset": "D2"},
        ])
        self.assertFalse(missing)
        self.assertEqual(set(records), {("D1", "same"), ("D2", "same")})

    def test_partial_match_uses_workbook_stem(self):
        (self.d1 / "prefix_clip.wav").touch()
        records, missing = self.discover([{"Recording": "clip.wav", "Dataset": "D1"}])
        self.assertFalse(missing)
        self.assertIn(("D1", "clip"), records)

    def test_ambiguous_partial_match_is_rejected(self):
        for name in ["prefix_clip.wav", "suffix_clip.wav"]:
            (self.d1 / name).touch()
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            self.discover([{"Recording": "clip.wav", "Dataset": "D1"}])

    def test_unknown_dataset_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown dataset"):
            self.discover([{"Recording": "clip.wav", "Dataset": "D3"}])

    def test_extraction_writes_separate_dataset_caches(self):
        records = {
            ("D1", "same"): {"audio_path": self.d1 / "same.wav", "dataset": "D1"},
            ("D2", "same"): {"audio_path": self.d2 / "same.wav", "dataset": "D2"},
        }

        class FakeModel(torch.nn.Module):
            def forward(self, values):
                return torch.zeros(1, 527), torch.ones(1, 960)

        with patch.object(extraction, "load_and_preprocess", return_value=torch.zeros(1)), \
                contextlib.redirect_stdout(io.StringIO()):
            result = extraction.extract_embeddings(
                records, FakeModel(), None, self.d1, self.d2, torch.device("cpu")
            )
        self.assertEqual(result["processed"], 2)
        for directory in [self.d1, self.d2]:
            self.assertEqual(torch.load(directory / "same.pt", weights_only=True).shape, (960,))

    def test_audio_is_mono_resampled_and_padded(self):
        audio = self.root / "stereo.wav"
        sf.write(audio, np.column_stack([np.ones(16000) * 0.2,
                                        np.ones(16000) * 0.4]), 16000, subtype="FLOAT")
        received = []

        def mel_transform(waveform):
            received.append(waveform.clone())
            return torch.zeros(1, 128, 1000)

        result = extraction.load_and_preprocess(audio, mel_transform, torch.device("cpu"))
        self.assertEqual(result.shape, (1, 1, 128, 1000))
        self.assertEqual(received[0].shape, (1, 320000))
        self.assertAlmostEqual(received[0][0, 16000].item(), 0.3, places=3)
        torch.testing.assert_close(received[0][0, 32000:], torch.zeros(288000))


class ModelAndTrainingTests(unittest.TestCase):
    def test_all_architectures_accept_efficientat_dimensions(self):
        audio, tab = torch.randn(4, 960), torch.randn(4, 6)
        for name, cls in training.MODEL_REGISTRY.items():
            with self.subTest(model=name):
                if name == "audio_only":
                    model, inputs = cls(), (audio,)
                elif name == "tabular_only":
                    model, inputs = cls(tab_dim=6), (tab,)
                else:
                    model, inputs = cls(tab_dim=6), (audio, tab)
                pred, gates = model(*inputs)
                self.assertEqual(pred.shape, (4, 1))
                if name == "hybrid_gated":
                    torch.testing.assert_close(gates.sum(dim=1), torch.ones(4))

    def test_mixup_preserves_dataset_boundary_and_categorical_fields(self):
        audio = torch.tensor([[0.0], [2.0], [100.0], [102.0]])
        tab = torch.tensor([[0.0, 0.0, 0.0], [2.0, 1.0, 0.0],
                            [100.0, 0.0, 1.0], [102.0, 1.0, 1.0]])
        with patch.multiple(training, USE_MIXUP=True, MIXUP_PROB=1.0,
                            MIXUP_WITHIN_DATASET=True, MIXUP_TABULAR_MODE="continuous"):
            mixed_audio, mixed_tab, mixed_targets = training.apply_mixup(
                audio, tab, audio.clone(), ["D1", "D1", "D2", "D2"], [0]
            )
        self.assertTrue(torch.all(mixed_audio[:2] <= 2.0))
        self.assertTrue(torch.all(mixed_audio[2:] >= 100.0))
        torch.testing.assert_close(mixed_tab[:, 1:], tab[:, 1:])
        torch.testing.assert_close(mixed_targets, mixed_audio)

    def test_small_training_run_and_result_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            df, d1, d2 = synthetic_data(root)
            results_root = root / "Results"
            result_dir = results_root / "synthetic"
            result_dir.mkdir(parents=True)
            splits = list(GroupKFold(n_splits=2).split(df, groups=df["Universal_ID"]))
            original_threads = torch.get_num_threads()
            self.addCleanup(torch.set_num_threads, original_threads)
            torch.set_num_threads(1)
            with patch.multiple(training, D1_EMBEDDING_DIR=d1, D2_EMBEDDING_DIR=d2,
                                DEVICE=torch.device("cpu"), EPOCHS=1, PATIENCE=1,
                                BATCH_SIZE=8, NUM_WORKERS=0, PIN_MEMORY=False), \
                    contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                for name in training.MODEL_REGISTRY:
                    result = training.train_model(
                        name, df, splits, result_dir, ["PA", "binary"], ["PA"], 6
                    )
                    self.assertEqual(len(result["predictions"]["preds"]), len(df))
                    self.assertEqual(len(result["fold_results"]), 2)
                    self.assertTrue(np.isfinite(result["overall_metrics"]["rmse"]))
            collected = summary.collect_results(results_root)
            self.assertEqual(len(collected), 4)
            self.assertEqual(set(collected["Fold_Count"]), {2})
            self.assertTrue(collected["Fold_Combined_RMSE_Mean"].notna().all())
            csv_path, md_path = summary.write_outputs(collected, root / "summary")
            self.assertEqual(len(pd.read_csv(csv_path)), 4)
            self.assertIn("Hybrid", md_path.read_text(encoding="utf-8"))
            with open(result_dir / "metrics" / "hybrid_gated_combined_results.json") as handle:
                self.assertEqual(len(json.load(handle)["predictions"]["gates"]), len(df))


class HarmonizationTests(unittest.TestCase):
    def test_complete_synthetic_harmonization(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = {label: root / f"{label}.xlsx" for label in ["D1", "D2"]}
            sites = ["CETIM", "HEAD", "IBP", "ISF", "PEUTZ", "PolyMi", "RISE",
                     "RWTH", "UniCampania", "Salford"]
            for label, path in paths.items():
                source_key = label.lower()
                rows = []
                for i in range(20):
                    common = {key: float(i + 1) for key in harmonization.COLUMN_MAP}
                    common.update({
                        "Recording": f"synthetic_{label}_{i}",
                        "Universal_ID": f"{i}_{sites[i % len(sites)]}" if label == "D1" else f"d2_{i}",
                        "Annoyance": float(i % 11), "Is_Control": 0, "Part": 1,
                        "Gender": "Male" if i % 2 else "Female",
                        "Nationality": "Austrian" if i % 2 else "British",
                        "dwelling_grouped": ["apartment/shared", "detached", "other",
                                             "semi-detached", "terraced"][i % 5],
                        "Area": ["rural", "suburban", "urban"][i % 3],
                        "noise_problems": i % 2,
                    })
                    rows.append({mapping[source_key]: common[unified]
                                 for unified, mapping in harmonization.COLUMN_MAP.items()
                                 if mapping[source_key] is not None})
                pd.DataFrame(rows).to_excel(path, index=False)
            combined_path = root / "combined.xlsx"
            with patch.multiple(harmonization, D1_EXCEL=paths["D1"], D2_EXCEL=paths["D2"],
                                COMBINED_EXCEL=combined_path,
                                NATIONALITY_REPORT=root / "nationality.txt"), \
                    contextlib.redirect_stdout(io.StringIO()):
                harmonization.main()
            combined = pd.read_excel(combined_path)
            self.assertEqual(len(combined), 40)
            self.assertTrue(set(config.FEATURE_CONFIGS["all_demog_site"]["features"])
                            <= set(combined.columns))
            self.assertTrue(combined.loc[combined["Dataset"] == "D1", "Arousal"].isna().all())

    def test_source_mapping_filters_controls_and_masks_d1_emotions(self):
        with tempfile.TemporaryDirectory() as temp:
            workbook = Path(temp) / "source.xlsx"
            pd.DataFrame({"Recording": ["a", "b"], "Universal_ID": ["1_Salford", "2_HEAD"],
                          "Annoyance": [2.0, 3.0], "age": [30, 40],
                          "Is_Control": [0, 1]}).to_excel(workbook, index=False)
            with contextlib.redirect_stdout(io.StringIO()):
                result = harmonization.load_and_select(workbook, "D1")
            self.assertEqual(len(result), 1)
            self.assertEqual(result.iloc[0]["Age"], 30)
            self.assertTrue(result[["Arousal", "Valence"]].isna().all().all())

    def test_site_encoding_uses_salford_reference(self):
        df = pd.DataFrame({"Universal_ID": ["1_HEAD", "2_Salford", "3"],
                           "Dataset": ["D1", "D1", "D2"]})
        with contextlib.redirect_stdout(io.StringIO()):
            encoded, columns = harmonization.onehot_site(harmonization.add_site(df))
        self.assertEqual(columns, ["Site_HEAD"])
        np.testing.assert_array_equal(encoded["Site_HEAD"], [1.0, 0.0, 0.0])

    def test_feature_configurations_are_consistent(self):
        for key, feature_set in config.FEATURE_CONFIGS.items():
            with self.subTest(config=key):
                self.assertTrue(set(feature_set["continuous"]) <= set(feature_set["features"]))
                self.assertEqual(len(feature_set["features"]), len(set(feature_set["features"])))
        self.assertEqual(len(config.FEATURE_CONFIGS["all_demog_site"]["features"]), 20)


class StatisticalAnalysisTests(unittest.TestCase):
    def test_analysis_commands_write_reports_without_plotting(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rng = np.random.default_rng(42)
            features = set().union(*(set(item["features"]) for item in collinearity.CONFIGS))
            df = pd.DataFrame({feature: rng.normal(size=64) for feature in sorted(features)})
            df["Dataset"] = ["D1"] * 32 + ["D2"] * 32
            df["Universal_ID"] = [f"synthetic_{i // 2}" for i in range(64)]
            df["Site"] = ["HEAD"] * 32 + ["Salford"] * 32
            df["Annoyance"] = df["PA"] + rng.normal(size=64)
            workbook = root / "synthetic.xlsx"
            df.to_excel(workbook, index=False)
            corr_dir, tone_dir = root / "collinearity", root / "tonality"
            with contextlib.redirect_stdout(io.StringIO()):
                with patch.multiple(collinearity, COMBINED_EXCEL=workbook, OUTPUT_DIR=corr_dir):
                    collinearity.main()
                with patch("sys.argv", ["diagnose_tonality.py", "--input", str(workbook),
                                        "--output-dir", str(tone_dir), "--max-folds", "2"]):
                    tonality.main()
            self.assertTrue((corr_dir / "collinearity_summary.csv").is_file())
            self.assertTrue((corr_dir / "vif_by_feature.csv").is_file())
            self.assertTrue((tone_dir / "tonality_incremental_ridge_cv.csv").is_file())
            self.assertFalse(list(root.rglob("*.png")))


if __name__ == "__main__":
    unittest.main()
