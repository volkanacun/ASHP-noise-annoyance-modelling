"""
Summarize all combined-result JSON files into CSV and Markdown tables.

The training script writes one ``*_combined_results.json`` file per completed
model/configuration. This utility scans ``Results/**/metrics`` for those files
and creates a single comparison table with overall, D1, D2, and macro-average
R2 values.

Usage:
    python summarize_combined_results.py
    python summarize_combined_results.py --prefix Combined_D1_D2_EffAT_v3_mixup
"""

import argparse
import json
import math
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).parent


MODEL_DISPLAY_NAMES = {
    "audio_only": "Audio-Only",
    "tabular_only": "Tabular-Only",
    "hybrid_concat": "Hybrid (Concat)",
    "hybrid_gated": "Hybrid (Gated)",
}

MODEL_ORDER = {
    "audio_only": 1,
    "tabular_only": 2,
    "hybrid_concat": 3,
    "hybrid_gated": 4,
}

SUMMARY_COLUMNS = [
    "Results_Folder",
    "Model",
    "Overall_R2",
    "D1_R2",
    "D2_R2",
    "Macro_D1_D2_R2",
    "Overall_RMSE",
    "D1_RMSE",
    "D2_RMSE",
    "Fold_Combined_R2_Mean",
    "Fold_Combined_R2_Std",
    "Fold_Combined_RMSE_Mean",
    "Fold_Combined_RMSE_Std",
    "Fold_Count",
    "Use_MixUp",
    "MixUp_Alpha",
    "MixUp_Prob",
    "MixUp_Within_Dataset",
    "MixUp_Tabular_Mode",
    "Metrics_File",
]

MARKDOWN_COLUMNS = [
    "Results_Folder",
    "Model",
    "Overall_R2",
    "D1_R2",
    "D2_R2",
    "Macro_D1_D2_R2",
    "Overall_RMSE",
    "Use_MixUp",
]


def metric(mapping, *keys):
    """Safely read a nested metric value from a dict."""
    value = mapping
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return math.nan
        value = value[key]
    return value


def mean(values):
    values = [float(v) for v in values if v is not None and not pd.isna(v)]
    return float(sum(values) / len(values)) if values else math.nan


def derive_row(path, results_root):
    """Read one metrics JSON file and return one summary row."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    model_id = data.get("model_name", path.name.replace("_combined_results.json", ""))
    overall = data.get("overall_metrics", {})
    per_dataset = data.get("per_dataset_overall", {})
    aggregate = data.get("aggregate_metrics", {})
    fold_results = data.get("fold_results", [])
    training_config = data.get("training_config", {})

    d1_r2 = metric(per_dataset, "D1", "r2")
    d2_r2 = metric(per_dataset, "D2", "r2")
    if pd.isna(d1_r2):
        d1_r2 = aggregate.get("d1_r2_mean", math.nan)
    if pd.isna(d2_r2):
        d2_r2 = aggregate.get("d2_r2_mean", math.nan)

    fold_r2s = [fold.get("combined_r2") for fold in fold_results]

    results_folder = path.parent.parent.name
    return {
        "Results_Folder": results_folder,
        "Model_ID": model_id,
        "Model": data.get("display_name", MODEL_DISPLAY_NAMES.get(model_id, model_id)),
        "Overall_R2": overall.get("r2", aggregate.get("combined_r2_mean", math.nan)),
        "D1_R2": d1_r2,
        "D2_R2": d2_r2,
        "Macro_D1_D2_R2": mean([d1_r2, d2_r2]),
        "Overall_RMSE": overall.get("rmse", aggregate.get("combined_rmse_mean", math.nan)),
        "D1_RMSE": metric(per_dataset, "D1", "rmse"),
        "D2_RMSE": metric(per_dataset, "D2", "rmse"),
        "Fold_Combined_R2_Mean": mean(fold_r2s),
        "Fold_Combined_R2_Std": aggregate.get("combined_r2_std", math.nan),
        "Fold_Combined_RMSE_Mean": mean([fold.get("combined_rmse") for fold in fold_results]),
        "Fold_Combined_RMSE_Std": aggregate.get("combined_rmse_std", math.nan),
        "Fold_Count": len(fold_results),
        "Use_MixUp": training_config.get("use_mixup", ""),
        "MixUp_Alpha": training_config.get("mixup_alpha", ""),
        "MixUp_Prob": training_config.get("mixup_prob", ""),
        "MixUp_Within_Dataset": training_config.get("mixup_within_dataset", ""),
        "MixUp_Tabular_Mode": training_config.get("mixup_tabular_mode", ""),
        "Metrics_File": str(path.relative_to(results_root)),
    }


def collect_results(results_root, prefix=None):
    """Collect all available combined-result JSON files."""
    rows = []
    for path in sorted(results_root.glob("**/metrics/*_combined_results.json")):
        results_folder = path.parent.parent.name
        if prefix and not results_folder.startswith(prefix):
            continue
        rows.append(derive_row(path, results_root))

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS + ["Model_ID"])

    df["_model_order"] = df["Model_ID"].map(MODEL_ORDER).fillna(99)
    df = df.sort_values(
        ["Results_Folder", "_model_order", "Model_ID"],
        kind="stable",
    ).drop(columns=["_model_order"])
    return df


def format_cell(value):
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return f"{value:.4f}"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if pd.isna(value):
        return ""
    return str(value)


def dataframe_to_markdown(df, columns):
    """Render a simple GitHub-flavored Markdown table without extra packages."""
    if df.empty:
        return "_No combined-result JSON files found._\n"

    lines = []
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("| " + " | ".join(["---"] * len(columns)) + " |")
    for _, row in df[columns].iterrows():
        lines.append("| " + " | ".join(format_cell(row[col]) for col in columns) + " |")
    return "\n".join(lines) + "\n"


def write_outputs(df, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_df = df[[col for col in SUMMARY_COLUMNS if col in df.columns]]
    csv_path = output_dir / "combined_results_summary.csv"
    md_path = output_dir / "combined_results_summary.md"

    csv_df.to_csv(csv_path, index=False, float_format="%.4f")

    markdown_df = csv_df[[col for col in MARKDOWN_COLUMNS if col in csv_df.columns]]
    md = [
        "# Combined Results Summary",
        "",
        "Macro_D1_D2_R2 is the unweighted mean of D1_R2 and D2_R2.",
        "",
        dataframe_to_markdown(markdown_df, markdown_df.columns.tolist()),
    ]
    md_path.write_text("\n".join(md), encoding="utf-8")
    return csv_path, md_path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Summarize combined model result JSON files."
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=BASE_DIR / "Results",
        help="Root directory containing result folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BASE_DIR / "Results" / "combined_results_summary",
        help="Directory for generated CSV and Markdown summaries.",
    )
    parser.add_argument(
        "--prefix",
        default=None,
        help="Only include result folders whose names start with this prefix.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    results_root = args.results_root.resolve()
    output_dir = args.output_dir.resolve()

    df = collect_results(results_root, prefix=args.prefix)
    csv_path, md_path = write_outputs(df, output_dir)

    print(f"Loaded {len(df)} completed model result files.")
    print(f"CSV summary: {csv_path}")
    print(f"Markdown summary: {md_path}")
    if not df.empty:
        preview_cols = [col for col in MARKDOWN_COLUMNS if col in df.columns]
        print()
        print(dataframe_to_markdown(df[preview_cols], preview_cols))


if __name__ == "__main__":
    main()
