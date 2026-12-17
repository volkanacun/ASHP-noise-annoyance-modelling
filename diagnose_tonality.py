"""
Lightweight diagnostics for deciding whether Tonality_ECMA is worth adding.

This script is intentionally read-only with respect to the modelling pipeline.
It loads the harmonized combined dataset, checks coverage/redundancy/proxy risk,
and runs small grouped Ridge-regression screens to estimate whether tonality
adds signal beyond PA and the current demographic/site feature set.

Usage:
    python diagnose_tonality.py
    python diagnose_tonality.py --input Data/combined_dataset_final.xlsx
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype


BASE_DIR = Path(__file__).parent
DEFAULT_INPUT = BASE_DIR / "Data" / "combined_dataset_final.xlsx"
DEFAULT_OUTPUT_DIR = BASE_DIR / "Results" / "tonality_diagnostics"

TARGET_COL = "Annoyance"
DATASET_COL = "Dataset"
GROUP_COL = "Universal_ID"
TONALITY_COL = "Tonality_ECMA"

DEMOGRAPHIC_FEATURES = [
    "Age",
    "noiseq",
    "noise_problems",
    "Area_suburban",
    "Area_urban",
    "Dwelling_detached",
    "Dwelling_other",
    "Dwelling_semi-detached",
    "Dwelling_terraced",
]

SITE_CONTEXT_FEATURES = [
    "Site_CETIM",
    "Site_HEAD",
    "Site_IBP",
    "Site_ISF",
    "Site_PEUTZ",
    "Site_PolyMi",
    "Site_RISE",
    "Site_RWTH",
    "Site_UniCampania",
]

ACOUSTIC_FEATURES = [
    "Loud_ECMA",
    "Rough_ECMA",
    "FlucStrength_ECMA",
    "Sharp_DIN45692",
    "Level_A_weighted",
    "Ambient_Background_Level",
    "PA",
]


def pearson(x: pd.Series, y: pd.Series) -> float:
    valid = pd.concat([x, y], axis=1).dropna()
    if len(valid) < 3:
        return math.nan
    return float(valid.iloc[:, 0].corr(valid.iloc[:, 1], method="pearson"))


def spearman(x: pd.Series, y: pd.Series) -> float:
    valid = pd.concat([x, y], axis=1).dropna()
    if len(valid) < 3:
        return math.nan
    x_rank = valid.iloc[:, 0].rank(method="average")
    y_rank = valid.iloc[:, 1].rank(method="average")
    return float(x_rank.corr(y_rank, method="pearson"))


def available(columns: Iterable[str], df: pd.DataFrame) -> list[str]:
    return [col for col in columns if col in df.columns]


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(math.sqrt(np.mean((y_true - y_pred) ** 2)))


def r2_or_nan(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2 or np.isclose(np.var(y_true), 0):
        return math.nan
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if np.isclose(ss_tot, 0):
        return math.nan
    return 1.0 - ss_res / ss_tot


def numeric_matrix(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Median-impute and standardize numeric features using train statistics."""
    train_x = train[features].apply(pd.to_numeric, errors="coerce")
    test_x = test[features].apply(pd.to_numeric, errors="coerce")
    train_x = train_x.replace([np.inf, -np.inf], np.nan)
    test_x = test_x.replace([np.inf, -np.inf], np.nan)

    medians = train_x.median()
    train_x = train_x.fillna(medians)
    test_x = test_x.fillna(medians)

    means = train_x.mean()
    stds = train_x.std(ddof=0).replace(0, 1.0)
    train_z = (train_x - means) / stds
    test_z = (test_x - means) / stds

    train_arr = np.column_stack([np.ones(len(train_z)), train_z.to_numpy(dtype=float)])
    test_arr = np.column_stack([np.ones(len(test_z)), test_z.to_numpy(dtype=float)])
    return train_arr, test_arr


def design_matrix(df: pd.DataFrame, predictors: list[str]) -> np.ndarray:
    """Build an in-sample design matrix with numeric scaling and one-hot categoricals."""
    parts = []
    for col in predictors:
        series = df[col]
        if not is_numeric_dtype(series):
            dummies = pd.get_dummies(series.fillna("__missing__"), prefix=col, drop_first=True)
            parts.append(dummies.astype(float))
        else:
            numeric = pd.to_numeric(series, errors="coerce")
            numeric = numeric.replace([np.inf, -np.inf], np.nan)
            numeric = numeric.fillna(numeric.median())
            std = numeric.std(ddof=0)
            if np.isclose(std, 0):
                std = 1.0
            parts.append(((numeric - numeric.mean()) / std).to_frame(col))
    if not parts:
        return np.ones((len(df), 1), dtype=float)
    x = pd.concat(parts, axis=1)
    return np.column_stack([np.ones(len(x)), x.to_numpy(dtype=float)])


def ridge_fit(x: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    penalty = np.eye(x.shape[1])
    penalty[0, 0] = 0.0
    return np.linalg.solve(x.T @ x + alpha * penalty, x.T @ y)


def grouped_splits(
    df: pd.DataFrame,
    *,
    group_col: str = GROUP_COL,
    max_folds: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(42)
    indices = np.arange(len(df))

    if group_col in df.columns and df[group_col].nunique() >= 2:
        groups = df[group_col].astype(str).to_numpy()
        unique_groups = np.unique(groups)
        rng.shuffle(unique_groups)
        n_splits = min(max_folds, len(unique_groups))
        fold_groups = np.array_split(unique_groups, n_splits)
        splits = []
        for test_groups in fold_groups:
            test_mask = np.isin(groups, test_groups)
            splits.append((indices[~test_mask], indices[test_mask]))
        return splits

    rng.shuffle(indices)
    n_splits = min(max_folds, len(indices))
    folds = np.array_split(indices, n_splits)
    return [(np.setdiff1d(indices, fold), fold) for fold in folds]


def grouped_cv_predictions(
    df: pd.DataFrame,
    features: list[str],
    *,
    target: str = TARGET_COL,
    group_col: str = GROUP_COL,
    max_folds: int = 5,
) -> tuple[np.ndarray, np.ndarray, pd.Series]:
    use_cols = features + [target, DATASET_COL]
    if group_col in df.columns:
        use_cols.append(group_col)

    data = df[use_cols].copy()
    data = data.dropna(subset=[target])
    if data.empty:
        raise ValueError("No rows with target values are available for CV diagnostics.")

    y = data[target].to_numpy(dtype=float)
    preds = np.full(len(data), np.nan, dtype=float)

    for train_idx, test_idx in grouped_splits(data, group_col=group_col, max_folds=max_folds):
        train = data.iloc[train_idx]
        test = data.iloc[test_idx]
        x_train, x_test = numeric_matrix(train, test, features)
        coef = ridge_fit(x_train, y[train_idx], alpha=1.0)
        preds[test_idx] = x_test @ coef

    return y, preds, data[DATASET_COL].reset_index(drop=True)


def cv_metrics(df: pd.DataFrame, features: list[str], max_folds: int) -> dict[str, float]:
    y, preds, datasets = grouped_cv_predictions(df, features, max_folds=max_folds)
    row = {
        "n_features": len(features),
        "overall_r2": r2_or_nan(y, preds),
        "overall_rmse": rmse(y, preds),
    }
    for dataset in ["D1", "D2"]:
        mask = datasets.eq(dataset).to_numpy()
        row[f"{dataset.lower()}_r2"] = r2_or_nan(y[mask], preds[mask])
        row[f"{dataset.lower()}_rmse"] = rmse(y[mask], preds[mask]) if mask.any() else math.nan
    row["macro_d1_d2_r2"] = np.nanmean([row["d1_r2"], row["d2_r2"]])
    return row


def proxy_r2(df: pd.DataFrame, predictors: list[str]) -> float:
    features = available(predictors, df)
    data = df[[TONALITY_COL] + features].dropna(subset=[TONALITY_COL])
    if not features or data.empty or np.isclose(data[TONALITY_COL].var(), 0):
        return math.nan

    x = design_matrix(data, features)
    y = data[TONALITY_COL].to_numpy(dtype=float)
    finite = np.isfinite(y) & np.isfinite(x).all(axis=1)
    x = x[finite]
    y = y[finite]
    if len(y) < 2:
        return math.nan
    coef = ridge_fit(x, y, alpha=1.0)
    pred = x @ coef
    return r2_or_nan(data[TONALITY_COL].to_numpy(dtype=float), pred)


def residual_correlation(df: pd.DataFrame, base_features: list[str]) -> dict[str, float]:
    features = available(base_features, df)
    data = df[[TARGET_COL, TONALITY_COL, DATASET_COL] + features].dropna(
        subset=[TARGET_COL, TONALITY_COL]
    )
    out = {}
    if not features or len(data) < 5:
        return {"overall_partial_pearson": math.nan, "d1_partial_pearson": math.nan, "d2_partial_pearson": math.nan}

    x = design_matrix(data, features)
    tonality = data[TONALITY_COL].to_numpy(dtype=float)
    target = data[TARGET_COL].to_numpy(dtype=float)
    finite = np.isfinite(tonality) & np.isfinite(target) & np.isfinite(x).all(axis=1)
    data = data.iloc[finite].copy()
    x = x[finite]
    tonality = tonality[finite]
    target = target[finite]
    tonality_coef = ridge_fit(x, tonality, alpha=1.0)
    target_coef = ridge_fit(x, target, alpha=1.0)
    tonality_resid = tonality - x @ tonality_coef
    target_resid = target - x @ target_coef

    resid_df = pd.DataFrame(
        {
            DATASET_COL: data[DATASET_COL].to_numpy(),
            "tonality_resid": tonality_resid,
            "target_resid": target_resid,
        }
    )
    out["overall_partial_pearson"] = pearson(resid_df["tonality_resid"], resid_df["target_resid"])
    for dataset in ["D1", "D2"]:
        sub = resid_df[resid_df[DATASET_COL] == dataset]
        out[f"{dataset.lower()}_partial_pearson"] = pearson(
            sub["tonality_resid"], sub["target_resid"]
        )
    return out


def markdown_table(df: pd.DataFrame, max_rows: int | None = None) -> str:
    view = df.copy()
    if max_rows is not None:
        view = view.head(max_rows)

    def fmt(value: object) -> str:
        if isinstance(value, (float, np.floating)):
            if math.isnan(float(value)):
                return ""
            return f"{float(value):.4f}"
        if isinstance(value, (int, np.integer)):
            return str(int(value))
        text = str(value)
        return text.replace("|", "\\|")

    headers = [str(col) for col in view.columns]
    rows = [[fmt(value) for value in row] for row in view.to_numpy()]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def write_report(
    output_dir: Path,
    input_path: Path,
    df: pd.DataFrame,
    coverage: pd.DataFrame,
    correlations: pd.DataFrame,
    cv_results: pd.DataFrame,
    proxy_summary: dict[str, float],
    partial_summary: dict[str, float],
) -> None:
    report = output_dir / "tonality_diagnostics_report.md"
    lines = [
        "# Tonality Diagnostics",
        "",
        f"Input file: `{input_path}`",
        f"Rows: {len(df):,}",
        "",
        "## Coverage",
        "",
        markdown_table(coverage),
        "",
        "## Strongest Correlations With Tonality",
        "",
        markdown_table(correlations.head(15)),
        "",
        "## Lightweight Grouped CV Screen",
        "",
        markdown_table(cv_results),
        "",
        "## Proxy Checks",
        "",
        f"- Tonality explained by Dataset only, in-sample R2: `{proxy_summary['dataset_r2']:.4f}`",
        f"- Tonality explained by Site only, in-sample R2: `{proxy_summary['site_r2']:.4f}`",
        f"- Tonality explained by Dataset + Site, in-sample R2: `{proxy_summary['dataset_site_r2']:.4f}`",
        "",
        "## Partial Association With Annoyance",
        "",
        "Pearson correlation between residual Tonality and residual Annoyance after removing the current ALL_DEMOG_SITE features:",
        "",
        f"- Overall: `{partial_summary['overall_partial_pearson']:.4f}`",
        f"- D1: `{partial_summary['d1_partial_pearson']:.4f}`",
        f"- D2: `{partial_summary['d2_partial_pearson']:.4f}`",
        "",
        "## Reading Guide",
        "",
        "- If PA_PLUS_TONALITY improves over PA_ONLY, tonality carries signal missing from PA.",
        "- If ALL_DEMOG_SITE_TONALITY improves over ALL_DEMOG_SITE, tonality is useful even after the current final candidate feature set.",
        "- If Dataset/Site proxy R2 is high, treat tonality cautiously because it may partly encode recording or site conditions.",
        "- If correlations with PA or Level_A_weighted are very high, tonality may be redundant even if theoretically interesting.",
        "",
    ]
    report.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run lightweight tonality diagnostics.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Path to combined dataset .xlsx")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-folds", type=int, default=5)
    args = parser.parse_args()

    input_path = args.input
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {input_path} ...")
    df = pd.read_excel(input_path)

    required = [TARGET_COL, DATASET_COL, TONALITY_COL, "PA"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise SystemExit(f"Missing required columns: {missing}")

    print(f"Rows loaded: {len(df):,}")

    coverage_rows = []
    for label, sub in [("All", df)] + [(str(k), v) for k, v in df.groupby(DATASET_COL)]:
        values = sub[TONALITY_COL]
        coverage_rows.append(
            {
                "group": label,
                "n_rows": len(sub),
                "missing_n": int(values.isna().sum()),
                "missing_pct": float(values.isna().mean() * 100),
                "unique_n": int(values.nunique(dropna=True)),
                "mean": float(values.mean()),
                "std": float(values.std()),
                "min": float(values.min()),
                "p25": float(values.quantile(0.25)),
                "median": float(values.median()),
                "p75": float(values.quantile(0.75)),
                "max": float(values.max()),
            }
        )
    coverage = pd.DataFrame(coverage_rows)
    coverage.to_csv(output_dir / "tonality_coverage_by_dataset.csv", index=False)

    if "Site" in df.columns:
        site_summary = (
            df.groupby([DATASET_COL, "Site"], dropna=False)[TONALITY_COL]
            .agg(["count", "mean", "std", "min", "median", "max"])
            .reset_index()
        )
        site_summary.to_csv(output_dir / "tonality_by_site.csv", index=False)

    corr_rows = []
    candidate_corr_cols = available(
        [TARGET_COL, "PA", "Ambient_Background_Level", "Level_A_weighted"] + ACOUSTIC_FEATURES,
        df,
    )
    candidate_corr_cols = [col for col in dict.fromkeys(candidate_corr_cols) if col != TONALITY_COL]
    for dataset_label, sub in [("All", df)] + [(str(k), v) for k, v in df.groupby(DATASET_COL)]:
        for col in candidate_corr_cols:
            corr_rows.append(
                {
                    "group": dataset_label,
                    "feature": col,
                    "pearson_r": pearson(sub[TONALITY_COL], sub[col]),
                    "spearman_r": spearman(sub[TONALITY_COL], sub[col]),
                    "n_pairwise": int(sub[[TONALITY_COL, col]].dropna().shape[0]),
                }
            )
    correlations = pd.DataFrame(corr_rows)
    correlations["abs_pearson_r"] = correlations["pearson_r"].abs()
    correlations = correlations.sort_values(["group", "abs_pearson_r"], ascending=[True, False])
    correlations.to_csv(output_dir / "tonality_correlations.csv", index=False)

    all_demog_site = available(
        ["PA", "Ambient_Background_Level"] + DEMOGRAPHIC_FEATURES + SITE_CONTEXT_FEATURES,
        df,
    )
    feature_sets = {
        "PA_ONLY": available(["PA"], df),
        "PA_PLUS_TONALITY": available(["PA", TONALITY_COL], df),
        "ALL_DEMOG_SITE": all_demog_site,
        "ALL_DEMOG_SITE_TONALITY": all_demog_site + [TONALITY_COL],
    }

    cv_rows = []
    for name, features in feature_sets.items():
        if not features or TONALITY_COL in name and TONALITY_COL not in features:
            continue
        print(f"Grouped CV screen: {name} ({len(features)} features)")
        row = {"feature_set": name, "features": ", ".join(features)}
        row.update(cv_metrics(df, features, max_folds=args.max_folds))
        cv_rows.append(row)
    cv_results = pd.DataFrame(cv_rows)

    if {"PA_ONLY", "PA_PLUS_TONALITY"}.issubset(set(cv_results["feature_set"])):
        base = cv_results.set_index("feature_set")
        for metric in ["overall_r2", "d1_r2", "d2_r2", "macro_d1_d2_r2"]:
            cv_results.loc[
                cv_results["feature_set"].eq("PA_PLUS_TONALITY"),
                f"delta_vs_PA_ONLY_{metric}",
            ] = base.loc["PA_PLUS_TONALITY", metric] - base.loc["PA_ONLY", metric]

    if {"ALL_DEMOG_SITE", "ALL_DEMOG_SITE_TONALITY"}.issubset(set(cv_results["feature_set"])):
        base = cv_results.set_index("feature_set")
        for metric in ["overall_r2", "d1_r2", "d2_r2", "macro_d1_d2_r2"]:
            cv_results.loc[
                cv_results["feature_set"].eq("ALL_DEMOG_SITE_TONALITY"),
                f"delta_vs_ALL_DEMOG_SITE_{metric}",
            ] = (
                base.loc["ALL_DEMOG_SITE_TONALITY", metric]
                - base.loc["ALL_DEMOG_SITE", metric]
            )

    cv_results.to_csv(output_dir / "tonality_incremental_ridge_cv.csv", index=False)

    proxy_summary = {
        "dataset_r2": proxy_r2(df, [DATASET_COL]),
        "site_r2": proxy_r2(df, ["Site"] if "Site" in df.columns else SITE_CONTEXT_FEATURES),
        "dataset_site_r2": proxy_r2(
            df,
            [DATASET_COL, "Site"] if "Site" in df.columns else [DATASET_COL] + SITE_CONTEXT_FEATURES,
        ),
    }
    pd.DataFrame([proxy_summary]).to_csv(output_dir / "tonality_proxy_checks.csv", index=False)

    partial_summary = residual_correlation(df, all_demog_site)
    pd.DataFrame([partial_summary]).to_csv(
        output_dir / "tonality_partial_association.csv", index=False
    )

    write_report(
        output_dir,
        input_path,
        df,
        coverage,
        correlations,
        cv_results,
        proxy_summary,
        partial_summary,
    )

    print("\nDiagnostics complete.")
    print(f"Output directory: {output_dir}")
    print("\nKey files:")
    print(f"  - {output_dir / 'tonality_diagnostics_report.md'}")
    print(f"  - {output_dir / 'tonality_incremental_ridge_cv.csv'}")
    print(f"  - {output_dir / 'tonality_correlations.csv'}")


if __name__ == "__main__":
    main()
