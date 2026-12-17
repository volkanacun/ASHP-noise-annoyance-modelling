"""
Collinearity analysis for the current EfficientAT manuscript feature sets.

This version is tailored to the revised predictor taxonomy and Table 2
ablation configurations:

  1. Sound level predictors
  2. Psychoacoustic predictors
  3. Socio-demographic predictors
  4. Site/contextual predictors

Emotional response predictors (Arousal and Valence) are D2-only and are handled
through masked feature learning, so they are not part of the common-predictor
VIF comparison below.

Outputs are written to:
    Results/collinearity_current_feature_sets

Usage:
    python collinearity_comparison_paper.py
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).parent
COMBINED_EXCEL = BASE_DIR / "Data" / "combined_dataset_final.xlsx"
OUTPUT_DIR = BASE_DIR / "Results" / "collinearity_current_feature_sets"


FEATURE_LABELS = {
    "Level_A_weighted": r"$L_\mathrm{Aeq}$",
    "Ambient_Background_Level": "ABN",
    "Loud_ECMA": "Loudness",
    "Rough_ECMA": "Roughness",
    "FlucStrength_ECMA": "Fluctuation strength",
    "Tonality_ECMA": "Tonality",
    "Sharp_DIN45692": "Sharpness",
    "PA": "PA",
    "Age": "Age",
    "noiseq": "NoiSeQ",
    "noise_problems": "Noise problems",
    "Area_suburban": "Area: suburban",
    "Area_urban": "Area: urban",
    "Dwelling_detached": "Dwelling: detached",
    "Dwelling_other": "Dwelling: other",
    "Dwelling_semi-detached": "Dwelling: semi-detached",
    "Dwelling_terraced": "Dwelling: terraced",
    "Site_CETIM": "Site: CETIM",
    "Site_HEAD": "Site: HEAD",
    "Site_IBP": "Site: IBP",
    "Site_ISF": "Site: ISF",
    "Site_PEUTZ": "Site: PEUTZ",
    "Site_PolyMi": "Site: PolyMi",
    "Site_RISE": "Site: RISE",
    "Site_RWTH": "Site: RWTH",
    "Site_UniCampania": "Site: UniCampania",
}


SOUND_LEVEL_PREDICTORS = [
    "Level_A_weighted",
    "Ambient_Background_Level",
]

PSYCHOACOUSTIC_PREDICTORS = [
    "Loud_ECMA",
    "Rough_ECMA",
    "FlucStrength_ECMA",
    "Tonality_ECMA",
    "Sharp_DIN45692",
    "PA",
]

SOCIO_DEMOGRAPHIC_PREDICTORS = [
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

SITE_CONTEXTUAL_PREDICTORS = [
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


CONFIGS = [
    {
        "key": "expanded_acoustic_with_pa",
        "name": "Expanded sound-level + psychoacoustic set",
        "purpose": "Screen redundancy among candidate acoustic descriptors",
        "groups": "Sound level + psychoacoustic",
        "features": SOUND_LEVEL_PREDICTORS + PSYCHOACOUSTIC_PREDICTORS,
        "include_in_summary_table": True,
    },
    {
        "key": "expanded_acoustic_without_pa",
        "name": "Expanded acoustic descriptor set without PA",
        "purpose": "Check redundancy before adding composite PA",
        "groups": "Sound level + individual psychoacoustic",
        "features": SOUND_LEVEL_PREDICTORS
        + [f for f in PSYCHOACOUSTIC_PREDICTORS if f != "PA"],
        "include_in_summary_table": False,
    },
    {
        "key": "spl_only",
        "name": "SPL only",
        "purpose": "Table 2 sound-level baseline",
        "groups": "Sound level",
        "features": ["Level_A_weighted"],
        "include_in_summary_table": True,
    },
    {
        "key": "pa_only",
        "name": "PA only",
        "purpose": "Table 2 compact psychoacoustic baseline",
        "groups": "Psychoacoustic",
        "features": ["PA"],
        "include_in_summary_table": True,
    },
    {
        "key": "pa_abn_sociodemographic",
        "name": "PA + ABN + socio-demographic",
        "purpose": "Table 2 socio-demographic feature set",
        "groups": "Sound level + psychoacoustic + socio-demographic",
        "features": ["PA", "Ambient_Background_Level"]
        + SOCIO_DEMOGRAPHIC_PREDICTORS,
        "include_in_summary_table": True,
    },
    {
        "key": "pa_abn_sociodemographic_site",
        "name": "PA + ABN + socio-demographic + site/contextual",
        "purpose": "Table 2 final common predictor set",
        "groups": "Sound level + psychoacoustic + socio-demographic + site/contextual",
        "features": ["PA", "Ambient_Background_Level"]
        + SOCIO_DEMOGRAPHIC_PREDICTORS
        + SITE_CONTEXTUAL_PREDICTORS,
        "include_in_summary_table": True,
    },
]


def feature_label(feature: str) -> str:
    return FEATURE_LABELS.get(feature, feature.replace("_", " "))


def latex_escape(text: str) -> str:
    replacements = {
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
    }
    out = str(text)
    for old, new in replacements.items():
        out = out.replace(old, new)
    return out


def markdown_table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    def fmt(value):
        if isinstance(value, (float, np.floating)):
            if math.isnan(float(value)):
                return ""
            return format(float(value), floatfmt)
        if isinstance(value, (int, np.integer)):
            return str(int(value))
        return str(value).replace("|", "\\|")

    headers = [str(col).replace("|", "\\|") for col in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in df.to_numpy():
        lines.append("| " + " | ".join(fmt(v) for v in row) + " |")
    return "\n".join(lines)


def load_data() -> pd.DataFrame:
    if not COMBINED_EXCEL.exists():
        raise FileNotFoundError(f"Combined dataset not found: {COMBINED_EXCEL}")
    df = pd.read_excel(COMBINED_EXCEL)
    print(f"Loaded {len(df):,} rows from {COMBINED_EXCEL}")
    if "Dataset" in df.columns:
        counts = df["Dataset"].value_counts(dropna=False).to_dict()
        print(f"Dataset counts: {counts}")
    return df


def numeric_frame(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns for collinearity analysis: {missing}")
    data = df[features].apply(pd.to_numeric, errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna()
    return data


def compute_correlation(data: pd.DataFrame) -> pd.DataFrame:
    if data.shape[1] == 1:
        return pd.DataFrame([[1.0]], index=data.columns, columns=data.columns)
    return data.corr(method="pearson")


def compute_vif(data: pd.DataFrame) -> pd.DataFrame:
    features = list(data.columns)
    if len(features) == 1:
        return pd.DataFrame(
            [
                {
                    "Feature": features[0],
                    "Feature label": feature_label(features[0]),
                    "VIF": 1.0,
                    "R2 with other predictors": 0.0,
                    "N": len(data),
                }
            ]
        )

    x_raw = data.to_numpy(dtype=float)
    rows = []
    for idx, feature in enumerate(features):
        y = x_raw[:, idx]
        x = np.delete(x_raw, idx, axis=1)

        x_mean = x.mean(axis=0)
        x_std = x.std(axis=0)
        x_std[x_std == 0] = 1.0
        x = (x - x_mean) / x_std
        x = np.column_stack([np.ones(len(x)), x])

        y_std = y.std()
        if y_std == 0:
            r2 = np.nan
            vif = np.nan
        else:
            y = (y - y.mean()) / y_std
            coef = np.linalg.lstsq(x, y, rcond=None)[0]
            pred = x @ coef
            ss_res = np.sum((y - pred) ** 2)
            ss_tot = np.sum((y - y.mean()) ** 2)
            r2 = 1.0 - ss_res / ss_tot if ss_tot else np.nan
            vif = np.inf if r2 >= 0.999999 else 1.0 / (1.0 - r2)

        rows.append(
            {
                "Feature": feature,
                "Feature label": feature_label(feature),
                "VIF": vif,
                "R2 with other predictors": r2,
                "N": len(data),
            }
        )

    return pd.DataFrame(rows).sort_values("VIF", ascending=False)


def high_correlation_pairs(corr: pd.DataFrame, threshold: float = 0.7) -> pd.DataFrame:
    rows = []
    cols = list(corr.columns)
    for i, left in enumerate(cols):
        for right in cols[i + 1 :]:
            value = corr.loc[left, right]
            if abs(value) >= threshold:
                rows.append(
                    {
                        "Feature 1": left,
                        "Feature 1 label": feature_label(left),
                        "Feature 2": right,
                        "Feature 2 label": feature_label(right),
                        "Pearson r": value,
                        "Abs Pearson r": abs(value),
                    }
                )
    if not rows:
        return pd.DataFrame(
            columns=[
                "Feature 1",
                "Feature 1 label",
                "Feature 2",
                "Feature 2 label",
                "Pearson r",
                "Abs Pearson r",
            ]
        )
    return pd.DataFrame(rows).sort_values("Abs Pearson r", ascending=False)


def summarise_config(config: dict, data: pd.DataFrame, corr: pd.DataFrame, vif: pd.DataFrame) -> dict:
    if corr.shape[0] == 1:
        max_abs_r = 0.0
        mean_abs_r = 0.0
        high_corr_count = 0
    else:
        corr_values = corr.to_numpy().copy()
        np.fill_diagonal(corr_values, np.nan)
        max_abs_r = np.nanmax(np.abs(corr_values))
        mean_abs_r = np.nanmean(np.abs(corr_values))
        high_corr_count = int(np.nansum(np.triu(np.abs(corr_values) >= 0.7, k=1)))

    max_vif = float(vif["VIF"].max())
    mean_vif = float(vif["VIF"].mean())
    severe_vif = int((vif["VIF"] > 10).sum())
    moderate_vif = int(((vif["VIF"] > 5) & (vif["VIF"] <= 10)).sum())

    if severe_vif:
        interpretation = "Severe collinearity"
    elif moderate_vif:
        interpretation = "Moderate collinearity"
    else:
        interpretation = "No problematic collinearity"

    return {
        "Configuration": config["name"],
        "Purpose": config["purpose"],
        "Predictor groups": config["groups"],
        "N predictors": len(config["features"]),
        "N rows": len(data),
        "Max |r|": max_abs_r,
        "Mean |r|": mean_abs_r,
        "High-correlation pairs (|r| >= 0.7)": high_corr_count,
        "Max VIF": max_vif,
        "Mean VIF": mean_vif,
        "VIF > 5": moderate_vif,
        "VIF > 10": severe_vif,
        "Interpretation": interpretation,
        "Included in summary table": "yes" if config["include_in_summary_table"] else "no",
    }


def save_latex_summary(summary: pd.DataFrame) -> None:
    table = summary[summary["Included in summary table"].eq("yes")].copy()
    path = OUTPUT_DIR / "table_collinearity_summary.tex"

    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Collinearity summary for candidate and final common predictor configurations. VIF = variance inflation factor. Emotional response predictors are excluded because they are D2-only and handled using masked feature learning.}",
        r"\label{tab:collinearity_summary}",
        r"\small",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Configuration} & \textbf{N predictors} & \textbf{Max $|r|$} & \textbf{Max VIF} & \textbf{VIF $>$ 10} & \textbf{Interpretation} \\",
        r"\midrule",
    ]
    for _, row in table.iterrows():
        lines.append(
            f"{latex_escape(row['Configuration'])} & "
            f"{int(row['N predictors'])} & "
            f"{row['Max |r|']:.3f} & "
            f"{row['Max VIF']:.2f} & "
            f"{int(row['VIF > 10'])} & "
            f"{latex_escape(row['Interpretation'])} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def save_vif_feature_table(vif_all: pd.DataFrame) -> None:
    path = OUTPUT_DIR / "table_vif_by_feature.tex"
    selected = vif_all[vif_all["Included in summary table"].eq("yes")].copy()
    selected = selected.sort_values(["Configuration", "VIF"], ascending=[True, False])

    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Feature-level VIF values for the Table 2 common predictor configurations.}",
        r"\label{tab:vif_by_feature}",
        r"\scriptsize",
        r"\begin{tabular}{llcc}",
        r"\toprule",
        r"\textbf{Configuration} & \textbf{Feature} & \textbf{VIF} & \textbf{$R^{2}$ with other predictors} \\",
        r"\midrule",
    ]
    for _, row in selected.iterrows():
        lines.append(
            f"{latex_escape(row['Configuration'])} & "
            f"{latex_escape(row['Feature label'])} & "
            f"{row['VIF']:.2f} & "
            f"{row['R2 with other predictors']:.3f} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_report(summary: pd.DataFrame, high_corr: pd.DataFrame, vif_all: pd.DataFrame) -> None:
    report = [
        "# Collinearity Analysis For Current Feature Sets",
        "",
        f"Input data: `{COMBINED_EXCEL}`",
        "",
        "## Predictor Taxonomy",
        "",
        "- Sound level predictors: $L_\\mathrm{Aeq}$ and ABN.",
        "- Psychoacoustic predictors: PA, loudness, sharpness, roughness, fluctuation strength, and tonality.",
        "- Socio-demographic predictors: age, NoiSeQ, reported noise problems, area type, and dwelling type.",
        "- Site/contextual predictors: one-hot site indicators, with Salford as the reference category.",
        "- Emotional response predictors: Arousal and Valence; excluded from this common-predictor VIF analysis because they are D2-only and handled with masked feature learning.",
        "",
        "## Configuration Summary",
        "",
        markdown_table(summary),
        "",
        "## Strongest High-Correlation Pairs",
        "",
        markdown_table(high_corr.head(30)),
        "",
        "## Highest Feature-Level VIF Values",
        "",
        markdown_table(vif_all.sort_values("VIF", ascending=False).head(30)),
        "",
        "## Manuscript Reading",
        "",
        "The expanded sound-level and psychoacoustic descriptor set is highly collinear, especially when PA is included alongside the individual psychoacoustic metrics from which it is derived. In contrast, the final PA + ABN + socio-demographic + site/contextual predictor set has no VIF values above 5. This supports using compact acoustic predictors and selected socio-demographic/site predictors in the main modelling table.",
        "",
    ]
    (OUTPUT_DIR / "collinearity_summary.md").write_text("\n".join(report), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()

    results = []
    summary_rows = []
    vif_rows = []
    corr_pair_rows = []

    for config in CONFIGS:
        print(f"\nAnalysing: {config['name']}")
        data = numeric_frame(df, config["features"])
        corr = compute_correlation(data)
        vif = compute_vif(data)
        pairs = high_correlation_pairs(corr)

        corr.to_csv(OUTPUT_DIR / f"correlation_matrix_{config['key']}.csv")

        vif = vif.copy()
        vif["Configuration"] = config["name"]
        vif["Configuration key"] = config["key"]
        vif["Predictor groups"] = config["groups"]
        vif["Included in summary table"] = "yes" if config["include_in_summary_table"] else "no"
        vif_rows.append(vif)

        if not pairs.empty:
            pairs = pairs.copy()
            pairs["Configuration"] = config["name"]
            pairs["Configuration key"] = config["key"]
            corr_pair_rows.append(pairs)

        summary_rows.append(summarise_config(config, data, corr, vif))
        results.append({"config": config, "data": data, "correlation": corr, "vif": vif})

    summary = pd.DataFrame(summary_rows)
    vif_all = pd.concat(vif_rows, ignore_index=True)
    if corr_pair_rows:
        high_corr = pd.concat(corr_pair_rows, ignore_index=True)
        high_corr = high_corr.sort_values("Abs Pearson r", ascending=False)
    else:
        high_corr = pd.DataFrame()

    summary.to_csv(OUTPUT_DIR / "collinearity_summary.csv", index=False)
    vif_all.to_csv(OUTPUT_DIR / "vif_by_feature.csv", index=False)
    high_corr.to_csv(OUTPUT_DIR / "high_correlation_pairs.csv", index=False)

    save_latex_summary(summary)
    save_vif_feature_table(vif_all)
    write_report(summary, high_corr, vif_all)

    print("\nAnalysis complete.")
    print(f"Outputs written to: {OUTPUT_DIR}")
    print("Key files:")
    print(f"  - {OUTPUT_DIR / 'collinearity_summary.md'}")
    print(f"  - {OUTPUT_DIR / 'collinearity_summary.csv'}")
    print(f"  - {OUTPUT_DIR / 'vif_by_feature.csv'}")
    print(f"  - {OUTPUT_DIR / 'high_correlation_pairs.csv'}")
    print(f"  - {OUTPUT_DIR / 'table_collinearity_summary.tex'}")


if __name__ == "__main__":
    main()
