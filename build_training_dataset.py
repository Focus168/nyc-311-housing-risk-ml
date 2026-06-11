from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .utils import ROOT, mode_or_unknown, normalize_bbl, print_label_summary, resolve_path


WATER_RELATED_KEYWORDS = [
    "water",
    "hot water",
    "heat",
    "heating",
    "leak",
    "plumbing",
    "pipe",
    "faucet",
    "sink",
    "shower",
    "bathroom",
    "toilet",
    "sewage",
    "sewer",
    "mold",
    "mildew",
]


@dataclass
class BuildArtifacts:
    modeling_df: pd.DataFrame
    path_output: str


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    path_311 = resolve_path("nyc_311_filtered_deduped.csv")
    path_pluto = resolve_path("pluto_subset.csv")
    path_hpd = resolve_path("hpd_violations_subset.csv")

    keep_311_cols = [
        "unique_key",
        "created_date",
        "closed_date",
        "complaint_type",
        "descriptor",
        "descriptor_2",
        "location_type",
        "incident_zip",
        "borough",
        "bbl",
        "latitude",
        "longitude",
        "status",
        "agency",
        "resolution_action_updated_date",
    ]

    df_311 = pd.read_csv(path_311, usecols=keep_311_cols, low_memory=False)
    df_pluto = pd.read_csv(path_pluto, low_memory=False)
    df_hpd = pd.read_csv(path_hpd, low_memory=False)
    return df_311, df_pluto, df_hpd


def clean_311_data(df_311_raw: pd.DataFrame) -> pd.DataFrame:
    print(f"311 原始记录数: {len(df_311_raw)}")
    df_311 = df_311_raw.drop_duplicates(subset=["unique_key"]).copy()
    print(f"311 去重后记录数: {len(df_311)}")

    df_311["bbl"] = df_311["bbl"].apply(normalize_bbl)
    missing_bbl_count = int(df_311["bbl"].isna().sum())
    print(f"bbl 缺失或无效记录数: {missing_bbl_count}")
    df_311 = df_311.dropna(subset=["bbl"]).copy()

    df_311["created_date"] = pd.to_datetime(df_311["created_date"], errors="coerce")
    invalid_created_date_count = int(df_311["created_date"].isna().sum())
    print(f"created_date 无法解析记录数: {invalid_created_date_count}")
    df_311 = df_311.dropna(subset=["created_date"]).copy()

    df_311["closed_date"] = pd.to_datetime(df_311["closed_date"], errors="coerce")
    df_311["resolution_action_updated_date"] = pd.to_datetime(df_311["resolution_action_updated_date"], errors="coerce")

    fill_unknown_cols = ["descriptor", "descriptor_2", "location_type", "status", "incident_zip", "borough"]
    for col in fill_unknown_cols:
        df_311[col] = df_311[col].fillna("UNKNOWN").replace("", "UNKNOWN")
    df_311["complaint_type"] = df_311["complaint_type"].fillna("UNKNOWN").replace("", "UNKNOWN")

    df_311["feature_year"] = df_311["created_date"].dt.year
    df_311 = df_311[df_311["feature_year"].between(2020, 2024)].copy()

    df_311["close_days"] = np.where(
        df_311["closed_date"].notna()
        & (df_311["closed_date"] >= df_311["created_date"])
        & (df_311["closed_date"].dt.year == df_311["feature_year"]),
        (df_311["closed_date"] - df_311["created_date"]).dt.total_seconds() / 86400,
        np.nan,
    )
    df_311["is_open_case"] = (df_311["status"].astype(str).str.upper() != "CLOSED").astype(int)
    df_311["is_winter"] = df_311["created_date"].dt.month.isin([12, 1, 2]).astype(int)

    descriptor_text = (df_311["descriptor"].astype(str) + " " + df_311["descriptor_2"].astype(str)).str.lower()
    complaint_text = df_311["complaint_type"].astype(str).str.lower()
    df_311["is_heat_hot_water"] = (complaint_text == "heat/hot water").astype(int)
    df_311["is_water_system"] = (complaint_text == "water system").astype(int)
    df_311["is_plumbing"] = complaint_text.str.contains("plumbing", na=False).astype(int)
    df_311["is_leak"] = (complaint_text.str.contains("leak", na=False) | descriptor_text.str.contains("leak", na=False)).astype(int)
    df_311["is_mold"] = (complaint_text.str.contains("mold", na=False) | descriptor_text.str.contains("mold", na=False) | descriptor_text.str.contains("mildew", na=False)).astype(int)
    df_311["is_entire_building"] = descriptor_text.str.contains("entire building", na=False).astype(int)
    df_311["is_apartment_only"] = descriptor_text.str.contains("apartment only", na=False).astype(int)
    df_311["is_no_water"] = descriptor_text.str.contains("no water", na=False).astype(int)

    print("每个 feature_year 的投诉记录数:")
    print(df_311["feature_year"].value_counts().sort_index().to_string())
    return df_311


def aggregate_311_to_bbl_year(df_311: pd.DataFrame) -> pd.DataFrame:
    agg_df = (
        df_311.groupby(["bbl", "feature_year"]).agg(
            complaint_count_year=("unique_key", "count"),
            heat_hot_water_count_year=("is_heat_hot_water", "sum"),
            water_system_count_year=("is_water_system", "sum"),
            plumbing_count_year=("is_plumbing", "sum"),
            leak_count_year=("is_leak", "sum"),
            mold_count_year=("is_mold", "sum"),
            entire_building_count_year=("is_entire_building", "sum"),
            apartment_only_count_year=("is_apartment_only", "sum"),
            no_water_count_year=("is_no_water", "sum"),
            unique_complaint_type_count_year=("complaint_type", pd.Series.nunique),
            unique_descriptor_count_year=("descriptor", pd.Series.nunique),
            unique_descriptor2_count_year=("descriptor_2", pd.Series.nunique),
            open_case_ratio_year=("is_open_case", "mean"),
            avg_close_days_year=("close_days", "mean"),
            winter_complaint_ratio_year=("is_winter", "mean"),
            latitude_median=("latitude", "median"),
            longitude_median=("longitude", "median"),
        ).reset_index()
    )
    mode_df = (
        df_311.groupby(["bbl", "feature_year"]).agg(
            incident_zip_mode=("incident_zip", mode_or_unknown),
            borough_mode=("borough", mode_or_unknown),
        ).reset_index()
    )
    bbl_year = agg_df.merge(mode_df, on=["bbl", "feature_year"], how="left")
    bbl_year["label_year"] = bbl_year["feature_year"] + 1

    print("聚合后每个 feature_year 的 bbl-year 样本数:")
    print(bbl_year["feature_year"].value_counts().sort_index().to_string())
    return bbl_year


def prepare_pluto(df_pluto_raw: pd.DataFrame) -> pd.DataFrame:
    df_pluto = df_pluto_raw.copy()
    available_cols = set(df_pluto.columns)
    keep_cols = ["bbl", "yearbuilt", "numfloors", "unitsres", "unitstotal", "bldgarea", "lotarea", "landuse", "bldgclass"]
    missing = [col for col in keep_cols if col not in available_cols]
    if missing:
        print(f"PLUTO 缺少列: {missing}")
        print(f"当前可用列: {sorted(available_cols)}")
    keep_cols = [col for col in keep_cols if col in available_cols]

    df_pluto["bbl"] = df_pluto["bbl"].apply(normalize_bbl)
    df_pluto = df_pluto[keep_cols].drop_duplicates(subset=["bbl"]).copy()
    for col in ["yearbuilt", "numfloors", "unitsres", "unitstotal", "bldgarea", "lotarea"]:
        if col in df_pluto.columns:
            df_pluto[col] = pd.to_numeric(df_pluto[col], errors="coerce")
    return df_pluto


def build_water_related_hpd_labels(df_hpd_raw: pd.DataFrame) -> pd.DataFrame:
    print(f"HPD 原始违规数量: {len(df_hpd_raw)}")
    df_hpd = df_hpd_raw.copy()
    df_hpd["inspectiondate"] = pd.to_datetime(df_hpd["inspectiondate"], errors="coerce")
    df_hpd["approveddate"] = pd.to_datetime(df_hpd["approveddate"], errors="coerce")
    df_hpd["novissueddate"] = pd.to_datetime(df_hpd["novissueddate"], errors="coerce")
    df_hpd["violation_date"] = df_hpd["inspectiondate"].fillna(df_hpd["approveddate"]).fillna(df_hpd["novissueddate"])
    df_hpd = df_hpd.dropna(subset=["violation_date"]).copy()
    df_hpd["violation_year"] = df_hpd["violation_date"].dt.year

    df_hpd["novdescription"] = df_hpd.get("novdescription", "").fillna("").astype(str).str.lower()
    import re
    pattern = "|".join(re.escape(k) for k in WATER_RELATED_KEYWORDS)
    df_hpd["is_water_related"] = df_hpd["novdescription"].str.contains(pattern, regex=True, na=False)

    print(f"water-related HPD 违规数量: {int(df_hpd['is_water_related'].sum())}")
    print("每个 label_year 的 water-related 违规数量:")
    print(
        df_hpd[df_hpd["is_water_related"]]
        .groupby("violation_year")["violationid"]
        .count()
        .sort_index()
        .to_string()
    )

    df_hpd["block"] = pd.to_numeric(df_hpd["block"], errors="coerce")
    df_hpd["lot"] = pd.to_numeric(df_hpd["lot"], errors="coerce")
    df_hpd["boroid"] = pd.to_numeric(df_hpd["boroid"], errors="coerce")
    df_hpd = df_hpd.dropna(subset=["boroid", "block", "lot"]).copy()
    df_hpd["bbl"] = (
        df_hpd["boroid"].astype(int).astype(str)
        + df_hpd["block"].astype(int).astype(str).str.zfill(5)
        + df_hpd["lot"].astype(int).astype(str).str.zfill(4)
    )

    hpd_yearly = (
        df_hpd.groupby(["bbl", "violation_year"]).agg(
            hpd_violation_count_next_year=("violationid", "count"),
            class_c_violation_count_next_year=("class", lambda s: (s.astype(str).str.upper() == "C").sum()),
            water_related_hpd_violation_count_next_year=("is_water_related", "sum"),
        ).reset_index()
    )

    hpd_yearly["label_has_hpd_violation_next_year"] = (hpd_yearly["hpd_violation_count_next_year"] > 0).astype(int)
    hpd_yearly["label_has_class_c_violation_next_year"] = (hpd_yearly["class_c_violation_count_next_year"] > 0).astype(int)
    hpd_yearly["label_has_water_related_hpd_violation_next_year"] = (
        hpd_yearly["water_related_hpd_violation_count_next_year"] > 0
    ).astype(int)
    return hpd_yearly


def build_bbl_year_dataset() -> BuildArtifacts:
    df_311_raw, df_pluto_raw, df_hpd_raw = load_data()
    df_311 = clean_311_data(df_311_raw)
    bbl_year_311 = aggregate_311_to_bbl_year(df_311)
    df_pluto = prepare_pluto(df_pluto_raw)

    modeling_df = bbl_year_311.merge(df_pluto, on="bbl", how="left")
    pluto_join_success = modeling_df["yearbuilt"].notna().mean() if "yearbuilt" in modeling_df.columns else np.nan
    print(f"PLUTO join 成功率: {pluto_join_success:.4f}")

    modeling_df["building_age"] = modeling_df["feature_year"] - modeling_df["yearbuilt"]
    modeling_df.loc[modeling_df["building_age"] < 0, "building_age"] = np.nan
    modeling_df["residential_unit_ratio"] = np.where(
        modeling_df["unitstotal"].fillna(0) > 0,
        modeling_df["unitsres"] / modeling_df["unitstotal"],
        np.nan,
    )
    modeling_df["building_density"] = np.where(
        modeling_df["lotarea"].fillna(0) > 0,
        modeling_df["bldgarea"] / modeling_df["lotarea"],
        np.nan,
    )

    hpd_yearly = build_water_related_hpd_labels(df_hpd_raw)
    modeling_df = modeling_df.merge(
        hpd_yearly,
        left_on=["bbl", "label_year"],
        right_on=["bbl", "violation_year"],
        how="left",
    )
    fill_zero_cols = [
        "hpd_violation_count_next_year",
        "class_c_violation_count_next_year",
        "water_related_hpd_violation_count_next_year",
        "label_has_hpd_violation_next_year",
        "label_has_class_c_violation_next_year",
        "label_has_water_related_hpd_violation_next_year",
    ]
    for col in fill_zero_cols:
        modeling_df[col] = modeling_df[col].fillna(0)
    int_cols = [
        "hpd_violation_count_next_year",
        "class_c_violation_count_next_year",
        "water_related_hpd_violation_count_next_year",
        "label_has_hpd_violation_next_year",
        "label_has_class_c_violation_next_year",
        "label_has_water_related_hpd_violation_next_year",
    ]
    for col in int_cols:
        modeling_df[col] = modeling_df[col].astype(int)
    if "violation_year" in modeling_df.columns:
        modeling_df = modeling_df.drop(columns=["violation_year"])

    print_label_summary(
        modeling_df,
        year_col="feature_year",
        label_col="label_has_water_related_hpd_violation_next_year",
        title="构造 BBL-year 标签后，每个 feature_year 的样本量、正样本数、正样本比例：",
    )

    modeling_df = modeling_df.sort_values(["feature_year", "bbl"]).reset_index(drop=True)
    output = ROOT / "modeling_dataset_bbl_year.csv"
    modeling_df.to_csv(output, index=False)
    print(f"Saved modeling dataset to {output}")
    return BuildArtifacts(modeling_df=modeling_df, path_output=str(output))


def main() -> None:
    build_bbl_year_dataset()


if __name__ == "__main__":
    main()
