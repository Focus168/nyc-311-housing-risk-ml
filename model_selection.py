from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .utils import ROOT, evaluate_model, print_label_summary, resolve_path, split_stats

try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    XGBClassifier = None


TARGET_COL = "label_has_water_related_hpd_violation_next_year"
RANDOM_STATE = 42
MAX_SAMPLES_PER_YEAR = 30000


def make_one_hot_encoder() -> OneHotEncoder:
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False)


def stratified_sample_by_year(df: pd.DataFrame, max_per_year: int = 15000, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    sampled_parts = []
    for year in sorted(df["feature_year"].unique()):
        year_df = df[df["feature_year"] == year].copy()
        if len(year_df) <= max_per_year:
            sampled_year_df = year_df
        else:
            sampled_year_df, _ = train_test_split(
                year_df,
                train_size=max_per_year,
                stratify=year_df[TARGET_COL],
                random_state=random_state,
            )
        sampled_parts.append(sampled_year_df)
    sampled_df = pd.concat(sampled_parts, ignore_index=True)
    return sampled_df.sort_values(["feature_year", "bbl"]).reset_index(drop=True)


def split_by_year(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = df[df["feature_year"].isin([2020, 2021, 2022])].copy()
    valid_df = df[df["feature_year"] == 2023].copy()
    test_df = df[df["feature_year"] == 2024].copy()
    return train_df, valid_df, test_df


def build_feature_matrix(train_df: pd.DataFrame, valid_df: pd.DataFrame, test_df: pd.DataFrame):
    exclude_cols = [
        "bbl",
        "feature_year",
        "label_year",
        "label_has_hpd_violation_next_year",
        "label_has_class_c_violation_next_year",
        "label_has_water_related_hpd_violation_next_year",
        "hpd_violation_count_next_year",
        "class_c_violation_count_next_year",
        "water_related_hpd_violation_count_next_year",
        "unique_key",
        "created_date",
        "closed_date",
        "resolution_description",
        "incident_address",
        "street_name",
        "avg_close_days_year",
    ]
    feature_cols = [col for col in train_df.columns if col not in exclude_cols]
    all_null_cols = [col for col in feature_cols if train_df[col].isna().all()]
    if all_null_cols:
        print(f"训练集中全空，已从特征中移除: {all_null_cols}")
    feature_cols = [col for col in feature_cols if col not in all_null_cols]

    X_train = train_df[feature_cols].copy()
    X_valid = valid_df[feature_cols].copy()
    X_test = test_df[feature_cols].copy()
    y_train = train_df[TARGET_COL].copy()
    y_valid = valid_df[TARGET_COL].copy()
    y_test = test_df[TARGET_COL].copy()
    return feature_cols, X_train, y_train, X_valid, y_valid, X_test, y_test


def build_preprocessor(X_train: pd.DataFrame, feature_cols: list[str], scale_numeric: bool) -> tuple[ColumnTransformer, list[str], list[str]]:
    categorical_cols = X_train.select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = [col for col in feature_cols if col not in categorical_cols]

    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    preprocessor = ColumnTransformer(
        [
            ("num", Pipeline(num_steps), numeric_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
                        ("onehot", make_one_hot_encoder()),
                    ]
                ),
                categorical_cols,
            ),
        ]
    )
    return preprocessor, categorical_cols, numeric_cols


def estimate_scores(model, X_valid, y_valid) -> tuple[float, float, float]:
    pred = model.predict(X_valid)
    if hasattr(model, "predict_proba"):
        score = model.predict_proba(X_valid)[:, 1]
    elif hasattr(model, "decision_function"):
        score = model.decision_function(X_valid)
    else:
        score = pred
    valid_f1 = f1_score(y_valid, pred, zero_division=0)
    valid_roc_auc = roc_auc_score(y_valid, score) if len(np.unique(y_valid)) > 1 else np.nan
    valid_pr_auc = average_precision_score(y_valid, score) if len(np.unique(y_valid)) > 1 else np.nan
    return valid_f1, valid_roc_auc, valid_pr_auc


def get_prediction_outputs(model, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    pred = model.predict(X)
    if hasattr(model, "predict_proba"):
        score = model.predict_proba(X)[:, 1]
    elif hasattr(model, "decision_function"):
        score = model.decision_function(X)
    else:
        score = pred.astype(float)
    return np.asarray(pred), np.asarray(score)


def compute_threshold_metrics(y_true: pd.Series | np.ndarray, y_score: np.ndarray, threshold: float) -> dict:
    y_true = np.asarray(y_true)
    y_pred = (y_score >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred).ravel().tolist() if len(np.unique(y_true)) > 1 else [None] * 4
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "confusion_matrix": cm,
    }


def tune_thresholds(model_name: str, y_valid: pd.Series, valid_score: np.ndarray) -> tuple[pd.DataFrame, dict]:
    rows = []
    best = None
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    threshold_bar = tqdm(
        thresholds,
        desc=f"{model_name} thresholds",
        leave=False,
        dynamic_ncols=True,
    )
    for threshold in threshold_bar:
        metrics = compute_threshold_metrics(y_valid, valid_score, float(threshold))
        row = {
            "model": model_name,
            "threshold": float(threshold),
            "valid_precision": metrics["precision"],
            "valid_recall": metrics["recall"],
            "valid_f1": metrics["f1"],
        }
        rows.append(row)
        if best is None or (row["valid_f1"] > best["valid_f1"]) or (
            np.isclose(row["valid_f1"], best["valid_f1"]) and row["threshold"] < best["threshold"]
        ):
            best = row
            threshold_bar.set_postfix(best_f1=f"{best['valid_f1']:.4f}", thr=f"{best['threshold']:.2f}")
    return pd.DataFrame(rows), best


def serialize_params(params: dict) -> dict:
    normalized = {}
    for key, value in params.items():
        if isinstance(value, tuple):
            normalized[key] = list(value)
        elif isinstance(value, (np.integer, np.floating)):
            normalized[key] = value.item()
        else:
            normalized[key] = value
    return normalized


def export_feature_importance(model_name: str, pipeline: Pipeline, output_path: Path) -> None:
    classifier = pipeline.named_steps["classifier"]
    if not hasattr(classifier, "feature_importances_"):
        return
    preprocessor = pipeline.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()
    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": classifier.feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    importance_df.to_csv(output_path, index=False)


def build_model_specs(y_train: pd.Series) -> list[dict]:
    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())
    scale_pos_weight = negative_count / positive_count if positive_count > 0 else 1.0

    specs = [
        {
            "model_name": "DummyMostFrequent",
            "builder": lambda params: DummyClassifier(**params),
            "param_grid": {"strategy": ["most_frequent"]},
            "scale_numeric": False,
        },
        {
            "model_name": "DummyStratified",
            "builder": lambda params: DummyClassifier(**params),
            "param_grid": {"strategy": ["stratified"], "random_state": [RANDOM_STATE]},
            "scale_numeric": False,
        },
        {
            "model_name": "LogisticRegression",
            "builder": lambda params: LogisticRegression(
                max_iter=1000,
                solver="liblinear",
                random_state=RANDOM_STATE,
                **params,
            ),
            "param_grid": {"C": [0.1, 1.0, 10.0], "class_weight": ["balanced"]},
            "scale_numeric": True,
        },
        {
            "model_name": "GaussianNB",
            "builder": lambda params: GaussianNB(**params),
            "param_grid": {"var_smoothing": [1e-9]},
            "scale_numeric": True,
        },
        {
            "model_name": "DecisionTree",
            "builder": lambda params: DecisionTreeClassifier(random_state=RANDOM_STATE, **params),
            "param_grid": {
                "max_depth": [4, 6, 8, 10],
                "min_samples_leaf": [10, 20, 50],
                "class_weight": ["balanced"],
            },
            "scale_numeric": False,
        },
        {
            "model_name": "RandomForest",
            "builder": lambda params: RandomForestClassifier(
                n_jobs=-1,
                random_state=RANDOM_STATE,
                **params,
            ),
            "param_grid": {
                "n_estimators": [100, 200],
                "max_depth": [8, 12, None],
                "min_samples_leaf": [5, 10, 20],
                "class_weight": ["balanced"],
            },
            "scale_numeric": False,
        },
        {
            "model_name": "GradientBoosting",
            "builder": lambda params: GradientBoostingClassifier(random_state=RANDOM_STATE, **params),
            "param_grid": {
                "n_estimators": [100, 200],
                "learning_rate": [0.05, 0.1],
                "max_depth": [2, 3],
            },
            "scale_numeric": False,
        },
        {
            "model_name": "MLPClassifier",
            "builder": lambda params: MLPClassifier(
                activation="relu",
                max_iter=100,
                early_stopping=True,
                random_state=RANDOM_STATE,
                **params,
            ),
            "param_grid": {
                "hidden_layer_sizes": [(64, 32), (128, 64)],
                "alpha": [1e-4, 1e-3],
                "learning_rate_init": [1e-3],
            },
            "scale_numeric": True,
        },
    ]

    if HAS_XGBOOST:
        specs.append(
            {
                "model_name": "XGBoost",
                "builder": lambda params: XGBClassifier(
                    random_state=RANDOM_STATE,
                    eval_metric="logloss",
                    scale_pos_weight=scale_pos_weight,
                    **params,
                ),
                "param_grid": {
                    "n_estimators": [200, 300],
                    "max_depth": [3, 5],
                    "learning_rate": [0.05, 0.1],
                    "subsample": [0.8],
                    "colsample_bytree": [0.8],
                },
                "scale_numeric": False,
            }
        )
    else:
        print("xgboost 未安装，跳过 XGBoost。")

    return specs


def select_and_train_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_cols: list[str],
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    model_specs = build_model_specs(y_train)
    selection_rows = []
    best_rows_default = []
    best_rows_tuned = []
    best_params_dict = {}
    test_score_rows = []
    valid_score_rows = []
    threshold_tuning_rows = []

    tree_preprocessor, _, _ = build_preprocessor(X_train, feature_cols, scale_numeric=False)
    scaled_preprocessor, _, _ = build_preprocessor(X_train, feature_cols, scale_numeric=True)
    preprocessors = {
        False: tree_preprocessor,
        True: scaled_preprocessor,
    }

    model_bar = tqdm(model_specs, desc="Model search", leave=True, dynamic_ncols=True)
    for spec in model_bar:
        model_name = spec["model_name"]
        model_bar.set_postfix(model=model_name)
        print(f"开始搜索模型: {model_name}")
        preprocessor = preprocessors[spec["scale_numeric"]]
        best_f1 = -np.inf
        best_pr_auc = -np.inf
        best_params = None

        param_grid = list(ParameterGrid(spec["param_grid"]))
        param_bar = tqdm(
            param_grid,
            desc=f"{model_name} params",
            leave=False,
            dynamic_ncols=True,
        )
        for params in param_bar:
            pipeline = Pipeline(
                [
                    ("preprocessor", clone(preprocessor)),
                    ("classifier", spec["builder"](params)),
                ]
            )
            pipeline.fit(X_train, y_train)
            valid_f1, valid_roc_auc, valid_pr_auc = estimate_scores(pipeline, X_valid, y_valid)
            row = {
                "model": model_name,
                "params": json.dumps(serialize_params(params), ensure_ascii=False, sort_keys=True),
                "valid_f1": valid_f1,
                "valid_roc_auc": valid_roc_auc,
                "valid_pr_auc": valid_pr_auc,
            }
            selection_rows.append(row)

            if (valid_f1 > best_f1) or (np.isclose(valid_f1, best_f1) and valid_pr_auc > best_pr_auc):
                best_f1 = valid_f1
                best_pr_auc = valid_pr_auc
                best_params = params
                param_bar.set_postfix(best_f1=f"{best_f1:.4f}", best_pr=f"{best_pr_auc:.4f}")

        if best_params is None:
            continue

        best_pipeline = Pipeline(
            [
                ("preprocessor", clone(preprocessor)),
                ("classifier", spec["builder"](best_params)),
            ]
        )
        best_pipeline.fit(X_train, y_train)
        metrics_default = evaluate_model(model_name, best_pipeline, X_valid, y_valid, X_test, y_test)
        metrics_default["best_params"] = json.dumps(serialize_params(best_params), ensure_ascii=False, sort_keys=True)
        best_rows_default.append(metrics_default)
        best_params_dict[model_name] = serialize_params(best_params)
        valid_pred, valid_score = get_prediction_outputs(best_pipeline, X_valid)
        test_pred, test_score = get_prediction_outputs(best_pipeline, X_test)
        valid_score_rows.append(
            pd.DataFrame(
                {
                    "model": model_name,
                    "y_true": y_valid.to_numpy(),
                    "y_pred": valid_pred,
                    "y_score": valid_score,
                }
            )
        )
        model_score_df = pd.DataFrame(
            {
                "model": model_name,
                "y_true": y_test.to_numpy(),
                "y_pred": test_pred,
                "y_score": test_score,
            }
        )
        test_score_rows.append(model_score_df)

        if hasattr(best_pipeline, "predict_proba"):
            tuning_df, best_threshold_row = tune_thresholds(model_name, y_valid, valid_score)
            threshold_tuning_rows.append(tuning_df)
            best_threshold = float(best_threshold_row["threshold"])
            valid_threshold_metrics = compute_threshold_metrics(y_valid, valid_score, best_threshold)
            test_threshold_metrics = compute_threshold_metrics(y_test, test_score, best_threshold)
            tuned_row = {
                "model": model_name,
                "best_threshold": best_threshold,
                "valid_precision": valid_threshold_metrics["precision"],
                "valid_recall": valid_threshold_metrics["recall"],
                "valid_f1": valid_threshold_metrics["f1"],
                "valid_roc_auc": metrics_default["valid_roc_auc"],
                "valid_pr_auc": metrics_default["valid_pr_auc"],
                "valid_confusion_matrix": valid_threshold_metrics["confusion_matrix"],
                "valid_recall_at_top_5pct": metrics_default["valid_recall_at_top_5pct"],
                "valid_precision_at_top_5pct": metrics_default["valid_precision_at_top_5pct"],
                "valid_recall_at_top_10pct": metrics_default["valid_recall_at_top_10pct"],
                "valid_precision_at_top_10pct": metrics_default["valid_precision_at_top_10pct"],
                "test_precision": test_threshold_metrics["precision"],
                "test_recall": test_threshold_metrics["recall"],
                "test_f1": test_threshold_metrics["f1"],
                "test_roc_auc": metrics_default["test_roc_auc"],
                "test_pr_auc": metrics_default["test_pr_auc"],
                "test_confusion_matrix": test_threshold_metrics["confusion_matrix"],
                "test_recall_at_top_5pct": metrics_default["test_recall_at_top_5pct"],
                "test_precision_at_top_5pct": metrics_default["test_precision_at_top_5pct"],
                "test_recall_at_top_10pct": metrics_default["test_recall_at_top_10pct"],
                "test_precision_at_top_10pct": metrics_default["test_precision_at_top_10pct"],
                "default_threshold_test_f1": metrics_default["test_f1"],
                "best_params": json.dumps(serialize_params(best_params), ensure_ascii=False, sort_keys=True),
            }
            best_rows_tuned.append(tuned_row)
            improved = tuned_row["test_f1"] - metrics_default["test_f1"]
            print(
                f"{model_name}: best_threshold={best_threshold:.2f}, "
                f"default_test_f1={metrics_default['test_f1']:.4f}, "
                f"tuned_test_f1={tuned_row['test_f1']:.4f}, "
                f"improved={'yes' if improved > 1e-12 else 'no'}"
            )
        else:
            print(f"{model_name}: no predict_proba available, skipping threshold tuning.")

        model_bar.set_postfix(
            model=model_name,
            best_valid_f1=f"{best_f1:.4f}",
            best_test_f1=f"{metrics_default['test_f1']:.4f}",
        )

        if model_name == "RandomForest":
            export_feature_importance(model_name, best_pipeline, output_dir / "random_forest_feature_importance.csv")
        if model_name == "XGBoost":
            export_feature_importance(model_name, best_pipeline, output_dir / "xgboost_feature_importance.csv")

    selection_df = pd.DataFrame(selection_rows).sort_values(["model", "valid_f1", "valid_pr_auc"], ascending=[True, False, False])
    best_df_default = pd.DataFrame(best_rows_default).sort_values(["valid_f1", "valid_pr_auc"], ascending=[False, False])
    best_df_tuned = pd.DataFrame(best_rows_tuned).sort_values(["valid_f1", "valid_pr_auc"], ascending=[False, False])
    if test_score_rows:
        pd.concat(test_score_rows, ignore_index=True).to_csv(output_dir / "test_prediction_scores.csv", index=False)
    if valid_score_rows:
        pd.concat(valid_score_rows, ignore_index=True).to_csv(output_dir / "valid_prediction_scores.csv", index=False)
    threshold_tuning_df = (
        pd.concat(threshold_tuning_rows, ignore_index=True).sort_values(["model", "threshold"])
        if threshold_tuning_rows
        else pd.DataFrame(columns=["model", "threshold", "valid_precision", "valid_recall", "valid_f1"])
    )
    threshold_tuning_df.to_csv(output_dir / "threshold_tuning_results.csv", index=False)
    return selection_df, best_df_default, best_df_tuned, best_params_dict


def prepare_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    path_modeling = resolve_path("modeling_dataset_bbl_year.csv")
    modeling_df = pd.read_csv(path_modeling, low_memory=False)
    sampled_df = stratified_sample_by_year(modeling_df, max_per_year=MAX_SAMPLES_PER_YEAR, random_state=RANDOM_STATE)
    sampled_output = ROOT / f"modeling_dataset_bbl_year_sampled_{MAX_SAMPLES_PER_YEAR}_per_year.csv"
    sampled_df.to_csv(sampled_output, index=False)
    print_label_summary(
        sampled_df,
        year_col="feature_year",
        label_col=TARGET_COL,
        title="抽样后每个 feature_year 的样本量、正样本数、正样本比例：",
    )

    train_df, valid_df, test_df = split_by_year(sampled_df)
    train_df.to_csv(ROOT / f"train_bbl_year_sampled_{MAX_SAMPLES_PER_YEAR}.csv", index=False)
    valid_df.to_csv(ROOT / f"valid_bbl_year_sampled_{MAX_SAMPLES_PER_YEAR}.csv", index=False)
    test_df.to_csv(ROOT / f"test_bbl_year_sampled_{MAX_SAMPLES_PER_YEAR}.csv", index=False)

    split_stats(train_df, TARGET_COL, "train")
    split_stats(valid_df, TARGET_COL, "valid")
    split_stats(test_df, TARGET_COL, "test")
    return modeling_df, train_df, valid_df, test_df


def main() -> tuple[pd.DataFrame, pd.DataFrame]:
    _, train_df, valid_df, test_df = prepare_datasets()
    feature_cols, X_train, y_train, X_valid, y_valid, X_test, y_test = build_feature_matrix(train_df, valid_df, test_df)
    categorical_cols = X_train.select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = [col for col in feature_cols if col not in categorical_cols]
    print(f"特征列数量: {len(feature_cols)}")
    print(f"类别特征数量: {len(categorical_cols)}")
    print(f"数值特征数量: {len(numeric_cols)}")

    selection_df, best_df_default, best_df_tuned, best_params_dict = select_and_train_models(
        X_train,
        y_train,
        X_valid,
        y_valid,
        X_test,
        y_test,
        feature_cols,
        ROOT,
    )

    selection_path = ROOT / "model_selection_results.csv"
    best_results_path = ROOT / "best_model_results.csv"
    best_default_results_path = ROOT / "best_model_results_default_threshold.csv"
    best_tuned_results_path = ROOT / "best_model_results_tuned_threshold.csv"
    params_path = ROOT / "best_model_params.json"
    legacy_results_path = ROOT / "baseline_model_results_water_related_15000.csv"

    selection_df.to_csv(selection_path, index=False)
    best_df_default.to_csv(best_results_path, index=False)
    best_df_default.to_csv(best_default_results_path, index=False)
    best_df_default.to_csv(legacy_results_path, index=False)
    best_df_tuned.to_csv(best_tuned_results_path, index=False)
    with params_path.open("w", encoding="utf-8") as f:
        json.dump(best_params_dict, f, ensure_ascii=False, indent=2)

    print("默认阈值 0.5 下每个模型在 valid 和 test 上的指标表：")
    cols = [
        "model",
        "valid_accuracy",
        "valid_precision",
        "valid_recall",
        "valid_f1",
        "valid_roc_auc",
        "valid_pr_auc",
        "test_accuracy",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_roc_auc",
        "test_pr_auc",
        "test_recall_at_top_5pct",
        "test_precision_at_top_5pct",
        "test_recall_at_top_10pct",
        "test_precision_at_top_10pct",
    ]
    print(best_df_default[cols].to_string(index=False))
    if not best_df_tuned.empty:
        tuned_cols = [
            "model",
            "best_threshold",
            "valid_precision",
            "valid_recall",
            "valid_f1",
            "valid_roc_auc",
            "valid_pr_auc",
            "test_precision",
            "test_recall",
            "test_f1",
            "test_roc_auc",
            "test_pr_auc",
            "test_recall_at_top_5pct",
            "test_precision_at_top_5pct",
            "test_recall_at_top_10pct",
            "test_precision_at_top_10pct",
        ]
        print("Validation-tuned threshold 下每个模型在 valid 和 test 上的指标表：")
        print(best_df_tuned[tuned_cols].to_string(index=False))
    print("按 Validation PR-AUC 排序的前几组参数：")
    print(selection_df.sort_values(["valid_pr_auc", "valid_f1"], ascending=False).head(10).to_string(index=False))
    return selection_df, best_df_default


if __name__ == "__main__":
    main()
