from __future__ import annotations

import ast
import os
from pathlib import Path

PLOT_CACHE_DIR = Path("/tmp/codex_plot_cache")
PLOT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(PLOT_CACHE_DIR / "mplconfig"))
os.environ.setdefault("XDG_CACHE_HOME", str(PLOT_CACHE_DIR / "xdg_cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay

from .utils import ROOT


FIGURES_DIR = ROOT / "figures"


def save_figure(fig: plt.Figure, path: Path, generated_paths: list[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    generated_paths.append(path)
    print(f"Saved figure: {path}")


def plot_metric_bar(results_df: pd.DataFrame, metric_col: str, title: str, ylabel: str, filename: str, generated_paths: list[Path]) -> None:
    plot_df = results_df.sort_values(metric_col, ascending=False)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=plot_df, x="model", y=metric_col, hue="model", dodge=False, legend=False, ax=ax, palette="Blues_d")
    ax.set_title(title)
    ax.set_xlabel("Model")
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=45)
    save_figure(fig, FIGURES_DIR / filename, generated_paths)


def plot_valid_test_comparison(results_df: pd.DataFrame, generated_paths: list[Path]) -> None:
    comparison_df = results_df[["model", "valid_f1", "test_f1"]].melt(id_vars="model", var_name="split", value_name="score")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=comparison_df, x="model", y="score", hue="split", ax=ax)
    ax.set_title("Validation vs Test F1 by Model")
    ax.set_xlabel("Model")
    ax.set_ylabel("F1 Score")
    ax.tick_params(axis="x", rotation=45)
    save_figure(fig, FIGURES_DIR / "valid_test_metric_comparison.png", generated_paths)


def plot_confusion_matrix(results_df: pd.DataFrame, generated_paths: list[Path]) -> tuple[str, float, float, float]:
    best_row = results_df.sort_values(["test_f1", "test_roc_auc"], ascending=[False, False]).iloc[0]
    model_name = best_row["model"]
    cm = ast.literal_eval(best_row["test_confusion_matrix"]) if isinstance(best_row["test_confusion_matrix"], str) else best_row["test_confusion_matrix"]
    tn, fp, fn, tp = cm
    matrix = pd.DataFrame([[tn, fp], [fn, tp]], index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"])
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set_title(f"Test Confusion Matrix: {model_name}")
    save_figure(fig, FIGURES_DIR / "best_model_confusion_matrix.png", generated_paths)
    return model_name, float(best_row["test_f1"]), float(best_row["test_roc_auc"]), float(best_row["test_pr_auc"])


def plot_curves(score_df: pd.DataFrame, results_df: pd.DataFrame, generated_paths: list[Path]) -> None:
    desired_models = ["LogisticRegression", "DecisionTree", "RandomForest", "XGBoost", "MLPClassifier"]
    available = [m for m in desired_models if m in set(score_df["model"])]
    if not available:
        print("No eligible models found for ROC/PR curve plotting.")
        return

    fig_roc, ax_roc = plt.subplots(figsize=(8, 6))
    fig_pr, ax_pr = plt.subplots(figsize=(8, 6))
    auc_map = results_df.set_index("model")["test_roc_auc"].to_dict()
    ap_map = results_df.set_index("model")["test_pr_auc"].to_dict()

    for model_name in available:
        df_model = score_df[score_df["model"] == model_name]
        try:
            RocCurveDisplay.from_predictions(
                df_model["y_true"],
                df_model["y_score"],
                name=f"{model_name} (AUC={auc_map.get(model_name, float('nan')):.3f})",
                ax=ax_roc,
            )
            PrecisionRecallDisplay.from_predictions(
                df_model["y_true"],
                df_model["y_score"],
                name=f"{model_name} (AP={ap_map.get(model_name, float('nan')):.3f})",
                ax=ax_pr,
            )
        except Exception as exc:
            print(f"Skipping curve for {model_name}: {exc}")

    ax_roc.set_title("Test ROC Curves")
    ax_pr.set_title("Test Precision-Recall Curves")
    save_figure(fig_roc, FIGURES_DIR / "test_roc_curves.png", generated_paths)
    save_figure(fig_pr, FIGURES_DIR / "test_pr_curves.png", generated_paths)


def plot_feature_importance(csv_path: Path, title: str, filename: str, generated_paths: list[Path]) -> None:
    if not csv_path.exists():
        print(f"Feature importance file not found: {csv_path}")
        return
    df = pd.read_csv(csv_path).sort_values("importance", ascending=False).head(20)
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.barplot(data=df, x="importance", y="feature", hue="feature", dodge=False, legend=False, ax=ax, palette="viridis")
    ax.set_title(title)
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")
    save_figure(fig, FIGURES_DIR / filename, generated_paths)


def plot_threshold_f1_curves(generated_paths: list[Path]) -> None:
    tuning_path = ROOT / "threshold_tuning_results.csv"
    if not tuning_path.exists():
        print(f"Threshold tuning file not found: {tuning_path}")
        return
    tuning_df = pd.read_csv(tuning_path)
    desired_models = ["LogisticRegression", "RandomForest", "XGBoost", "MLPClassifier", "GradientBoosting"]
    tuning_df = tuning_df[tuning_df["model"].isin(desired_models)].copy()
    if tuning_df.empty:
        print("No eligible models found for threshold-F1 plotting.")
        return
    fig, ax = plt.subplots(figsize=(9, 6))
    for model_name in desired_models:
        df_model = tuning_df[tuning_df["model"] == model_name]
        if df_model.empty:
            continue
        ax.plot(df_model["threshold"], df_model["valid_f1"], marker=None, label=model_name)
    ax.set_title("Validation F1 across Thresholds")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Validation F1")
    ax.legend()
    save_figure(fig, FIGURES_DIR / "threshold_f1_curves.png", generated_paths)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    generated_paths: list[Path] = []

    results_path = ROOT / "best_model_results.csv"
    if not results_path.exists():
        print(f"Result file not found: {results_path}")
        return
    results_df = pd.read_csv(results_path)

    plot_metric_bar(results_df, "test_f1", "Model Comparison on Test F1", "Test F1", "model_comparison_test_f1.png", generated_paths)
    plot_metric_bar(results_df, "test_roc_auc", "Model Comparison on Test ROC-AUC", "Test ROC-AUC", "model_comparison_test_roc_auc.png", generated_paths)
    plot_metric_bar(results_df, "test_pr_auc", "Model Comparison on Test PR-AUC", "Test PR-AUC", "model_comparison_test_pr_auc.png", generated_paths)
    plot_valid_test_comparison(results_df, generated_paths)
    best_model_name, best_test_f1, best_test_roc_auc, best_test_pr_auc = plot_confusion_matrix(results_df, generated_paths)

    score_path = ROOT / "test_prediction_scores.csv"
    if score_path.exists():
        score_df = pd.read_csv(score_path)
        plot_curves(score_df, results_df, generated_paths)
    else:
        print(f"Prediction score file not found, skipping ROC/PR curves: {score_path}")

    plot_feature_importance(ROOT / "random_forest_feature_importance.csv", "Random Forest Top 20 Feature Importances", "random_forest_top20_features.png", generated_paths)
    plot_feature_importance(ROOT / "xgboost_feature_importance.csv", "XGBoost Top 20 Feature Importances", "xgboost_top20_features.png", generated_paths)
    plot_threshold_f1_curves(generated_paths)

    print(f"Generated {len(generated_paths)} figures.")
    for path in generated_paths:
        print(path)
    print(f"Best model: {best_model_name}")
    print(f"Best model Test F1: {best_test_f1:.4f}")
    print(f"Best model Test ROC-AUC: {best_test_roc_auc:.4f}")
    print(f"Best model Test PR-AUC: {best_test_pr_auc:.4f}")
    print("Result plots generated.")


if __name__ == "__main__":
    main()
