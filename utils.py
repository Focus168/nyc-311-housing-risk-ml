from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


SOURCE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = SOURCE_ROOT.parent
ROOT = PROJECT_ROOT
SEARCH_ROOTS = [PROJECT_ROOT, SOURCE_ROOT]


def resolve_path(filename: str) -> Path:
    candidates = []
    for base in SEARCH_ROOTS:
        candidate = base / filename
        if candidate.exists():
            candidates.append(candidate)
    if not candidates:
        raise FileNotFoundError(f"Could not locate {filename}. Checked: {SEARCH_ROOTS}")
    if len(candidates) == 1:
        return candidates[0]
    return max(candidates, key=lambda p: (p.stat().st_size, p.stat().st_mtime))


def normalize_bbl(value) -> str | float:
    if pd.isna(value):
        return np.nan
    digits = "".join(ch for ch in str(value) if ch.isdigit())
    if len(digits) >= 10:
        return digits[:10]
    return np.nan


def mode_or_unknown(series: pd.Series) -> str:
    series = series.dropna()
    if len(series) == 0:
        return "UNKNOWN"
    return series.mode().iloc[0]


def print_label_summary(df: pd.DataFrame, year_col: str, label_col: str, title: str) -> None:
    summary = (
        df.groupby(year_col)[label_col]
        .agg(sample_count="count", positive_count="sum", positive_ratio="mean")
        .reset_index()
    )
    summary["negative_count"] = summary["sample_count"] - summary["positive_count"]
    print(title)
    print(summary[[year_col, "sample_count", "positive_count", "negative_count", "positive_ratio"]].to_string(index=False))


def split_stats(df: pd.DataFrame, label_col: str, name: str) -> None:
    total = len(df)
    pos = int(df[label_col].sum())
    neg = total - pos
    ratio = pos / total if total > 0 else np.nan
    print(f"{name}: sample_count={total}, positive_count={pos}, negative_count={neg}, positive_ratio={ratio:.4f}")


def top_k_metrics(y_true, y_score, k: float = 0.05) -> dict:
    df = pd.DataFrame({"y_true": np.asarray(y_true), "y_score": np.asarray(y_score)})
    df = df.sort_values("y_score", ascending=False).reset_index(drop=True)

    n_top = max(1, int(len(df) * k))
    top_df = df.iloc[:n_top]
    tp_top = int(top_df["y_true"].sum())
    total_pos = int(df["y_true"].sum())

    recall_at_k = tp_top / total_pos if total_pos > 0 else 0.0
    precision_at_k = tp_top / n_top if n_top > 0 else 0.0
    return {
        "k": k,
        "n_top": n_top,
        "tp_top": tp_top,
        "total_pos": total_pos,
        "recall_at_k": recall_at_k,
        "precision_at_k": precision_at_k,
    }


def evaluate_model(name: str, model, X_valid, y_valid, X_test, y_test) -> dict:
    valid_pred = model.predict(X_valid)
    test_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        valid_score = model.predict_proba(X_valid)[:, 1]
        test_score = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        valid_score = model.decision_function(X_valid)
        test_score = model.decision_function(X_test)
    else:
        valid_score = valid_pred.astype(float)
        test_score = test_pred.astype(float)

    valid_cm = confusion_matrix(y_valid, valid_pred).ravel().tolist() if len(np.unique(y_valid)) > 1 else [None] * 4
    test_cm = confusion_matrix(y_test, test_pred).ravel().tolist() if len(np.unique(y_test)) > 1 else [None] * 4
    valid_top_5 = top_k_metrics(y_valid, valid_score, k=0.05)
    valid_top_10 = top_k_metrics(y_valid, valid_score, k=0.10)
    test_top_5 = top_k_metrics(y_test, test_score, k=0.05)
    test_top_10 = top_k_metrics(y_test, test_score, k=0.10)

    result = {
        "model": name,
        "valid_accuracy": accuracy_score(y_valid, valid_pred),
        "valid_precision": precision_score(y_valid, valid_pred, zero_division=0),
        "valid_recall": recall_score(y_valid, valid_pred, zero_division=0),
        "valid_f1": f1_score(y_valid, valid_pred, zero_division=0),
        "valid_roc_auc": roc_auc_score(y_valid, valid_score) if len(np.unique(y_valid)) > 1 else np.nan,
        "valid_pr_auc": average_precision_score(y_valid, valid_score) if len(np.unique(y_valid)) > 1 else np.nan,
        "valid_confusion_matrix": valid_cm,
        "valid_recall_at_top_5pct": valid_top_5["recall_at_k"],
        "valid_precision_at_top_5pct": valid_top_5["precision_at_k"],
        "valid_recall_at_top_10pct": valid_top_10["recall_at_k"],
        "valid_precision_at_top_10pct": valid_top_10["precision_at_k"],
        "valid_top_5pct_n": valid_top_5["n_top"],
        "valid_top_5pct_true_positives": valid_top_5["tp_top"],
        "valid_top_10pct_n": valid_top_10["n_top"],
        "valid_top_10pct_true_positives": valid_top_10["tp_top"],
        "valid_total_positives": valid_top_5["total_pos"],
        "test_accuracy": accuracy_score(y_test, test_pred),
        "test_precision": precision_score(y_test, test_pred, zero_division=0),
        "test_recall": recall_score(y_test, test_pred, zero_division=0),
        "test_f1": f1_score(y_test, test_pred, zero_division=0),
        "test_roc_auc": roc_auc_score(y_test, test_score) if len(np.unique(y_test)) > 1 else np.nan,
        "test_pr_auc": average_precision_score(y_test, test_score) if len(np.unique(y_test)) > 1 else np.nan,
        "test_confusion_matrix": test_cm,
        "test_recall_at_top_5pct": test_top_5["recall_at_k"],
        "test_precision_at_top_5pct": test_top_5["precision_at_k"],
        "test_recall_at_top_10pct": test_top_10["recall_at_k"],
        "test_precision_at_top_10pct": test_top_10["precision_at_k"],
        "test_top_5pct_n": test_top_5["n_top"],
        "test_top_5pct_true_positives": test_top_5["tp_top"],
        "test_top_10pct_n": test_top_10["n_top"],
        "test_top_10pct_true_positives": test_top_10["tp_top"],
        "test_total_positives": test_top_5["total_pos"],
    }
    return result
