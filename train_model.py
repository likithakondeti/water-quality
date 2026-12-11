"""
Training pipeline for the Water Quality Prediction System.

Loads the public Water Potability dataset (water_potability.csv), handles missing
values with median imputation fit strictly on the training split, trains and
compares Decision Tree and Random Forest classifiers, saves trained artifacts,
and generates Matplotlib visualizations for the web dashboard.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "water_potability.csv"
MODELS_DIR = BASE_DIR / "models"
IMAGES_DIR = BASE_DIR / "static" / "images"

# Exact training feature order used across training, persistence, and inference.
FEATURE_COLUMNS: list[str] = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]
TARGET_COLUMN = "Potability"

FEATURE_LABELS: dict[str, str] = {
    "ph": "pH",
    "Hardness": "Hardness (mg/L)",
    "Solids": "Total Dissolved Solids (ppm)",
    "Chloramines": "Chloramines (ppm)",
    "Sulfate": "Sulfate (mg/L)",
    "Conductivity": "Conductivity (uS/cm)",
    "Organic_carbon": "Organic Carbon (ppm)",
    "Trihalomethanes": "Trihalomethanes (ug/L)",
    "Turbidity": "Turbidity (NTU)",
}

TARGET_LABELS: dict[int, str] = {
    0: "Not Potable (Class 0)",
    1: "Potable (Class 1)",
}


def compute_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute classification metrics and confusion matrix from test predictions."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision_weighted": round(
            float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
            4,
        ),
        "recall_weighted": round(
            float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
            4,
        ),
        "f1_weighted": round(
            float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            4,
        ),
        "confusion_matrix": cm.tolist(),
    }


def plot_water_quality_distribution(df: pd.DataFrame, output_path: Path) -> None:
    """Save a bar chart of the Potability class distribution in the dataset."""
    counts = df[TARGET_COLUMN].value_counts().reindex([0, 1], fill_value=0)
    labels = ["Not Potable (0)", "Potable (1)"]
    colors = ["#0284c7", "#0ea5e9"]

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
    bars = ax.bar(labels, counts.values, color=colors, width=0.52, edgecolor="#0369a1", linewidth=1.2)
    ax.set_title("Water Quality Class Distribution (water_potability.csv)", fontsize=13, fontweight="bold", color="#0f172a", pad=14)
    ax.set_ylabel("Number of Water Samples", fontsize=11, color="#1e293b")
    ax.set_ylim(0, max(counts.values) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94a3b8")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    total = int(counts.sum())
    for bar, count in zip(bars, counts.values):
        pct = (count / total) * 100 if total else 0.0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts.values) * 0.025,
            f"{int(count)} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color="#0f172a",
        )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(dt_metrics: dict[str, Any], rf_metrics: dict[str, Any], output_path: Path) -> None:
    """Save a grouped bar chart comparing Decision Tree and Random Forest metrics."""
    metric_keys = ["accuracy", "precision", "recall", "f1_score"]
    metric_names = ["Accuracy", "Precision\n(Class 1)", "Recall\n(Class 1)", "F1-Score\n(Class 1)"]
    dt_vals = [dt_metrics[k] * 100 for k in metric_keys]
    rf_vals = [rf_metrics[k] * 100 for k in metric_keys]

    x = np.arange(len(metric_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=150)
    bars_dt = ax.bar(x - width / 2, dt_vals, width, label="Decision Tree", color="#7dd3fc", edgecolor="#0284c7")
    bars_rf = ax.bar(x + width / 2, rf_vals, width, label="Random Forest", color="#0369a1", edgecolor="#0c4a6e")

    ax.set_title("Model Performance Comparison on Test Set", fontsize=13, fontweight="bold", color="#0f172a", pad=14)
    ax.set_ylabel("Score (%)", fontsize=11, color="#1e293b")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, fontsize=10.5, color="#1e293b")
    ax.set_ylim(0, 88)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94a3b8")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", loc="upper right")

    for bars in (bars_dt, bars_rf):
        for bar in bars:
            val = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.2,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9.2,
                fontweight="bold",
                color="#0f172a",
            )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(dt_cm: list[list[int]], rf_cm: list[list[int]], output_path: Path) -> None:
    """Save side-by-side confusion matrices for Decision Tree and Random Forest."""
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.4), dpi=150)
    class_names = ["Not Potable (0)", "Potable (1)"]

    for ax, cm_data, title in [
        (axes[0], np.array(dt_cm), "Decision Tree Confusion Matrix"),
        (axes[1], np.array(rf_cm), "Random Forest Confusion Matrix"),
    ]:
        im = ax.imshow(cm_data, interpolation="nearest", cmap="Blues")
        ax.set_title(title, fontsize=11.5, fontweight="bold", color="#0f172a", pad=10)
        tick_marks = np.arange(len(class_names))
        ax.set_xticks(tick_marks)
        ax.set_xticklabels(class_names, fontsize=9.5, color="#1e293b")
        ax.set_yticks(tick_marks)
        ax.set_yticklabels(class_names, fontsize=9.5, color="#1e293b")
        ax.set_xlabel("Predicted Label", fontsize=10, color="#1e293b")
        ax.set_ylabel("Actual Label", fontsize=10, color="#1e293b")

        thresh = cm_data.max() / 2.0
        for i in range(cm_data.shape[0]):
            for j in range(cm_data.shape[1]):
                ax.text(
                    j,
                    i,
                    f"{cm_data[i, j]}",
                    ha="center",
                    va="center",
                    fontsize=12,
                    fontweight="bold",
                    color="white" if cm_data[i, j] > thresh else "#0f172a",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(rf_model: RandomForestClassifier, output_path: Path) -> list[dict[str, Any]]:
    """Save a horizontal bar chart of Random Forest feature importances."""
    importances = rf_model.feature_importances_
    pairs = sorted(
        zip(FEATURE_COLUMNS, importances),
        key=lambda item: item[1],
        reverse=False,
    )
    names = [FEATURE_LABELS[col] for col, _ in pairs]
    scores = [float(val) * 100 for _, val in pairs]

    fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=150)
    bars = ax.barh(names, scores, color="#0284c7", edgecolor="#0369a1", height=0.6)
    ax.set_title("Important Features Influencing Water Quality (Random Forest)", fontsize=12.5, fontweight="bold", color="#0f172a", pad=12)
    ax.set_xlabel("Relative Importance (%)", fontsize=10.5, color="#1e293b")
    ax.set_xlim(0, max(scores) * 1.2)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94a3b8")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, score in zip(bars, scores):
        ax.text(
            bar.get_width() + max(scores) * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{score:.2f}%",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color="#0f172a",
        )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)

    ranked = sorted(
        [
            {"feature": col, "label": FEATURE_LABELS[col], "importance": round(float(val), 4)}
            for col, val in zip(FEATURE_COLUMNS, importances)
        ],
        key=lambda item: item["importance"],
        reverse=True,
    )
    return ranked


def train_and_save() -> dict[str, Any]:
    """Run full preprocessing, training, evaluation, artifact saving, and plotting."""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATASET_PATH)

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Fit median imputer exclusively on the training split to prevent data leakage.
    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)

    dt_model = DecisionTreeClassifier(
        max_depth=10,
        min_samples_split=10,
        random_state=42,
    )
    dt_model.fit(X_train_imp, y_train)
    dt_pred = dt_model.predict(X_test_imp)
    dt_metrics = compute_metrics(y_test, dt_pred)

    rf_model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
    )
    rf_model.fit(X_train_imp, y_train)
    rf_pred = rf_model.predict(X_test_imp)
    rf_metrics = compute_metrics(y_test, rf_pred)

    # Select the better-performing model based on test accuracy, breaking ties with F1-score.
    if (rf_metrics["accuracy"], rf_metrics["f1_score"]) >= (dt_metrics["accuracy"], dt_metrics["f1_score"]):
        best_model_key = "random_forest"
        best_model_name = "Random Forest Classifier"
        best_model = rf_model
    else:
        best_model_key = "decision_tree"
        best_model_name = "Decision Tree Classifier"
        best_model = dt_model

    joblib.dump(imputer, MODELS_DIR / "imputer.pkl")
    joblib.dump(dt_model, MODELS_DIR / "decision_tree_model.pkl")
    joblib.dump(rf_model, MODELS_DIR / "random_forest_model.pkl")
    joblib.dump(best_model, MODELS_DIR / "best_model.pkl")

    plot_water_quality_distribution(df, IMAGES_DIR / "water_quality_distribution.png")
    plot_model_comparison(dt_metrics, rf_metrics, IMAGES_DIR / "model_accuracy_comparison.png")
    plot_confusion_matrices(
        dt_metrics["confusion_matrix"],
        rf_metrics["confusion_matrix"],
        IMAGES_DIR / "confusion_matrix.png",
    )
    feature_importances = plot_feature_importance(rf_model, IMAGES_DIR / "feature_importance.png")

    feature_stats: dict[str, dict[str, float]] = {}
    for col in FEATURE_COLUMNS:
        series = df[col].dropna()
        feature_stats[col] = {
            "min": round(float(series.min()), 2),
            "median": round(float(series.median()), 2),
            "mean": round(float(series.mean()), 2),
            "max": round(float(series.max()), 2),
            "missing_count": int(df[col].isna().sum()),
        }

    # Find real dataset rows cleanly predicted as Class 1 and Class 0 for sample presets.
    X_all_imp = imputer.transform(X)
    all_preds = best_model.predict(X_all_imp)
    sample_profiles: dict[str, dict[str, float]] = {}
    for target_val, key_name in [(1, "potable_example"), (0, "not_potable_example")]:
        matches = df[(y == target_val) & (all_preds == target_val)].dropna()
        if not matches.empty:
            row = matches.iloc[0]
            sample_profiles[key_name] = {col: round(float(row[col]), 2) for col in FEATURE_COLUMNS}

    metadata: dict[str, Any] = {
        "dataset_name": "Water Potability Dataset (water_potability.csv)",
        "total_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "class_distribution": {
            "0": int((y == 0).sum()),
            "1": int((y == 1).sum()),
        },
        "feature_columns": FEATURE_COLUMNS,
        "feature_labels": FEATURE_LABELS,
        "target_labels": {str(k): v for k, v in TARGET_LABELS.items()},
        "best_model_key": best_model_key,
        "best_model_name": best_model_name,
        "models": {
            "decision_tree": {
                "name": "Decision Tree Classifier",
                "params": "max_depth=10, min_samples_split=10, random_state=42",
                "metrics": dt_metrics,
            },
            "random_forest": {
                "name": "Random Forest Classifier",
                "params": "n_estimators=200, random_state=42",
                "metrics": rf_metrics,
            },
        },
        "feature_importances": feature_importances,
        "feature_stats": feature_stats,
        "sample_profiles": sample_profiles,
    }

    with (MODELS_DIR / "model_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


if __name__ == "__main__":
    summary = train_and_save()
    print("=== Training Complete ===")
    print(f"Dataset rows: {summary['total_rows']} (Train: {summary['train_rows']}, Test: {summary['test_rows']})")
    for model_key, info in summary["models"].items():
        m = info["metrics"]
        print(
            f"{info['name']}: Accuracy={m['accuracy']:.4f}, "
            f"Precision={m['precision']:.4f}, Recall={m['recall']:.4f}, F1={m['f1_score']:.4f}"
        )
    print(f"Selected Best Model: {summary['best_model_name']}")
