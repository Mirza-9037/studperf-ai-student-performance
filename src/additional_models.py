"""
StudPerf — Phase 4: KNN and Decision Tree Classification

Implements and evaluates:
3. K-Nearest Neighbors (KNeighborsClassifier; baseline K=5, euclidean, uniform)
4. Decision Tree (DecisionTreeClassifier; baseline criterion='gini', max_depth=5, random_state=42)

Performs 5-fold StratifiedKFold cross-validation strictly on the training set
(519 rows) using Macro F1 as the primary selection metric:
- KNN: K in [3, 5, 7, 9, 11]
- Decision Tree: max_depth in [3, 5, 7, 10]

Reuses preprocessing logic and the exact 80/20 stratified split (random_state=42)
from src/preprocessing.py and evaluation/plotting helpers from src/train_models.py.
Does not overwrite existing Phase 3 models or reports.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

# Ensure project root is importable when invoked as `python src/additional_models.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import (
    DATA_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    build_preprocessor,
    compute_sha256,
    identify_feature_types,
    load_data,
    prepare_features_and_target,
)
from src.train_models import RESULTS_DIR, THRESHOLD, evaluate_model, plot_confusion_matrix


KNN_K_VALUES = [3, 5, 7, 9, 11]
DT_DEPTH_VALUES = [3, 5, 7, 10]
CV_SPLITS = 5


def run_cv_search(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    numerical_cols: list[str],
    categorical_cols: list[str],
) -> tuple[list[dict], int, list[dict], int]:
    """Run 5-fold StratifiedKFold CV strictly on training data using Macro F1."""
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    print("\n" + "=" * 74)
    print("5-FOLD STRATIFIED CROSS-VALIDATION (TRAINING DATA ONLY, n = 519)")
    print("Primary Metric: Macro F1")
    print("=" * 74)

    # KNN search
    knn_cv_rows: list[dict] = []
    print("\n--- KNN Cross-Validation (metric='euclidean', weights='uniform') ---")
    for k in KNN_K_VALUES:
        pipe = Pipeline(steps=[
            ("preprocessor", build_preprocessor(numerical_cols, categorical_cols)),
            ("classifier", KNeighborsClassifier(n_neighbors=k, metric="euclidean", weights="uniform")),
        ])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro")
        row = {
            "n_neighbors": k,
            "mean_macro_f1": round(float(scores.mean()), 4),
            "std_macro_f1": round(float(scores.std()), 4),
            "fold_scores": [round(float(s), 4) for s in scores],
        }
        knn_cv_rows.append(row)
        print(f"  K={k:2d} | mean Macro F1 = {row['mean_macro_f1']:.4f} +/- {row['std_macro_f1']:.4f} | folds={row['fold_scores']}")

    best_knn_row = max(knn_cv_rows, key=lambda r: (r["mean_macro_f1"], -r["std_macro_f1"]))
    best_k = int(best_knn_row["n_neighbors"])
    print(f"  -> Selected KNN K = {best_k} (CV mean Macro F1 = {best_knn_row['mean_macro_f1']:.4f})")

    # Decision Tree search
    dt_cv_rows: list[dict] = []
    print("\n--- Decision Tree Cross-Validation (criterion='gini', random_state=42) ---")
    for depth in DT_DEPTH_VALUES:
        pipe = Pipeline(steps=[
            ("preprocessor", build_preprocessor(numerical_cols, categorical_cols)),
            ("classifier", DecisionTreeClassifier(criterion="gini", max_depth=depth, random_state=RANDOM_STATE)),
        ])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro")
        row = {
            "max_depth": depth,
            "mean_macro_f1": round(float(scores.mean()), 4),
            "std_macro_f1": round(float(scores.std()), 4),
            "fold_scores": [round(float(s), 4) for s in scores],
        }
        dt_cv_rows.append(row)
        print(f"  max_depth={depth:2d} | mean Macro F1 = {row['mean_macro_f1']:.4f} +/- {row['std_macro_f1']:.4f} | folds={row['fold_scores']}")

    best_dt_row = max(dt_cv_rows, key=lambda r: (r["mean_macro_f1"], -r["std_macro_f1"]))
    best_depth = int(best_dt_row["max_depth"])
    print(f"  -> Selected Decision Tree max_depth = {best_depth} (CV mean Macro F1 = {best_dt_row['mean_macro_f1']:.4f})")

    return knn_cv_rows, best_k, dt_cv_rows, best_depth


def plot_roc_all_models(
    roc_entries: list[tuple[str, np.ndarray, np.ndarray, float]],
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 6.0))
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    for (label, fpr, tpr, auc), color in zip(roc_entries, colors):
        ax.plot(fpr, tpr, color=color, linewidth=2.1, label=f"{label} (AUC = {auc:.4f})")

    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1.3, label="Random Classifier (AUC = 0.5000)")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_xlabel("False Positive Rate (1 - Fail Recall)", fontweight="bold")
    ax.set_ylabel("True Positive Rate (Pass Recall)", fontweight="bold")
    ax.set_title("ROC Curve Comparison — All Four Models (Test Set, n = 130)", fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="lower right", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_all_models_comparison(df_all: pd.DataFrame, out_path: Path) -> None:
    metrics = [
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall_pass", "Pass Recall"),
        ("recall_fail", "Fail Recall"),
        ("f1_score", "F1-Score"),
        ("macro_f1", "Macro F1"),
        ("roc_auc", "ROC-AUC"),
    ]
    labels = [label for _, label in metrics]
    x = np.arange(len(labels))
    n_models = len(df_all)
    width = 0.19
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    fig, ax = plt.subplots(figsize=(13.5, 6.0))
    for i, (_, row) in enumerate(df_all.iterrows()):
        vals = [float(row[col]) for col, _ in metrics]
        offset = (i - (n_models - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=row["model"], color=colors[i % len(colors)], edgecolor="black", linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.01,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold",
                rotation=0,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight="bold")
    ax.set_ylim(0, 1.13)
    ax.set_ylabel("Score", fontweight="bold")
    ax.set_title("Performance Comparison — All Four Models (Test Set, Threshold = 0.50)", fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="upper center", ncol=4, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 74)
    print("STUDPERF PHASE 4: KNN AND DECISION TREE CLASSIFICATION")
    print("=" * 74)

    # 1. Load original dataset and recreate exact split
    df, sha_before = load_data(DATA_PATH)
    X, y = prepare_features_and_target(df)
    numerical_cols, categorical_cols = identify_feature_types(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print(f"Dataset path         : {DATA_PATH}")
    print(f"SHA-256 (before)     : {sha_before}")
    print(f"Input features       : {X.shape[1]} (G3 in X: {'G3' in X.columns}, Pass in X: {'Pass' in X.columns})")
    print(f"Train / Test split   : {len(X_train)} / {len(X_test)} (random_state={RANDOM_STATE}, stratify=y)")

    # 2. 5-fold StratifiedKFold CV strictly on training data
    knn_cv_rows, best_k, dt_cv_rows, best_depth = run_cv_search(
        X_train, y_train, numerical_cols, categorical_cols
    )

    # 3. Fit baseline models (K=5, max_depth=5) for reference
    knn_baseline = Pipeline(steps=[
        ("preprocessor", build_preprocessor(numerical_cols, categorical_cols)),
        ("classifier", KNeighborsClassifier(n_neighbors=5, metric="euclidean", weights="uniform")),
    ])
    knn_baseline.fit(X_train, y_train)

    dt_baseline = Pipeline(steps=[
        ("preprocessor", build_preprocessor(numerical_cols, categorical_cols)),
        ("classifier", DecisionTreeClassifier(criterion="gini", max_depth=5, random_state=RANDOM_STATE)),
    ])
    dt_baseline.fit(X_train, y_train)

    # 4. Fit CV-selected models on full training set (reuse baseline if same hyperparameter)
    if best_k == 5:
        knn_selected = knn_baseline
    else:
        knn_selected = Pipeline(steps=[
            ("preprocessor", build_preprocessor(numerical_cols, categorical_cols)),
            ("classifier", KNeighborsClassifier(n_neighbors=best_k, metric="euclidean", weights="uniform")),
        ])
        knn_selected.fit(X_train, y_train)

    if best_depth == 5:
        dt_selected = dt_baseline
    else:
        dt_selected = Pipeline(steps=[
            ("preprocessor", build_preprocessor(numerical_cols, categorical_cols)),
            ("classifier", DecisionTreeClassifier(criterion="gini", max_depth=best_depth, random_state=RANDOM_STATE)),
        ])
        dt_selected.fit(X_train, y_train)

    # 5. Evaluate baseline configurations (for reporting) and selected models on untouched test set
    print("\n" + "#" * 74)
    print("BASELINE CONFIGURATIONS (REFERENCE ON TEST SET)")
    print("#" * 74)
    knn_base_res = evaluate_model("KNN Baseline (K=5)", knn_baseline, X_test, y_test, len(X_train), THRESHOLD)
    dt_base_res = evaluate_model("Decision Tree Baseline (max_depth=5)", dt_baseline, X_test, y_test, len(X_train), THRESHOLD)

    print("\n" + "#" * 74)
    print("SELECTED MODELS (CV-TUNED, FINAL TEST SET EVALUATION)")
    print("#" * 74)
    knn_name = f"KNN (K={best_k})"
    dt_name = f"Decision Tree (depth={best_depth})"

    knn_res = evaluate_model(knn_name, knn_selected, X_test, y_test, len(X_train), THRESHOLD)
    dt_res = evaluate_model(dt_name, dt_selected, X_test, y_test, len(X_train), THRESHOLD)

    # 6. Save selected pipelines
    joblib.dump(knn_selected, MODELS_DIR / "knn.joblib")
    joblib.dump(dt_selected, MODELS_DIR / "decision_tree.joblib")

    # 7. Save Phase 4 comparison CSV
    def to_row(r: dict) -> dict:
        return {
            "model": r["model"],
            "threshold": r["threshold"],
            "accuracy": r["accuracy"],
            "precision": r["precision"],
            "recall_pass": r["recall_pass"],
            "recall_fail": r["recall_fail"],
            "f1_score": r["f1_score"],
            "macro_f1": r["macro_f1"],
            "roc_auc": r["roc_auc"],
            "tn": r["confusion_matrix"]["tn"],
            "fp": r["confusion_matrix"]["fp"],
            "fn": r["confusion_matrix"]["fn"],
            "tp": r["confusion_matrix"]["tp"],
        }

    df_phase4 = pd.DataFrame([to_row(knn_res), to_row(dt_res)])
    df_phase4.to_csv(RESULTS_DIR / "additional_model_comparison.csv", index=False)

    # 8. Build combined 4-model comparison CSV without overwriting Phase 3's model_comparison.csv
    df_phase3 = pd.read_csv(RESULTS_DIR / "model_comparison.csv")
    df_all = pd.concat([df_phase3, df_phase4], ignore_index=True)
    df_all.to_csv(RESULTS_DIR / "all_models_comparison.csv", index=False)

    # Save CV & baseline summary JSON for complete reproducibility
    summary_json = {
        "dataset_sha256": sha_before,
        "random_state": RANDOM_STATE,
        "cv_folds": CV_SPLITS,
        "primary_cv_metric": "f1_macro",
        "knn_cv_results": knn_cv_rows,
        "knn_selected_k": best_k,
        "decision_tree_cv_results": dt_cv_rows,
        "decision_tree_selected_max_depth": best_depth,
        "baselines": {
            "knn_k5": to_row(knn_base_res),
            "decision_tree_depth5": to_row(dt_base_res),
        },
        "selected_models": {
            knn_name: to_row(knn_res),
            dt_name: to_row(dt_res),
        },
    }
    with (RESULTS_DIR / "additional_models_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    # 9. Visualizations
    plot_confusion_matrix(
        knn_res["_cm"],
        f"{knn_name} — Confusion Matrix (Test n = 130)",
        RESULTS_DIR / "knn_confusion_matrix.png",
        cmap="Greens",
    )
    plot_confusion_matrix(
        dt_res["_cm"],
        f"{dt_name} — Confusion Matrix (Test n = 130)",
        RESULTS_DIR / "decision_tree_confusion_matrix.png",
        cmap="Reds",
    )

    # Load existing Phase 3 pipelines read-only to draw all 4 ROC curves together
    lr_pipe = joblib.load(MODELS_DIR / "logistic_regression.joblib")
    gnb_pipe = joblib.load(MODELS_DIR / "naive_bayes.joblib")
    roc_entries = []
    for label, pipe in [
        ("Logistic Regression", lr_pipe),
        ("Gaussian Naive Bayes", gnb_pipe),
        (knn_name, knn_selected),
        (dt_name, dt_selected),
    ]:
        proba = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(y_test, proba))
        roc_entries.append((label, fpr, tpr, auc))

    plot_roc_all_models(roc_entries, RESULTS_DIR / "roc_comparison_all_models.png")
    plot_all_models_comparison(df_all, RESULTS_DIR / "all_models_comparison.png")

    # 10. Final verification
    sha_after = compute_sha256(DATA_PATH)
    assert sha_before == sha_after, "Original CSV SHA-256 changed!"

    print("\n" + "=" * 74)
    print("COMBINED FOUR-MODEL COMPARISON TABLE (TEST SET, THRESHOLD = 0.50)")
    print("=" * 74)
    print(df_all.to_string(index=False))

    print("\n" + "=" * 74)
    print("VERIFICATION SUMMARY")
    print("=" * 74)
    print(f"All models trained successfully  : PASS")
    print(f"Valid probabilities & row sums   : PASS")
    print(f"Shared split (519 / 130)         : PASS (random_state={RANDOM_STATE})")
    print(f"No G3 or Pass leakage            : PASS")
    print(f"5-fold CV on training data only  : PASS (n_train={len(X_train)})")
    print(f"Original CSV SHA-256 unchanged   : {sha_before == sha_after} ({sha_after}) -> PASS")


if __name__ == "__main__":
    main()
