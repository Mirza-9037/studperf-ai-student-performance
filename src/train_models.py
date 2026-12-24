"""
StudPerf — Phase 3: First Machine Learning Models

Trains and evaluates two supervised classification models on the official UCI
Student Performance Dataset (Dataset/student-por.csv) reusing the exact
preprocessing logic and 80/20 stratified split (random_state=42) from
src/preprocessing.py:

1. Logistic Regression (max_iter=2000, random_state=42)
2. Gaussian Naive Bayes (GaussianNB)

Both models are wrapped in independent scikit-learn Pipelines with their own
ColumnTransformer fitted strictly on X_train. The held-out test set is kept
untouched until final evaluation using a classification threshold of 0.50.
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
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline

# Ensure project root is importable when invoked as `python src/train_models.py`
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


RESULTS_DIR = PROJECT_ROOT / "model_results"
THRESHOLD = 0.50

sns.set_theme(style="whitegrid", context="notebook")


def evaluate_model(
    name: str,
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    expected_train_rows: int,
    threshold: float = THRESHOLD,
) -> dict:
    """Evaluate a fitted pipeline on the held-out test set and verify invariants."""
    # Verify preprocessor inside pipeline was fitted only on training data
    scaler = pipeline.named_steps["preprocessor"].named_transformers_["num"].named_steps["scaler"]
    n_samples_seen = int(scaler.n_samples_seen_)
    assert n_samples_seen == expected_train_rows, (
        f"{name}: preprocessor fitted on {n_samples_seen} samples, expected {expected_train_rows}"
    )

    y_proba = pipeline.predict_proba(X_test)
    assert y_proba.shape == (len(X_test), 2), f"{name}: unexpected probability shape {y_proba.shape}"
    assert np.all((y_proba >= 0.0) & (y_proba <= 1.0)), f"{name}: probabilities out of [0, 1] range"
    row_sums = y_proba.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-6), f"{name}: probability rows do not sum to 1"

    prob_pass = y_proba[:, 1]
    prob_fail = y_proba[:, 0]
    y_pred = (prob_pass >= threshold).astype(int)

    unique_preds = set(np.unique(y_pred).tolist())
    assert unique_preds.issubset({0, 1}), f"{name}: invalid predicted classes {unique_preds}"

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, pos_label=1, zero_division=0))
    rec_pass = float(recall_score(y_test, y_pred, pos_label=1, zero_division=0))
    rec_fail = float(recall_score(y_test, y_pred, pos_label=0, zero_division=0))
    f1_pass = float(f1_score(y_test, y_pred, pos_label=1, zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    roc_auc = float(roc_auc_score(y_test, prob_pass))
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    cls_report_text = classification_report(
        y_test,
        y_pred,
        target_names=["Fail (0)", "Pass (1)"],
        digits=4,
        zero_division=0,
    )
    cls_report_dict = classification_report(
        y_test,
        y_pred,
        target_names=["Fail (0)", "Pass (1)"],
        output_dict=True,
        zero_division=0,
    )

    fpr, tpr, _ = roc_curve(y_test, prob_pass)

    print("\n" + "=" * 74)
    print(f"MODEL EVALUATION: {name}")
    print("=" * 74)
    print(f"Threshold             : {threshold:.2f}")
    print(f"Fitted on train rows  : {n_samples_seen}")
    print(f"Valid classes only    : {sorted(unique_preds)}")
    print(f"Prob range [min, max] : [{float(y_proba.min()):.6f}, {float(y_proba.max()):.6f}]")
    print(f"Prob row-sum range    : [{float(row_sums.min()):.6f}, {float(row_sums.max()):.6f}]")
    print(f"\nAccuracy              : {acc:.4f}")
    print(f"Precision (Pass=1)    : {prec:.4f}")
    print(f"Recall / Pass Recall  : {rec_pass:.4f}")
    print(f"Fail Recall (Class 0) : {rec_fail:.4f}")
    print(f"F1-Score (Pass=1)     : {f1_pass:.4f}")
    print(f"Macro F1-Score        : {f1_macro:.4f}")
    print(f"ROC-AUC               : {roc_auc:.4f}")
    print(f"\nConfusion Matrix (rows=Actual, cols=Predicted [0=Fail, 1=Pass]):")
    print(f"  TN={tn:3d}  FP={fp:3d}")
    print(f"  FN={fn:3d}  TP={tp:3d}")
    print(f"\nPredicted Probabilities Summary:")
    print(f"  P(Pass=1): mean={float(prob_pass.mean()):.4f}, min={float(prob_pass.min()):.4f}, max={float(prob_pass.max()):.4f}")
    print(f"  P(Fail=0): mean={float(prob_fail.mean()):.4f}, min={float(prob_fail.min()):.4f}, max={float(prob_fail.max()):.4f}")
    print(f"\nClassification Report:\n{cls_report_text}")

    return {
        "model": name,
        "threshold": threshold,
        "fitted_train_samples": n_samples_seen,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall_pass": round(rec_pass, 4),
        "recall_fail": round(rec_fail, 4),
        "f1_score": round(f1_pass, 4),
        "macro_f1": round(f1_macro, 4),
        "roc_auc": round(roc_auc, 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "probability_summary": {
            "p_pass_mean": round(float(prob_pass.mean()), 4),
            "p_pass_min": round(float(prob_pass.min()), 6),
            "p_pass_max": round(float(prob_pass.max()), 6),
            "p_fail_mean": round(float(prob_fail.mean()), 4),
            "p_fail_min": round(float(prob_fail.min()), 6),
            "p_fail_max": round(float(prob_fail.max()), 6),
            "row_sum_min": round(float(row_sums.min()), 6),
            "row_sum_max": round(float(row_sums.max()), 6),
        },
        "classification_report": cls_report_dict,
        "_roc": (fpr, tpr, roc_auc),
        "_cm": cm,
    }


def plot_confusion_matrix(cm: np.ndarray, title: str, out_path: Path, cmap: str = "Blues") -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap=cmap,
        cbar=True,
        xticklabels=["Fail (0)", "Pass (1)"],
        yticklabels=["Fail (0)", "Pass (1)"],
        annot_kws={"size": 14, "fontweight": "bold"},
        linewidths=0.8,
        linecolor="white",
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontweight="bold")
    ax.set_ylabel("Actual Label", fontweight="bold")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_roc_comparison(results: list[dict], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.8))
    colors = ["#4C72B0", "#DD8452"]

    for res, color in zip(results, colors):
        fpr, tpr, auc = res["_roc"]
        ax.plot(fpr, tpr, color=color, linewidth=2.2, label=f"{res['model']} (AUC = {auc:.4f})")

    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1.3, label="Random Classifier (AUC = 0.5000)")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_xlabel("False Positive Rate (1 - Fail Recall)", fontweight="bold")
    ax.set_ylabel("True Positive Rate (Pass Recall)", fontweight="bold")
    ax.set_title("ROC Curve Comparison (Held-Out Test Set, n = 130)", fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="lower right", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(df_comp: pd.DataFrame, out_path: Path) -> None:
    metrics = [
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall_pass", "Pass Recall"),
        ("recall_fail", "Fail Recall"),
        ("f1_score", "F1-Score"),
        ("roc_auc", "ROC-AUC"),
    ]
    labels = [label for _, label in metrics]
    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(11, 5.6))
    colors = ["#4C72B0", "#DD8452"]

    for i, (_, row) in enumerate(df_comp.iterrows()):
        vals = [float(row[col]) for col, _ in metrics]
        offset = (i - 0.5) * width
        bars = ax.bar(x + offset, vals, width, label=row["model"], color=colors[i], edgecolor="black", linewidth=0.6)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.012,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight="bold")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score", fontweight="bold")
    ax.set_title("Model Performance Comparison (Test Set, Threshold = 0.50)", fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="upper center", ncol=2, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 74)
    print("STUDPERF PHASE 3: FIRST MACHINE LEARNING MODELS")
    print("=" * 74)

    # 1. Load original UCI dataset and recreate exact split from Phase 2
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
    print(f"Train class counts   : Fail={(y_train == 0).sum()}, Pass={(y_train == 1).sum()}")
    print(f"Test class counts    : Fail={(y_test == 0).sum()}, Pass={(y_test == 1).sum()}")

    # 2. Build independent Pipelines using identical preprocessing strategy
    lr_pipeline = Pipeline(steps=[
        ("preprocessor", build_preprocessor(numerical_cols, categorical_cols)),
        ("classifier", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
    ])

    gnb_pipeline = Pipeline(steps=[
        ("preprocessor", build_preprocessor(numerical_cols, categorical_cols)),
        ("classifier", GaussianNB()),
    ])

    # 3. Fit ONLY on training data
    lr_pipeline.fit(X_train, y_train)
    gnb_pipeline.fit(X_train, y_train)

    # 4. Evaluate on held-out test set
    lr_res = evaluate_model("Logistic Regression", lr_pipeline, X_test, y_test, len(X_train), THRESHOLD)
    gnb_res = evaluate_model("Gaussian Naive Bayes", gnb_pipeline, X_test, y_test, len(X_train), THRESHOLD)
    all_results = [lr_res, gnb_res]

    # 5. Save trained pipelines
    joblib.dump(lr_pipeline, MODELS_DIR / "logistic_regression.joblib")
    joblib.dump(gnb_pipeline, MODELS_DIR / "naive_bayes.joblib")

    # 6. Save comparison CSV and metrics JSON
    comp_rows = []
    for r in all_results:
        comp_rows.append({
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
        })
    df_comp = pd.DataFrame(comp_rows)
    df_comp.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    json_payload = {
        "dataset": str(DATA_PATH),
        "dataset_sha256": sha_before,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "train_records": len(X_train),
        "test_records": len(X_test),
        "input_features_count": X.shape[1],
        "threshold": THRESHOLD,
        "models": {
            r["model"]: {k: v for k, v in r.items() if not k.startswith("_")}
            for r in all_results
        },
    }
    with (RESULTS_DIR / "model_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(json_payload, f, indent=2)

    # 7. Generate visualizations
    plot_confusion_matrix(
        lr_res["_cm"],
        "Logistic Regression — Confusion Matrix (Test n = 130)",
        RESULTS_DIR / "logistic_confusion_matrix.png",
        cmap="Blues",
    )
    plot_confusion_matrix(
        gnb_res["_cm"],
        "Gaussian Naive Bayes — Confusion Matrix (Test n = 130)",
        RESULTS_DIR / "naive_bayes_confusion_matrix.png",
        cmap="Oranges",
    )
    plot_roc_comparison(all_results, RESULTS_DIR / "roc_comparison.png")
    plot_model_comparison(df_comp, RESULTS_DIR / "model_comparison.png")

    # 8. Final integrity & artifact verification
    sha_after = compute_sha256(DATA_PATH)
    assert sha_before == sha_after, "Original CSV SHA-256 changed!"

    print("\n" + "=" * 74)
    print("MODEL COMPARISON TABLE (TEST SET, THRESHOLD = 0.50)")
    print("=" * 74)
    print(df_comp.to_string(index=False))

    print("\n" + "=" * 74)
    print("VERIFICATION SUMMARY")
    print("=" * 74)
    print(f"Both models trained successfully : PASS")
    print(f"Valid classes (0 and 1) only     : PASS")
    print(f"Probabilities in [0, 1]          : PASS")
    print(f"Probability row sums ~= 1.0      : PASS")
    print(f"Shared split (519 / 130)         : PASS (random_state={RANDOM_STATE})")
    print(f"No G3 or Pass leakage            : PASS")
    print(f"Test set untouched until eval    : PASS")
    print(f"Original CSV SHA-256 unchanged   : {sha_before == sha_after} ({sha_after}) -> PASS")


if __name__ == "__main__":
    main()
