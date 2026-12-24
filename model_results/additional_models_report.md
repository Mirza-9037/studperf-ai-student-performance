# StudPerf — Phase 4: KNN and Decision Tree Evaluation Report

## 1. Overview

This phase adds two more supervised classification algorithms to StudPerf using the exact same preprocessing logic, `Pipeline` structure, and 80/20 stratified split (`random_state=42`, `519` train / `130` test) established in Phases 2 and 3:

3. **K-Nearest Neighbors (`KNeighborsClassifier`)** — baseline `K=5`, `metric="euclidean"`, `weights="uniform"`
4. **Decision Tree (`DecisionTreeClassifier`)** — baseline `criterion="gini"`, `max_depth=5`, `random_state=42`

Hyperparameter selection used **5-fold `StratifiedKFold` cross-validation strictly on the training set (`n = 519`)** with **Macro F1** as the primary selection metric. The held-out test set (`n = 130`) remained untouched until final evaluation at threshold `0.50`.

---

## 2. 5-Fold Stratified Cross-Validation Results (Training Data Only)

### 2.1 KNN (`metric="euclidean"`, `weights="uniform"`)

| `K` (`n_neighbors`) | Mean Macro F1 | Std | Fold Scores |
|---:|---:|---:|---|
| **`3` (Selected)** | **0.7330** | 0.0534 | `[0.7954, 0.7796, 0.6703, 0.7499, 0.6699]` |
| `5` (Baseline) | 0.7035 | 0.0330 | `[0.7645, 0.6923, 0.6703, 0.7087, 0.6819]` |
| `7` | 0.7149 | 0.0677 | `[0.7954, 0.6808, 0.6028, 0.7645, 0.7308]` |
| `9` | 0.6993 | 0.0821 | `[0.7800, 0.7111, 0.5425, 0.7458, 0.7170]` |
| `11` | 0.6971 | 0.0490 | `[0.7458, 0.7111, 0.6028, 0.7087, 0.7170]` |

### 2.2 Decision Tree (`criterion="gini"`, `random_state=42`)

| `max_depth` | Mean Macro F1 | Std | Fold Scores |
|---:|---:|---:|---|
| `3` | 0.8176 | 0.0348 | `[0.8510, 0.8673, 0.7915, 0.7802, 0.7980]` |
| `5` (Baseline) | 0.8187 | 0.0269 | `[0.8085, 0.8594, 0.8197, 0.7767, 0.8291]` |
| **`7` (Selected)** | **0.8213** | 0.0409 | `[0.8085, 0.8992, 0.8052, 0.7784, 0.8150]` |
| `10` | 0.8213 | 0.0409 | `[0.8085, 0.8992, 0.8052, 0.7784, 0.8150]` |

`max_depth=7` and `max_depth=10` produced identical CV scores, indicating the trees stop splitting before depth 10 on these folds; `max_depth=7` was selected first as the simpler model.

---

## 3. Baseline vs CV-Selected Test Set Results (`n = 130`, Threshold = `0.50`)

| Configuration | Accuracy | Precision | Pass Recall | Fail Recall | F1 (Pass) | Macro F1 | ROC-AUC | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| KNN Baseline (`K=5`) | 0.8538 | 0.8824 | 0.9545 | 0.3000 | 0.9170 | 0.6521 | 0.7668 | 6 | 14 | 5 | 105 |
| **KNN Selected (`K=3`)** | 0.8615 | 0.8833 | 0.9636 | 0.3000 | 0.9217 | 0.6609 | 0.7450 | 6 | 14 | 4 | 106 |
| Decision Tree Baseline (`depth=5`) | 0.8769 | 0.9196 | 0.9364 | 0.5500 | 0.9279 | 0.7534 | 0.8264 | 11 | 9 | 7 | 103 |
| **Decision Tree Selected (`depth=7`)** | 0.8692 | 0.9189 | 0.9273 | 0.5500 | 0.9231 | 0.7436 | 0.7305 | 11 | 9 | 8 | 102 |

- **KNN (`K=3`)** slightly improved test Accuracy (`+0.77%`), Pass Recall (`+0.91%`), and Macro F1 (`+0.88%`) over `K=5`, though ROC-AUC dipped (`0.7450` vs `0.7668`) and Fail Recall stayed at **`0.3000` (`6/20`)**.
- **Decision Tree (`depth=7`)** scored marginally higher in CV (`0.8213` vs `0.8187`), but on the untouched test set the shallower **baseline (`depth=5`)** generalized better on ROC-AUC (`0.8264` vs `0.7305`) and Macro F1 (`0.7534` vs `0.7436`) — a classic indicator of mild overfitting at greater depth on a small training set.

---

## 4. Combined Four-Model Comparison (Held-Out Test Set, `n = 130`, Threshold = `0.50`)

| Model | Accuracy | Precision | Pass Recall | Fail Recall | F1 (Pass) | Macro F1 | ROC-AUC | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | **0.9077** | **0.9455** | 0.9455 | **0.7000** | **0.9455** | **0.8227** | **0.9273** | 14 | 6 | 6 | 104 |
| Decision Tree (`depth=7`) | 0.8692 | 0.9189 | 0.9273 | 0.5500 | 0.9231 | 0.7436 | 0.7305 | 11 | 9 | 8 | 102 |
| KNN (`K=3`) | 0.8615 | 0.8833 | **0.9636** | 0.3000 | 0.9217 | 0.6609 | 0.7450 | 6 | 14 | 4 | 106 |
| Gaussian Naive Bayes | 0.7308 | 0.8947 | 0.7727 | 0.5000 | 0.8293 | 0.5965 | 0.5968 | 10 | 10 | 25 | 85 |

---

## 5. Key Analysis & Visualizations

1. **Overall winner**: **Logistic Regression** leads on Accuracy (`0.9077`), Precision (`0.9455`), Fail Recall (`0.7000`), F1 (`0.9455`), Macro F1 (`0.8227`), and ROC-AUC (`0.9273`).
2. **Why KNN struggles on Fail Recall (`30%`)**: In the `58`-dimensional encoded space, `43` binary one-hot features dilute Euclidean distances to the most predictive numerical features (`G1`, `G2`, `failures`). Combined with the `5.49 : 1` Pass imbalance, uniform voting favors the majority class (`14/20` failing students misclassified as Pass).
3. **Why Decision Tree is stronger than KNN and Naive Bayes**: It naturally selects high-information splits (such as `G2`, `G1`, `failures`) regardless of irrelevant one-hot features, achieving `0.5500` Fail Recall and `0.7436` Macro F1. However, a single unpruned/deeper tree has higher variance than regularized Logistic Regression on `n = 519` rows.

### Generated Visualizations
- [knn_confusion_matrix.png](knn_confusion_matrix.png) — Confusion matrix for selected `KNN (K=3)` (`6/14/4/106`).
- [decision_tree_confusion_matrix.png](decision_tree_confusion_matrix.png) — Confusion matrix for selected `Decision Tree (depth=7)` (`11/9/8/102`).
- [roc_comparison_all_models.png](roc_comparison_all_models.png) — ROC curves for all four saved models on the identical test set.
- [all_models_comparison.png](all_models_comparison.png) — Grouped bar chart comparing all four models across Accuracy, Precision, Pass Recall, Fail Recall, F1-Score, Macro F1, and ROC-AUC.

---

## 6. Verification & Integrity

- Original dataset SHA-256 unchanged: `A7594A11D7771C0EFE1A740824E0E833DA9C4CAD07C39A9766A874575563FB3F`
- Existing Phase 3 files (`logistic_regression.joblib`, `naive_bayes.joblib`, `model_comparison.csv`, `model_metrics.json`, `model_evaluation_report.md`, and Phase 3 plots) were **not** overwritten.
- All CV tuning occurred strictly on `X_train` (`519` rows) inside scikit-learn `Pipeline` objects.
- Probability outputs for all models lie in `[0.0, 1.0]` with row sums equal to `1.000000`.
