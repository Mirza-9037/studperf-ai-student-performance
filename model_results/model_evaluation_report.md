# StudPerf — Phase 3: Model Evaluation Report

## 1. Overview

This phase trains and evaluates our first two supervised classification models on the official UCI Student Performance Dataset (`Dataset/student-por.csv`, `n = 649`, Portuguese language course):

1. **Logistic Regression** (`max_iter=2000`, `random_state=42`)
2. **Gaussian Naive Bayes** (`GaussianNB()`)

| Property | Value |
|---|---|
| **Dataset** | `Dataset/student-por.csv` (SHA-256: `A7594A11D7771C0EFE1A740824E0E833DA9C4CAD07C39A9766A874575563FB3F`) |
| **Target** | `Pass = 1 if G3 >= 10 else 0` |
| **Input Features** | `32` raw features (`G3` and `Pass` excluded; `G1` and `G2` retained) -> `58` encoded features |
| **Split** | 80% Train (`519`: `439` Pass, `80` Fail) / 20% Test (`130`: `110` Pass, `20` Fail), `random_state=42`, `stratify=y` |
| **Threshold** | `0.50` |
| **Training Script** | `src/train_models.py` |

---

## 2. How the Models Work

### 2.1 Logistic Regression
Logistic Regression models the log-odds (logit) of the positive class (`Pass = 1`) as a linear combination of the input features:

$$z = w^T x + b, \qquad P(y = 1 \mid x) = \sigma(z) = \frac{1}{1 + e^{-z}}$$

During training, it finds weights $w$ and intercept $b$ that minimize regularized binary cross-entropy (log loss). Because it optimizes a discriminative linear boundary directly across all features simultaneously, it handles correlated features (such as `G1` and `G2`) and one-hot encoded indicators effectively under L2 regularization.

### 2.2 Bayes' Theorem
Bayes' theorem relates the posterior probability of a class $y$ given observed features $x$ to the prior probability and likelihood:

$$P(y \mid x) = \frac{P(x \mid y)\, P(y)}{P(x)}$$

- $P(y \mid x)$: Posterior probability of class $y$ (e.g., Pass or Fail) given the student's features.
- $P(y)$: Prior probability of class $y$ in the training set (`439/519 ≈ 0.8459` Pass, `80/519 ≈ 0.1541` Fail).
- $P(x \mid y)$: Likelihood of observing feature vector $x$ given class $y$.
- $P(x)$: Evidence (normalizing constant ensuring probabilities sum to 1).

### 2.3 Gaussian Naive Bayes
Gaussian Naive Bayes applies Bayes' theorem under two simplifying assumptions:
1. **Conditional independence ("naive")**: Features are assumed conditionally independent given the class:
   $$P(x_1, \dots, x_d \mid y) = \prod_{j=1}^{d} P(x_j \mid y)$$
2. **Gaussian likelihood**: Each feature $x_j$ within class $y$ is modeled as normally distributed with class-specific mean $\mu_{jy}$ and variance $\sigma^2_{jy}$:
   $$P(x_j \mid y) = \frac{1}{\sqrt{2\pi \sigma^2_{jy}}} \exp\left(-\frac{(x_j - \mu_{jy})^2}{2\sigma^2_{jy}}\right)$$

The model predicts the class with the highest posterior probability (or `Pass = 1` when `P(Pass | x) >= 0.50`).

---

## 3. Training Methodology

- Reused `load_data`, `prepare_features_and_target`, `identify_feature_types`, and `build_preprocessor` directly from `src/preprocessing.py`.
- Recreated the exact 80/20 stratified train/test split (`random_state=42`, `stratify=y`).
- Wrapped each classifier in an independent scikit-learn `Pipeline`:
  - `preprocessor`: `ColumnTransformer` with numeric (`SimpleImputer(median)` + `StandardScaler`) and categorical (`SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`).
  - `classifier`: `LogisticRegression(max_iter=2000, random_state=42)` or `GaussianNB()`.
- Fitted each pipeline **only** on `X_train` (`n_samples_seen_ = 519`).
- Kept `X_test` (`130` rows) completely untouched until final evaluation. No hyperparameter tuning was performed on the test set.

---

## 4. Evaluation Metrics

- **Accuracy**: Overall fraction of correct predictions (`(TP + TN) / N`). Can be optimistic under class imbalance.
- **Precision (Pass = 1)**: Of students predicted to pass, the fraction that actually passed (`TP / (TP + FP)`).
- **Pass Recall (Class 1 Sensitivity)**: Of students who actually passed, the fraction correctly identified (`TP / (TP + FN)`).
- **Fail Recall (Class 0 Specificity)**: Of students who actually failed, the fraction correctly flagged (`TN / (TN + FP)`). Crucial for early-warning academic support.
- **F1-Score (Pass = 1)**: Harmonic mean of precision and recall for Pass.
- **Macro F1**: Unweighted average of F1 for Fail and Pass, giving equal weight to both classes.
- **ROC-AUC**: Area under the Receiver Operating Characteristic curve across all thresholds (measures ranking ability).

---

## 5. Experimental Results (Test Set, `n = 130`, Threshold = `0.50`)

| Model | Accuracy | Precision | Pass Recall | Fail Recall | F1 (Pass) | Macro F1 | ROC-AUC | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | **0.9077** | **0.9455** | **0.9455** | **0.7000** | **0.9455** | **0.8227** | **0.9273** | 14 | 6 | 6 | 104 |
| **Gaussian Naive Bayes** | 0.7308 | 0.8947 | 0.7727 | 0.5000 | 0.8293 | 0.5965 | 0.5968 | 10 | 10 | 25 | 85 |

### Confusion Matrices
- **Logistic Regression**: `TN = 14`, `FP = 6`, `FN = 6`, `TP = 104`
  - Fail class precision/recall/F1: `0.7000 / 0.7000 / 0.7000` (support: `20`)
  - Pass class precision/recall/F1: `0.9455 / 0.9455 / 0.9455` (support: `110`)
- **Gaussian Naive Bayes**: `TN = 10`, `FP = 10`, `FN = 25`, `TP = 85`
  - Fail class precision/recall/F1: `0.2857 / 0.5000 / 0.3636` (support: `20`)
  - Pass class precision/recall/F1: `0.8947 / 0.7727 / 0.8293` (support: `110`)

### Predicted Probability Summary
- **Logistic Regression**:
  - `P(Pass=1)`: mean `0.8375`, min `0.0000`, max `1.0000`
  - `P(Fail=0)`: mean `0.1625`, min `0.0000`, max `1.0000`
  - Row sums: `[1.000000, 1.000000]`
- **Gaussian Naive Bayes**:
  - `P(Pass=1)`: mean `0.7312`, min `0.0000`, max `1.0000`
  - `P(Fail=0)`: mean `0.2688`, min `0.0000`, max `1.0000`
  - Row sums: `[1.000000, 1.000000]`

### Generated Visualizations
1. [logistic_confusion_matrix.png](logistic_confusion_matrix.png) — Logistic Regression confusion matrix (`14/6/6/104`).
2. [naive_bayes_confusion_matrix.png](naive_bayes_confusion_matrix.png) — Gaussian Naive Bayes confusion matrix (`10/10/25/85`).
3. [roc_comparison.png](roc_comparison.png) — ROC curve comparison showing Logistic Regression (`AUC = 0.9273`) well above Gaussian Naive Bayes (`AUC = 0.5968`).
4. [model_comparison.png](model_comparison.png) — Side-by-side grouped bar chart across Accuracy, Precision, Pass Recall, Fail Recall, F1-Score, and ROC-AUC.

---

## 6. Model Comparison: Which Performs Better and Why?

**Logistic Regression** clearly outperforms Gaussian Naive Bayes on **every single metric** (`+17.69%` accuracy, `+20.00%` fail recall, `+22.62%` macro F1, and `+0.3305` ROC-AUC).

Reasons:
1. **Violation of conditional independence**: The encoded feature space contains strongly correlated variables — notably `G1` and `G2` (`r = 0.8650`), as well as mutually exclusive one-hot encoded binary pairs (e.g., `school_GP` and `school_MS` have correlation `-1.0`). Gaussian Naive Bayes double-counts correlated evidence, hurting calibration and ranking.
2. **Violation of Gaussian assumption**: `43` of the `58` encoded features are binary one-hot indicators (`0/1`), and several numeric features (`absences`, `failures`) are heavily skewed. Modeling them as class-conditional Gaussians causes extreme likelihood values (especially for rare categories) and pushes probabilities toward `0` or `1`, degrading ROC-AUC to `0.5968`.
3. **Discriminative optimization**: Logistic Regression learns feature weights jointly to separate `Pass` from `Fail` with L2 regularization, naturally handling collinear one-hot columns and strong period-grade signals.

---

## 7. Limitations

1. **Single train/test split (`n_test = 130`, `20` Fail)**: With only `20` failing students in the test set, each misclassified Fail changes Fail recall by `5.0%`. Cross-validation on the training set should be added in later phases.
2. **Class imbalance (`5.49 : 1`)**: Neither model used class weighting or threshold tuning yet; even Logistic Regression missed `6/20` (`30%`) failing students at threshold `0.50`.
3. **Inclusion of prior grades (`G1`, `G2`)**: Strong performance relies heavily on `G1` and `G2`. A separate early-warning experiment (without `G1`/`G2`) is needed to measure performance before period grades are available.
4. **GaussianNB applied to one-hot features**: Standard `GaussianNB` is suboptimal for mixed continuous/one-hot encoded datasets compared with linear, tree-based, or hybrid Naive Bayes approaches.
5. **No hyperparameter tuning**: Both models used baseline settings (`max_iter=2000` for Logistic Regression, defaults for `GaussianNB`).
