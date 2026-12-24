# StudPerf — Phase 2: Data Preprocessing & Feature Engineering Report

## 1. Overview

| Property | Value |
|---|---|
| **Source Dataset** | `Dataset/student-por.csv` (`sep=";"`) |
| **Original Shape** | `(649, 33)` |
| **Source SHA-256** | `A7594A11D7771C0EFE1A740824E0E833DA9C4CAD07C39A9766A874575563FB3F` (unchanged) |
| **Target Definition** | `Pass = 1 if G3 >= 10 else 0` |
| **Preprocessing Script** | `src/preprocessing.py` |
| **Saved Preprocessor** | `models/preprocessor.joblib` (`ColumnTransformer`) |
| **Environment** | Python 3.12, `scikit-learn 1.9.1`, `joblib 1.6.0`, `pandas 3.0.6`, `numpy 2.5.2` |
| **ML Models Trained** | None (Phase 2 only) |

---

## 2. Preprocessing Steps

1. **Data Loading**: Loaded `Dataset/student-por.csv` using `pd.read_csv(..., sep=";")` and verified `649` rows and `33` columns.
2. **Target Derivation**: Created binary target `y = (df["G3"] >= 10).astype(int)` named `Pass`.
3. **Target Exclusion**: Dropped `G3` from `X` and explicitly asserted that neither `G3` nor `Pass` appears in `X` (`32` input features total; `G1` and `G2` retained as prior period grades).
4. **Automatic Feature Type Detection**:
   - **Numerical (`15`)**: `age`, `Medu`, `Fedu`, `traveltime`, `studytime`, `failures`, `famrel`, `freetime`, `goout`, `Dalc`, `Walc`, `health`, `absences`, `G1`, `G2`
   - **Categorical (`17`)**: `school`, `sex`, `address`, `famsize`, `Pstatus`, `Mjob`, `Fjob`, `reason`, `guardian`, `schoolsup`, `famsup`, `paid`, `activities`, `nursery`, `higher`, `internet`, `romantic`
5. **Stratified Train/Test Split**: Split `X` and `y` 80% / 20% with `random_state=42` and `stratify=y` **before** fitting any transformers.
6. **Scikit-learn `ColumnTransformer` Pipeline**:
   - **Numerical pipeline (`num`)**: `SimpleImputer(strategy="median")` -> `StandardScaler()`
   - **Categorical pipeline (`cat`)**: `SimpleImputer(strategy="most_frequent")` -> `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`
   - **Remainder**: `drop`
7. **Fit/Transform Separation**: Fitted strictly on `X_train` (`n_samples_seen_ = 519`). Transformed `X_test` (`130` rows) using the already fitted pipeline.
8. **Post-Transform Quality Checks**: Verified `0` `NaN` values and `0` infinite (`inf`/`-inf`) values in both `X_train` and `X_test`.
9. **Persistence**: Saved `models/preprocessor.joblib` and CSV files (`X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv`) in `preprocessed_data/`.

---

## 3. Train / Test Split & Class Distribution

| Split | Records | Share | Fail (`0`, `G3 < 10`) | Pass (`1`, `G3 >= 10`) |
|---|---:|---:|---:|---:|
| **Full dataset** | 649 | 100.0% | 100 (15.41%) | 549 (84.59%) |
| **Training set** | 519 | 79.97% | 80 (15.41%) | 439 (84.59%) |
| **Test set** | 130 | 20.03% | 20 (15.38%) | 110 (84.62%) |

Both classes are preserved at virtually identical proportions across train and test sets due to stratified splitting.

---

## 4. Encoded Feature Summary

- **Total encoded features**: **`58`** (`15` scaled numerical + `43` one-hot encoded categorical)
- **Output shapes**: `X_train.csv` = `(519, 58)`, `X_test.csv` = `(130, 58)`, `y_train.csv` = `(519, 1)`, `y_test.csv` = `(130, 1)`
- **Original feature names preserved**: Yes — transformer prefixes (`num__`, `cat__`) were stripped for readability while keeping category suffixes (e.g., `school_GP`, `Mjob_teacher`).

### Numerical Features (15, imputed + standardized)
`age`, `Medu`, `Fedu`, `traveltime`, `studytime`, `failures`, `famrel`, `freetime`, `goout`, `Dalc`, `Walc`, `health`, `absences`, `G1`, `G2`

### One-Hot Encoded Categorical Features (43)
- `school`: `school_GP`, `school_MS`
- `sex`: `sex_F`, `sex_M`
- `address`: `address_R`, `address_U`
- `famsize`: `famsize_GT3`, `famsize_LE3`
- `Pstatus`: `Pstatus_A`, `Pstatus_T`
- `Mjob`: `Mjob_at_home`, `Mjob_health`, `Mjob_other`, `Mjob_services`, `Mjob_teacher`
- `Fjob`: `Fjob_at_home`, `Fjob_health`, `Fjob_other`, `Fjob_services`, `Fjob_teacher`
- `reason`: `reason_course`, `reason_home`, `reason_other`, `reason_reputation`
- `guardian`: `guardian_father`, `guardian_mother`, `guardian_other`
- `schoolsup`: `schoolsup_no`, `schoolsup_yes`
- `famsup`: `famsup_no`, `famsup_yes`
- `paid`: `paid_no`, `paid_yes`
- `activities`: `activities_no`, `activities_yes`
- `nursery`: `nursery_no`, `nursery_yes`
- `higher`: `higher_no`, `higher_yes`
- `internet`: `internet_no`, `internet_yes`
- `romantic`: `romantic_no`, `romantic_yes`

---

## 5. Leakage Prevention Verification

- **No target column in features**: `G3` and `Pass` were verified absent before and after encoding.
- **No fit on test/full data**: `train_test_split` ran first; `preprocessor.fit_transform(X_train)` recorded `n_samples_seen_ = 519` (matching `len(X_train)` exactly, not `649`).
- **Source file immutability**: `Dataset/student-por.csv` SHA-256 remained `A7594A11D7771C0EFE1A740824E0E833DA9C4CAD07C39A9766A874575563FB3F` before and after execution.

---

## 6. Limitations & Notes for Modeling Phase

1. **Multicollinearity from full one-hot encoding**: `OneHotEncoder(handle_unknown="ignore")` retains all categories (no `drop="first"`), which is safe for regularized/tree models and unseen categories, though unregularized linear models can see collinear binary pairs.
2. **Prior period grades (`G1`, `G2`)**: Included here as permitted. Because `G1` and `G2` correlate strongly with `G3`, downstream evaluation should consider both **full-feature models** (with `G1`, `G2`) and **early-warning models** (without `G1`, `G2`) if early intervention is a project goal.
3. **Class imbalance remains unaddressed**: Resampling (e.g., SMOTE) or class weighting is intentionally deferred to the training pipeline (inside cross-validation folds only) to avoid leaking synthetic samples into validation/test data.
4. **Small test minority class**: With only `20` failing students in `X_test`, each misclassified Fail shifts recall by `5%`, so cross-validation on the training set should accompany test metrics.
