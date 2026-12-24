"""
StudPerf — Phase 2: Data Preprocessing and Feature Engineering

Loads Dataset/student-por.csv (sep=';'), derives the binary target Pass
(1 if G3 >= 10 else 0), strictly removes G3 and Pass from input features,
performs a stratified 80/20 train/test split (random_state=42), fits a
Scikit-learn ColumnTransformer preprocessing pipeline ONLY on X_train,
transforms X_train and X_test, verifies integrity and zero leakage, and saves:

- models/preprocessor.joblib
- preprocessed_data/X_train.csv
- preprocessed_data/X_test.csv
- preprocessed_data/y_train.csv
- preprocessed_data/y_test.csv

No machine learning models are trained in this phase.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "Dataset" / "student-por.csv"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "preprocessed_data"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"

EXPECTED_ROWS = 649
EXPECTED_COLS = 33
PASS_THRESHOLD = 10
TEST_SIZE = 0.20
RANDOM_STATE = 42


def compute_sha256(file_path: Path) -> str:
    """Return uppercase SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def load_data(data_path: Path) -> tuple[pd.DataFrame, str]:
    """Load the original CSV using sep=';' and verify basic integrity."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    sha_before = compute_sha256(data_path)
    df = pd.read_csv(data_path, sep=";")

    assert len(df) == EXPECTED_ROWS, f"Expected {EXPECTED_ROWS} rows, got {len(df)}"
    assert df.shape[1] == EXPECTED_COLS, f"Expected {EXPECTED_COLS} cols, got {df.shape[1]}"
    return df, sha_before


def prepare_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Create binary target Pass (1 if G3 >= 10 else 0) and separate X and y.
    Strictly exclude G3 and Pass from X.
    """
    y = (df["G3"] >= PASS_THRESHOLD).astype(int).rename("Pass")
    X = df.drop(columns=["G3"]).copy()

    # Double-check target leakage rules
    assert "G3" not in X.columns, "Leakage error: G3 must not be present in X!"
    assert "Pass" not in X.columns, "Leakage error: Pass must not be present in X!"
    assert ((y == 1) == (df["G3"] >= PASS_THRESHOLD)).all()
    assert ((y == 0) == (df["G3"] < PASS_THRESHOLD)).all()

    return X, y


def identify_feature_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Automatically identify numerical and categorical feature columns."""
    numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "string", "category", "bool"]).columns.tolist()

    assert len(numerical_cols) + len(categorical_cols) == X.shape[1], (
        "Some columns were not classified as numerical or categorical."
    )
    return numerical_cols, categorical_cols


def build_preprocessor(numerical_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    """Build Scikit-learn ColumnTransformer with separate numeric and categorical pipelines."""
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numerical_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    return preprocessor


def print_class_distribution(name: str, y: pd.Series) -> None:
    counts = y.value_counts().sort_index()
    total = len(y)
    fail_cnt = int(counts.get(0, 0))
    pass_cnt = int(counts.get(1, 0))
    print(f"  {name:12s}: total={total:3d} | Fail (0)={fail_cnt:3d} ({fail_cnt / total * 100:5.2f}%) | Pass (1)={pass_cnt:3d} ({pass_cnt / total * 100:5.2f}%)")


def clean_feature_names(raw_names: np.ndarray) -> list[str]:
    """Preserve readable original feature names by stripping transformer prefixes."""
    cleaned = []
    for name in raw_names:
        if name.startswith("num__"):
            cleaned.append(name[len("num__"):])
        elif name.startswith("cat__"):
            cleaned.append(name[len("cat__"):])
        else:
            cleaned.append(name)
    return cleaned


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 74)
    print("STUDPERF PHASE 2: DATA PREPROCESSING AND FEATURE ENGINEERING")
    print("=" * 74)

    # 1. Load original dataset
    df, sha_before = load_data(DATA_PATH)
    print(f"Dataset path         : {DATA_PATH}")
    print(f"Original shape       : {df.shape}")
    print(f"SHA-256 (before)     : {sha_before}")

    # 2. Separate features and target (no G3, no Pass in X)
    X, y = prepare_features_and_target(df)
    print(f"\nInput features shape : {X.shape}")
    print(f"Target shape         : {y.shape}")
    print(f"G3 in X?             : {'G3' in X.columns}")
    print(f"Pass in X?           : {'Pass' in X.columns}")

    # 3. Identify numerical and categorical columns automatically
    numerical_cols, categorical_cols = identify_feature_types(X)
    print(f"\nNumerical columns ({len(numerical_cols)}):")
    print(f"  {numerical_cols}")
    print(f"Categorical columns ({len(categorical_cols)}):")
    print(f"  {categorical_cols}")

    # 4. Stratified 80/20 train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print("\n" + "-" * 74)
    print("TRAIN / TEST SPLIT (80% / 20%, random_state=42, stratify=y)")
    print("-" * 74)
    print(f"Training records     : {len(X_train)}")
    print(f"Testing records      : {len(X_test)}")
    print(f"Combined records     : {len(X_train) + len(X_test)}")
    print_class_distribution("Full dataset", y)
    print_class_distribution("Train set", y_train)
    print_class_distribution("Test set", y_test)

    # 5. Build and fit preprocessing pipeline ONLY on X_train
    preprocessor = build_preprocessor(numerical_cols, categorical_cols)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # Verify fitted sample count equals training set size (not full dataset)
    fitted_scaler_samples = int(preprocessor.named_transformers_["num"].named_steps["scaler"].n_samples_seen_)
    assert fitted_scaler_samples == len(X_train), (
        f"Preprocessor was not fitted strictly on X_train! n_samples_seen_={fitted_scaler_samples}"
    )

    raw_feature_names = preprocessor.get_feature_names_out()
    feature_names = clean_feature_names(raw_feature_names)

    # Confirm no G3 or Pass leaked into encoded feature names
    leaked = [f for f in feature_names if f == "G3" or f.startswith("G3_") or f == "Pass" or f.startswith("Pass_")]
    assert not leaked, f"Leakage detected in encoded features: {leaked}"

    X_train_df = pd.DataFrame(X_train_processed, columns=feature_names, index=X_train.index)
    X_test_df = pd.DataFrame(X_test_processed, columns=feature_names, index=X_test.index)

    # 6. Check for missing and infinite values after transformation
    train_nans = int(X_train_df.isna().sum().sum())
    test_nans = int(X_test_df.isna().sum().sum())
    train_infs = int(np.isinf(X_train_df.to_numpy()).sum())
    test_infs = int(np.isinf(X_test_df.to_numpy()).sum())

    assert train_nans == 0 and test_nans == 0, "NaN values found after preprocessing!"
    assert train_infs == 0 and test_infs == 0, "Infinite values found after preprocessing!"

    num_encoded_count = len(numerical_cols)
    cat_encoded_names = feature_names[num_encoded_count:]

    print("\n" + "-" * 74)
    print("PREPROCESSING & FEATURE ENGINEERING SUMMARY")
    print("-" * 74)
    print(f"Fitted on samples    : {fitted_scaler_samples} (X_train only)")
    print(f"Encoded feature count: {len(feature_names)} ({num_encoded_count} numerical + {len(cat_encoded_names)} one-hot categorical)")
    print(f"X_train encoded shape: {X_train_df.shape}")
    print(f"X_test encoded shape : {X_test_df.shape}")
    print(f"NaNs after transform : train={train_nans}, test={test_nans}")
    print(f"Infs after transform : train={train_infs}, test={test_infs}")
    print(f"\nAll Encoded Feature Names ({len(feature_names)}):")
    print(f"  {feature_names}")

    # 7. Save preprocessor and datasets
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    X_train_df.to_csv(OUTPUT_DIR / "X_train.csv", index=False)
    X_test_df.to_csv(OUTPUT_DIR / "X_test.csv", index=False)
    y_train.to_frame(name="Pass").to_csv(OUTPUT_DIR / "y_train.csv", index=False)
    y_test.to_frame(name="Pass").to_csv(OUTPUT_DIR / "y_test.csv", index=False)

    # 8. Final verification
    sha_after = compute_sha256(DATA_PATH)
    assert sha_before == sha_after, "Original CSV SHA-256 changed!"
    assert len(X_train_df) + len(X_test_df) == EXPECTED_ROWS
    assert y_train.nunique() == 2 and y_test.nunique() == 2

    print("\n" + "=" * 74)
    print("VERIFICATION CHECKS")
    print("=" * 74)
    print(f"Train + Test == 649          : {len(X_train_df) + len(X_test_df)} == {EXPECTED_ROWS} -> PASS")
    print(f"No G3 or Pass in features    : True -> PASS")
    print(f"Both classes in train & test : train={sorted(y_train.unique().tolist())}, test={sorted(y_test.unique().tolist())} -> PASS")
    print(f"No NaN or Inf values         : True -> PASS")
    print(f"Fitted on X_train only       : n_samples_seen_={fitted_scaler_samples} == {len(X_train)} -> PASS")
    print(f"Original CSV SHA-256 match   : {sha_before == sha_after} ({sha_after}) -> PASS")
    print(f"ML models trained            : None (Phase 2 only)")


if __name__ == "__main__":
    main()
