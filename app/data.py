"""File paths and cached loaders. Every loader reads only. Nothing here writes to disk."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "Dataset" / "student-por.csv"
MODELS = ROOT / "models"
RESULTS = ROOT / "model_results"
EDA = ROOT / "EDA_Reports"

# Display name -> (saved model file, confusion matrix image)
CLASSIFIERS = {
    "Logistic Regression": ("logistic_regression.joblib", "logistic_confusion_matrix.png"),
    "Gradient Boosting (depth=2)": ("gradient_boosting.joblib", "gradient_boosting_confusion_matrix.png"),
    "MLP Neural Network": ("mlp_neural_network.joblib", "mlp_confusion_matrix.png"),
    "Decision Tree (depth=7)": ("decision_tree.joblib", "decision_tree_confusion_matrix.png"),
    "Random Forest (depth=10)": ("random_forest.joblib", "random_forest_confusion_matrix.png"),
    "KNN (K=3)": ("knn.joblib", "knn_confusion_matrix.png"),
    "Gaussian Naive Bayes": ("naive_bayes.joblib", "naive_bayes_confusion_matrix.png"),
}


@st.cache_resource
def load_model(filename: str):
    return joblib.load(MODELS / filename)


@st.cache_data
def read_csv(path: Path, sep: str = ",") -> pd.DataFrame:
    return pd.read_csv(path, sep=sep)


def safe_model(filename: str):
    """Return the model, or show an error and return None."""
    try:
        return load_model(filename)
    except FileNotFoundError:
        st.error(f"Model file missing: models/{filename}")
    except Exception as error:
        st.error(f"Could not load models/{filename}. Check the versions in requirements.txt. Details: {error}")
    return None


def safe_csv(path: Path, sep: str = ",", required: tuple = ()):
    """Return the table, or show a warning and return None."""
    try:
        table = read_csv(path, sep)
        missing = [column for column in required if column not in table.columns]
        if missing:
            st.warning(f"{path.name} is missing columns: {', '.join(missing)}")
            return None
        return table
    except FileNotFoundError:
        st.warning(f"File missing: {path.relative_to(ROOT).as_posix()}")
    except Exception as error:
        st.warning(f"Could not read {path.name}: {error}")
    return None


def load_students():
    """Original dataset plus a Pass column, created in memory only."""
    students = safe_csv(DATASET, sep=";")
    if students is None:
        return None
    needed = {"G1", "G2", "G3", "school", "sex", "studytime", "failures", "absences"}
    if not needed.issubset(students.columns):
        st.warning("The dataset does not have the expected columns.")
        return None
    return students.assign(Pass=(students["G3"] >= 10).astype(int))
