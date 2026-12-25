from pathlib import Path

import joblib
import pandas as pd

from app.data import DATASET, MODELS, RESULTS
from app.fields import FIELDS
from app.prediction_utils import pass_probability


ROOT = Path(__file__).resolve().parents[1]


def _example_row(feature_names):
    values = {}
    for name in feature_names:
        _, spec, _ = FIELDS[name]
        values[name] = spec[0] if isinstance(spec, list) else spec[2]
    return pd.DataFrame([values], columns=feature_names)


def test_dataset_and_evaluation_artifacts_are_present_and_consistent():
    students = pd.read_csv(DATASET, sep=";")
    comparison = pd.read_csv(RESULTS / "all_models_comparison.csv")

    assert len(students) == 649
    assert {"G1", "G2", "G3", "studytime", "failures", "absences"}.issubset(students.columns)
    assert students["G3"].between(0, 20).all()
    assert set(comparison["model"]) == {
        "Logistic Regression",
        "Gradient Boosting",
        "MLP Neural Network",
        "Decision Tree",
        "Random Forest",
        "KNN",
        "Gaussian Naive Bayes",
    }


def test_saved_prediction_model_loads_and_returns_valid_probability():
    model = joblib.load(MODELS / "logistic_regression.joblib")
    row = _example_row(list(model.feature_names_in_))

    probability = pass_probability(model, row)

    assert 0.0 <= probability <= 1.0


def test_saved_clustering_model_loads_and_accepts_example_profile():
    model = joblib.load(MODELS / "kmeans.joblib")
    row = _example_row(list(model.feature_names_in_))

    cluster = model.predict(row)

    assert len(cluster) == 1
    assert int(cluster[0]) in range(model.n_clusters)
