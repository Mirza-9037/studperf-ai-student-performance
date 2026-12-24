import numpy as np
import pandas as pd
import pytest

from app.prediction_utils import pass_probability


class DummyClassifier:
    classes_ = np.array([0, 1])
    feature_names_in_ = np.array(["G2", "G1"])

    def predict_proba(self, frame):
        assert list(frame.columns) == ["G2", "G1"]
        return np.array([[0.25, 0.75]])


def test_pass_probability_uses_pass_class_and_model_feature_order():
    row = pd.DataFrame([{"G1": 12, "G2": 14}])
    assert pass_probability(DummyClassifier(), row) == pytest.approx(0.75)


def test_pass_probability_rejects_missing_features():
    row = pd.DataFrame([{"G1": 12}])
    with pytest.raises(ValueError, match="G2"):
        pass_probability(DummyClassifier(), row)


def test_pass_probability_rejects_models_without_pass_class():
    class FailOnlyModel(DummyClassifier):
        classes_ = np.array([0])

    row = pd.DataFrame([{"G1": 12, "G2": 14}])
    with pytest.raises(ValueError, match="Pass class"):
        pass_probability(FailOnlyModel(), row)


def test_pass_probability_requires_one_student():
    row = pd.DataFrame([{"G1": 12, "G2": 14}, {"G1": 10, "G2": 11}])
    with pytest.raises(ValueError, match="exactly one"):
        pass_probability(DummyClassifier(), row)
