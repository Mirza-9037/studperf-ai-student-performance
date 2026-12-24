"""Small, testable helpers used by the prediction page."""


def pass_probability(model, row):
    """Return the predicted probability for class 1 (Pass) for one-row input."""
    classes = list(getattr(model, "classes_", []))
    if 1 not in classes:
        raise ValueError("The loaded model does not contain the Pass class (1).")

    feature_names = getattr(model, "feature_names_in_", None)
    if feature_names is None:
        raise ValueError("The loaded model does not expose its expected feature names.")

    missing = [name for name in feature_names if name not in row.columns]
    if missing:
        raise ValueError(f"Prediction input is missing required features: {', '.join(missing)}")

    if len(row) != 1:
        raise ValueError("Prediction expects exactly one student row.")

    probabilities = model.predict_proba(row.loc[:, list(feature_names)])
    pass_column = classes.index(1)
    return float(probabilities[0, pass_column])
