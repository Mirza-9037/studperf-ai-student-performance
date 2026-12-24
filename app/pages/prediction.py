import pandas as pd
import streamlit as st

from app.components import header
from app.data import CLASSIFIERS, safe_model
from app.fields import FIELDS, input_form

header("Pass or Fail Prediction", "Pass means final grade G3 of 10 or higher on a 0-20 scale")
st.info("The saved models use G1 and G2. Use this page after the first two grading periods.")

name = st.selectbox("Model", list(CLASSIFIERS), help="Logistic Regression has the best test macro F1.")
compare = st.checkbox("Show results from all models")
values = input_form(list(FIELDS), "predict", "Predict")


def pass_probability(model, row: pd.DataFrame) -> float:
    pass_column = list(model.classes_).index(1)
    return float(model.predict_proba(row[list(model.feature_names_in_)])[0, pass_column])


if values:
    row = pd.DataFrame([values])
    model = safe_model(CLASSIFIERS[name][0])
    if model is not None:
        try:
            probability = pass_probability(model, row)
            left, right = st.columns(2)
            left.metric("Prediction", "Pass" if probability >= 0.5 else "Fail")
            right.metric("Probability of passing", f"{probability:.1%}")
            st.progress(min(max(probability, 0.0), 1.0))
        except Exception as error:
            st.error(f"Prediction failed: {error}")

    if compare:
        results = []
        for other, (filename, _) in CLASSIFIERS.items():
            other_model = safe_model(filename)
            if other_model is None:
                continue
            try:
                probability = pass_probability(other_model, row)
                results.append({"Model": other, "Prediction": "Pass" if probability >= 0.5 else "Fail",
                                "P(pass)": round(probability, 4)})
            except Exception as error:
                st.error(f"{other} failed: {error}")
        st.dataframe(pd.DataFrame(results), hide_index=True, width="stretch")
