import pandas as pd
import streamlit as st
from app.components import header
from app.data import CLASSIFIERS, safe_model
from app.fields import FIELDS

header("Student outcome", "Enter recent academic results to estimate the likelihood of passing.", "PREDICTION WORKSPACE")
st.caption("The model uses first- and second-period grades. This is an estimate after those grading periods, not an early-term warning.")
PRIMARY = ["G1", "G2", "studytime", "failures", "absences", "age"]
ADVANCED = [name for name in FIELDS if name not in PRIMARY]


def pass_probability(model, row: pd.DataFrame) -> float:
    pass_column = list(model.classes_).index(1)
    return float(model.predict_proba(row[list(model.feature_names_in_)])[0, pass_column])


def render_field(name: str, key: str):
    label, spec, hint = FIELDS[name]
    if isinstance(spec, list):
        return st.selectbox(label, spec, help=hint, key=key)
    low, high, default = spec
    return st.number_input(label, min_value=low, max_value=high, value=default, help=hint, key=key)


with st.form("student_prediction"):
    st.markdown("#### Academic profile")
    st.caption("Six quick details to get started. Remaining features use suggested dataset defaults unless you change them.")
    values = {}
    cols = st.columns(3)
    for i, name in enumerate(PRIMARY):
        with cols[i % 3]:
            values[name] = render_field(name, f"primary_{name}")
    with st.expander("Additional student details · optional"):
        st.caption("These complete the feature set expected by the saved model.")
        extra_cols = st.columns(3)
        for i, name in enumerate(ADVANCED):
            with extra_cols[i % 3]:
                values[name] = render_field(name, f"advanced_{name}")
    submitted = st.form_submit_button("Calculate outcome", type="primary", use_container_width=True)

if submitted:
    row = pd.DataFrame([values])
    model = safe_model(CLASSIFIERS["Logistic Regression"][0])
    if model is not None:
        try:
            probability = pass_probability(model, row)
            passed = probability >= 0.5
            st.markdown("---")
            st.markdown("### Result")
            left, right = st.columns([1, 2])
            with left:
                st.metric("Estimated outcome", "Likely to pass" if passed else "At risk")
            with right:
                st.metric("Probability of passing", f"{probability:.1%}")
                st.progress(min(max(probability, 0.0), 1.0))
            if probability >= .7:
                st.success("The model estimates a stronger likelihood of passing.")
            elif passed:
                st.info("The estimate is above the pass threshold, but the outcome is not certain.")
            else:
                st.warning("The model estimates a higher risk of not reaching the passing grade.")
            st.caption("Logistic Regression · Threshold 0.50 · Target: G3 ≥ 10/20")
            with st.expander("Review submitted values"):
                st.dataframe(row.T.rename(columns={0: "Value"}), use_container_width=True)
        except Exception as error:
            st.error(f"Prediction could not be completed: {error}")
else:
    st.caption("No prediction has been run yet.")
