import streamlit as st

from app.components import header, show_image, show_report
from app.data import CLASSIFIERS, RESULTS, safe_csv

header("Model Comparison", "Saved evaluation results: 130 test students, threshold 0.50")

table = safe_csv(RESULTS / "all_models_comparison.csv", required=("model",))
if table is not None:
    st.dataframe(table, hide_index=True, width="stretch")
    metric = st.selectbox("Metric", ["macro_f1", "accuracy", "precision", "recall_pass", "recall_fail", "f1_score", "roc_auc"])
    if metric in table.columns:
        st.bar_chart(table, x="model", y=metric, horizontal=True, sort=f"-{metric}", x_label="", y_label="")
    else:
        st.warning(f"Column {metric} is not in the results file.")

charts, matrices, reports = st.tabs(["Charts", "Confusion matrices", "Reports"])
with charts:
    show_image(RESULTS / "all_models_comparison.png")
    show_image(RESULTS / "roc_comparison_all_models.png")
with matrices:
    name = st.selectbox("Model", list(CLASSIFIERS))
    _, middle, _ = st.columns([1, 2, 1])
    with middle:
        show_image(RESULTS / CLASSIFIERS[name][1])
with reports:
    report = st.selectbox("Report", ["model_evaluation_report.md", "additional_models_report.md",
                                     "ensemble_models_report.md"])
    show_report(RESULTS / report)
