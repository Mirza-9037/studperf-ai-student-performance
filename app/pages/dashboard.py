import pandas as pd
import streamlit as st

from app.components import header
from app.data import RESULTS, load_students, safe_csv

header("StudPerf Intelligence", "Student performance prediction and behavior clustering")

students = load_students()
models = safe_csv(RESULTS / "all_models_comparison.csv", required=("model", "macro_f1"))
COLUMNS = ("cluster", "n_students", "avg_absences", "avg_studytime", "avg_walc", "avg_g3_posthoc")
clusters = safe_csv(RESULTS / "cluster_profiles.csv", required=COLUMNS)

cards = st.columns(4)
if students is not None:
    cards[0].metric("Students", len(students))
    cards[1].metric("Pass rate (G3 >= 10)", f"{students['Pass'].mean():.1%}")
if models is not None:
    best = models.loc[models["macro_f1"].idxmax()]
    cards[2].metric("Best macro F1", f"{best['macro_f1']:.4f}", help=best["model"])
if clusters is not None:
    cards[3].metric("Behavior clusters", len(clusters))

left, right = st.columns(2)
if models is not None:
    with left:
        st.subheader("Macro F1 by model (test set)")
        st.bar_chart(models, x="model", y="macro_f1", horizontal=True, sort="-macro_f1", x_label="", y_label="")
if students is not None:
    with right:
        st.subheader("Final grade (G3) distribution")
        counts = students["G3"].value_counts().reindex(range(21), fill_value=0)
        st.bar_chart(pd.DataFrame({"G3": counts.index, "Students": counts.values}), x="G3", y="Students")

if clusters is not None:
    st.subheader("Cluster snapshot")
    st.dataframe(
        clusters[list(COLUMNS)],
        hide_index=True,
        width="stretch",
    )
