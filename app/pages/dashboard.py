import streamlit as st
import pandas as pd
from app.components import header
from app.data import RESULTS, load_students, safe_csv

header("A clearer view of student performance", "A compact workspace for understanding outcomes and exploring the student dataset.", "OVERVIEW")
students = load_students()
models = safe_csv(RESULTS / "all_models_comparison.csv", required=("model", "macro_f1"))
if students is not None:
    a,b,c=st.columns(3)
    a.metric("Students in dataset",f"{len(students):,}")
    b.metric("Observed pass rate",f"{students['Pass'].mean():.1%}")
    c.metric("Average final grade",f"{students['G3'].mean():.1f} / 20")
st.markdown("### Start here")
left,right=st.columns([1.35,1])
with left:
    st.markdown("#### Estimate a student's outcome")
    st.write("Use recent grades and a few academic details to estimate the probability of passing.")
    st.page_link("app/pages/prediction.py",label="Make a prediction",icon=":material/arrow_forward:")
with right:
    st.markdown("#### Explore the evidence")
    st.write("Review patterns in grades, attendance and study habits.")
    st.page_link("app/pages/analytics.py",label="View student insights",icon=":material/insights:")
if students is not None:
    st.markdown("---")
    st.markdown("### Dataset at a glance")
    x,y=st.columns(2)
    with x:
        st.markdown("#### Final grade distribution")
        counts=students["G3"].value_counts().reindex(range(21),fill_value=0)
        st.bar_chart(pd.DataFrame({"Grade":counts.index,"Students":counts.values}),x="Grade",y="Students")
    with y:
        st.markdown("#### Average grade by study time")
        study=students.groupby("studytime",as_index=False)["G3"].mean()
        study.columns=["Weekly study time (scale)","Average final grade"]
        st.bar_chart(study,x="Weekly study time (scale)",y="Average final grade")
    st.caption("UCI Student Performance — Portuguese course. Observed outcomes are descriptive, not causal.")
if models is not None:
    best=models.loc[models["macro_f1"].idxmax()]
    st.markdown("---")
    st.markdown("### Model at a glance")
    st.write(f"Best test-set macro F1: **{best['macro_f1']:.3f}** ({best['model']}).")
    st.page_link("app/pages/model_comparison.py",label="See full model evaluation",icon=":material/arrow_outward:")
