import streamlit as st

from app.components import header, show_image, show_report
from app.data import EDA, load_students

header("Analytics", "Explore the Portuguese course dataset")

students = load_students()
if students is not None:
    left, right = st.columns(2)
    schools = left.multiselect("School", sorted(students["school"].unique()), sorted(students["school"].unique()))
    sexes = right.multiselect("Sex", sorted(students["sex"].unique()), sorted(students["sex"].unique()))
    data = students[students["school"].isin(schools) & students["sex"].isin(sexes)]

    if data.empty:
        st.warning("No students match these filters.")
    else:
        cards = st.columns(4)
        cards[0].metric("Students", len(data))
        cards[1].metric("Pass rate", f"{data['Pass'].mean():.1%}")
        cards[2].metric("Average G3", f"{data['G3'].mean():.2f}")
        cards[3].metric("Average absences", f"{data['absences'].mean():.2f}")

        left, right = st.columns(2)
        with left:
            st.subheader("Average G3 by study time")
            st.bar_chart(data.groupby("studytime")["G3"].mean(), x_label="Study time code", y_label="Average G3")
            st.subheader("Absences and G3")
            st.scatter_chart(data, x="absences", y="G3")
        with right:
            st.subheader("Pass rate by past failures")
            st.bar_chart(data.groupby("failures")["Pass"].mean(), x_label="Failures", y_label="Pass rate")
            st.subheader("G2 and G3")
            st.scatter_chart(data, x="G2", y="G3")

        with st.expander("View data"):
            st.dataframe(data, hide_index=True, width="stretch")

st.subheader("Saved EDA charts (all students)")
charts = sorted(EDA.glob("*.png"))
if not charts:
    st.warning("No EDA charts found in EDA_Reports.")
columns = st.columns(2)
for index, path in enumerate(charts):
    with columns[index % 2]:
        show_image(path, path.stem.replace("_", " ").title())
with st.expander("EDA report"):
    show_report(EDA / "eda_report.md")
