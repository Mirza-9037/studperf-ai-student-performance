import streamlit as st
from app.components import header, show_image, show_report
from app.data import EDA, load_students

header("Student insights","Explore how grades, attendance and study habits appear across this dataset.","DATA EXPLORATION")
students=load_students()
if students is not None:
    with st.expander("Refine the dataset",expanded=False):
        a,b=st.columns(2)
        schools=a.multiselect("School",sorted(students["school"].unique()),default=sorted(students["school"].unique()))
        sexes=b.multiselect("Sex",sorted(students["sex"].unique()),default=sorted(students["sex"].unique()))
    data=students[students["school"].isin(schools)&students["sex"].isin(sexes)]
    if data.empty:
        st.warning("No students match these filters.")
    else:
        a,b,c=st.columns(3)
        a.metric("Students",f"{len(data):,}")
        b.metric("Pass rate",f"{data['Pass'].mean():.1%}")
        c.metric("Average final grade",f"{data['G3'].mean():.1f}/20")
        st.markdown("---")
        x,y=st.columns(2)
        with x:
            st.markdown("#### Final grade by study time")
            st.bar_chart(data.groupby("studytime")["G3"].mean(),x_label="Study time code",y_label="Average grade")
        with y:
            st.markdown("#### Attendance and final grade")
            st.scatter_chart(data,x="absences",y="G3")
        st.caption("These are associations in the observed dataset. They do not establish that one factor causes a grade outcome.")
        with st.expander("View filtered student records"):
            st.dataframe(data,hide_index=True,use_container_width=True)
st.markdown("---")
st.markdown("### Research visuals")
charts=sorted(EDA.glob("*.png"))
if not charts:
    st.warning("No EDA charts found in EDA_Reports.")
else:
    chosen=st.selectbox("Saved chart",charts,format_func=lambda p:p.stem.replace("_"," ").title())
    show_image(chosen)
with st.expander("Read the exploratory analysis report"):
    show_report(EDA/"eda_report.md")
