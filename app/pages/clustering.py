import pandas as pd
import streamlit as st
from app.components import header, show_image, show_report
from app.data import RESULTS, safe_csv, safe_model
from app.fields import input_form

header("Behavior groups","Explore broad patterns in student habits using the saved K-Means model.","UNSUPERVISED LEARNING")
st.warning("The silhouette score is approximately 0.15, indicating weak separation. Clusters overlap and should be treated as broad tendencies—not labels or fixed student types.")
profiles=safe_csv(RESULTS/"cluster_profiles.csv",required=("cluster",))
assign,compare,plots,report=st.tabs(["Assign a profile","Compare groups","Visual evidence","Research report"])
with assign:
    model=safe_model("kmeans.joblib")
    if model is not None:
        st.caption("Enter the 17 behavior features. Grades are not used by this clustering model.")
        values=input_form(list(model.feature_names_in_),"cluster","Find behavior group")
        if values:
            try:
                row=pd.DataFrame([values])
                cluster=int(model.predict(row)[0])
                distances=model.transform(row)[0]
                st.markdown("### Closest group")
                st.metric("Assigned cluster",f"Cluster {cluster}")
                st.caption("Distance to each cluster centre (smaller means closer).")
                st.dataframe(pd.DataFrame({"Cluster":range(len(distances)),"Distance":distances.round(3)}),hide_index=True,use_container_width=True)
                if profiles is not None:
                    match=profiles[profiles["cluster"]==cluster]
                    if not match.empty:
                        with st.expander("View this group's average profile",expanded=True):
                            st.dataframe(match.T.rename(columns=lambda _:"Value"),use_container_width=True)
            except Exception as error:
                st.error(f"Clustering failed: {error}")
with compare:
    if profiles is not None:
        try:
            table=profiles.set_index("cluster").T
            table.columns=[f"Cluster {c}" for c in table.columns]
            st.dataframe(table,use_container_width=True)
            behavior=[c for c in ["avg_studytime","avg_failures","avg_dalc","avg_walc","avg_goout","avg_freetime","avg_absences"] if c in table.index]
            st.bar_chart(table.loc[behavior],stack=False)
            st.caption("Columns ending in posthoc describe outcomes after clustering; they were not clustering inputs.")
            st.download_button("Download cluster profiles",profiles.to_csv(index=False),"cluster_profiles.csv")
        except (KeyError,ValueError) as error:
            st.warning(f"cluster_profiles.csv has unexpected content: {error}")
with plots:
    a,b=st.columns(2)
    with a: show_image(RESULTS/"elbow_method.png")
    with b: show_image(RESULTS/"silhouette_scores.png")
    show_image(RESULTS/"pca_clusters.png","PCA is used for this visualisation only.")
with report:
    show_report(RESULTS/"clustering_report.md")
