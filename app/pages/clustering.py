import pandas as pd
import streamlit as st

from app.components import header, show_image, show_report
from app.data import RESULTS, safe_csv, safe_model
from app.fields import input_form

header("Student Clustering", "K-Means on 17 behavior features. Grades are not inputs.")
st.info("The silhouette score is 0.15. The two groups overlap. Treat a cluster as a tendency, not a fixed type.")

profiles = safe_csv(RESULTS / "cluster_profiles.csv", required=("cluster",))
assign, compare, plots, report = st.tabs(["Assign a student", "Cluster profiles", "Plots", "Report"])

with assign:
    model = safe_model("kmeans.joblib")
    if model is not None:
        values = input_form(list(model.feature_names_in_), "cluster", "Find cluster")
        if values:
            try:
                row = pd.DataFrame([values])
                cluster = int(model.predict(row)[0])
                distances = model.transform(row)[0]
                st.success(f"This student belongs to Cluster {cluster}.")
                st.dataframe(pd.DataFrame({"Cluster": range(len(distances)), "Distance to center": distances.round(3)}),
                             hide_index=True)
                if profiles is not None:
                    match = profiles[profiles["cluster"] == cluster]
                    if not match.empty:
                        st.write("Profile of this cluster")
                        st.dataframe(match.T.rename(columns=lambda _: "Value"), width="stretch")
            except Exception as error:
                st.error(f"Clustering failed: {error}")

with compare:
    if profiles is not None:
        try:
            table = profiles.set_index("cluster").T
            table.columns = [f"Cluster {c}" for c in table.columns]
            st.dataframe(table, width="stretch")
            behavior = ["avg_studytime", "avg_failures", "avg_dalc", "avg_walc", "avg_goout", "avg_freetime", "avg_absences"]
            st.bar_chart(table.loc[behavior], stack=False)
            st.caption("Columns ending in posthoc were calculated after clustering.")
            st.download_button("Download cluster profiles", profiles.to_csv(index=False), "cluster_profiles.csv")
        except (KeyError, ValueError) as error:
            st.warning(f"cluster_profiles.csv has unexpected content: {error}")

with plots:
    left, right = st.columns(2)
    with left:
        show_image(RESULTS / "elbow_method.png")
    with right:
        show_image(RESULTS / "silhouette_scores.png")
    show_image(RESULTS / "pca_clusters.png", "PCA is used for this picture only.")

with report:
    show_report(RESULTS / "clustering_report.md")
