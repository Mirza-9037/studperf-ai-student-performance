"""StudPerf Intelligence: Streamlit entry point. Run with: streamlit run app.py"""

import streamlit as st

st.set_page_config(page_title="StudPerf Intelligence", page_icon=":material/school:", layout="wide")

pages = [
    st.Page("app/pages/dashboard.py", title="Dashboard", icon=":material/dashboard:", default=True),
    st.Page("app/pages/prediction.py", title="Prediction", icon=":material/target:"),
    st.Page("app/pages/model_comparison.py", title="Model Comparison", icon=":material/leaderboard:"),
    st.Page("app/pages/clustering.py", title="Clustering", icon=":material/hub:"),
    st.Page("app/pages/analytics.py", title="Analytics", icon=":material/bar_chart:"),
    st.Page("app/pages/project_info.py", title="Project Info", icon=":material/info:"),
]

st.navigation(pages).run()
