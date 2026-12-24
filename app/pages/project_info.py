import streamlit as st

from app.components import header, show_report
from app.data import ROOT

header("Project Information", "What each phase built and where the results live")

st.markdown("""
| Phase | Work | Script |
|---|---|---|
| 1 | Exploratory data analysis | `src/eda.py` |
| 2 | Preprocessing and feature engineering | `src/preprocessing.py` |
| 3 | Logistic Regression, Gaussian Naive Bayes | `src/train_models.py` |
| 4 | KNN, Decision Tree | `src/additional_models.py` |
| 5 | Random Forest, Gradient Boosting, MLP | `src/ensemble_models.py` |
| 6 | K-Means clustering | `src/clustering.py` |

**Dataset:** UCI Student Performance, Portuguese course, 649 students.

**Limits**
- Data comes from two Portuguese secondary schools. Do not apply the results to other schools without new testing.
- Pass/fail models use G1 and G2, so they do not give a warning before those grades exist.
- Only 20 test students failed. Fail recall moves a lot with one student.
""")

REPORTS = {
    "Dataset information": "Dataset/dataset_info_report.md",
    "Phase 1: EDA": "EDA_Reports/eda_report.md",
    "Phase 2: Preprocessing": "preprocessed_data/preprocessing_report.md",
    "Phase 3: Model evaluation": "model_results/model_evaluation_report.md",
    "Phase 4: Additional models": "model_results/additional_models_report.md",
    "Phase 5: Ensemble models": "model_results/ensemble_models_report.md",
    "Phase 6: Clustering": "model_results/clustering_report.md",
}
choice = st.selectbox("Read a report", list(REPORTS))
show_report(ROOT / REPORTS[choice])
