# StudPerf Intelligence

Predict whether a student passes a Portuguese language course, and group students by behavior.
Built with scikit-learn and Streamlit.

## Features

| Page | What you get |
|---|---|
| Dashboard | Student count, pass rate, best macro F1, grade distribution, cluster snapshot |
| Prediction | Pass or Fail with probability from any of 7 saved models |
| Model Comparison | Metrics table, charts, ROC curves, confusion matrices, reports |
| Clustering | Assign a student to a K-Means cluster, compare profiles, view plots |
| Analytics | Filters, charts and saved EDA figures |
| Project Info | Phase summary, limits and all reports |

## Dataset

UCI Student Performance (ID 320), Portuguese course, `Dataset/student-por.csv`, 649 rows, 33 columns, `;` separator.
Target: `Pass = 1` if `G3 >= 10`. 549 students pass and 100 fail.

## Phases

1. EDA: `src/eda.py`
2. Preprocessing: `src/preprocessing.py`
3. Logistic Regression and Gaussian Naive Bayes: `src/train_models.py`
4. KNN and Decision Tree: `src/additional_models.py`
5. Random Forest, Gradient Boosting and MLP: `src/ensemble_models.py`
6. K-Means: `src/clustering.py`

## Results (test set, 130 students)

| Model | Accuracy | Macro F1 | ROC-AUC |
|---|---:|---:|---:|
| Logistic Regression | 0.9077 | 0.8227 | 0.9273 |
| Gradient Boosting (depth=2) | 0.9077 | 0.8151 | 0.9550 |
| MLP Neural Network | 0.8846 | 0.7828 | 0.9041 |
| Random Forest (depth=10) | 0.8615 | 0.7700 | 0.9123 |
| Decision Tree (depth=7) | 0.8692 | 0.7436 | 0.7305 |
| KNN (K=3) | 0.8615 | 0.6609 | 0.7450 |
| Gaussian Naive Bayes | 0.7308 | 0.5965 | 0.5968 |

Clustering: K=2, silhouette 0.1518, cluster sizes 439 and 210.

## Project structure

```
app.py                  Streamlit entry point
app/
  components.py         Reusable UI pieces
  data.py               Paths and cached loaders
  fields.py             Student input form
  pages/                One file per page
.streamlit/config.toml  Theme and settings
requirements.txt        Dependencies
Dataset/                Data and data dictionary
EDA_Reports/            Phase 1 report and charts
preprocessed_data/      Phase 2 train/test files
models/                 Saved models (.joblib)
model_results/          Metrics, plots and reports
src/                    Phase 1-6 scripts
```

## Run locally (Python 3.12)

Windows PowerShell:

```
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Linux or macOS:

```
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501.

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository.
2. Upload the contents of this project folder to the repository root. `app.py`, `requirements.txt` and `.streamlit/` must sit at the top level. Keep `models/`, `Dataset/` and `model_results/`.
3. Sign in at https://share.streamlit.io with GitHub.
4. Select Create app, then pick your repository and branch.
5. Set Main file path to `app.py`.
6. Open Advanced settings and set Python version to 3.12.
7. Select Deploy.

Git commands for steps 1 and 2:

```
git init
git add .
git commit -m "StudPerf Intelligence"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/studperf-intelligence.git
git push -u origin main
```

## Troubleshooting

| Problem | Fix |
|---|---|
| Model fails to load | Keep the versions in `requirements.txt`. Pickled models depend on the scikit-learn version |
| Install fails on Cloud | Check the Python version is 3.12. Change it by deleting and redeploying the app |
| File missing message | Confirm the folder names match exactly. Linux paths are case sensitive |

## Notes

- The app only reads models and results. It never trains or writes files.
- `joblib` files run code when loaded. Load only the files from this project.
- Pass/fail models use G1 and G2. They predict after the first two grading periods.
- The `src/` scripts rebuild models and results. Running them overwrites saved files.
