# StudPerf Intelligence

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://studperf-ai-student-performance.streamlit.app/)

**Live application:** https://studperf-ai-student-performance.streamlit.app/

StudPerf Intelligence is publicly deployed on **Streamlit Community Cloud**. Open the live website to use the application; visitors do not need to install Python or run the project locally.

Predict whether a student passes a Portuguese language course and explore student performance patterns. Built with Python, scikit-learn and Streamlit.

## Features

| Page | What it does |
|---|---|
| Dashboard | Summarises the dataset, pass rate, grade distribution and clustering results |
| Prediction | Estimates pass probability using the saved Logistic Regression model |
| Model Comparison | Compares seven saved classifiers using metrics, ROC curves, confusion matrices and classification reports |
| Clustering | Assigns student profiles to K-Means groups and visualises their characteristics |
| Analytics | Explores student attributes and saved exploratory data analysis |
| Project Info | Explains the project phases, methodology and limitations |

**Important:** the Prediction page currently uses Logistic Regression. The other six saved classifiers are evaluated on the Model Comparison page; they are not selectable in the prediction form.

## Dataset

- Source: UCI Student Performance dataset (ID 320), Portuguese-language course.
- File: `Dataset/student-por.csv`
- Size: 649 students and 33 columns; semicolon-separated.
- Target: `Pass = 1` when final grade `G3 >= 10` (otherwise 0).
- The prediction is made after first- and second-period grades (`G1` and `G2`) are available. It is not a prediction made before the student receives grades.

## How prediction works

The form displays six main inputs: `G1`, `G2`, `studytime`, `failures`, `absences` and `age`. The saved Logistic Regression model expects the full feature set used during training. Other features are therefore populated with fixed example defaults defined in `app/fields.py`.

These defaults are **not personalised values, nor are they calculated from the current student or inferred from dataset averages**. Users should open the optional details section and replace defaults with known student information when available. The app displays the complete feature row used for each prediction.

The probability is the model's estimated probability for the positive class (Pass), using a 0.50 decision threshold. It is an estimate, not a guarantee of a student's final result.

## Project phases

1. Exploratory data analysis: `src/eda.py`
2. Preprocessing: `src/preprocessing.py`
3. Logistic Regression and Gaussian Naive Bayes: `src/train_models.py`
4. KNN and Decision Tree: `src/additional_models.py`
5. Random Forest, Gradient Boosting and MLP: `src/ensemble_models.py`
6. K-Means clustering: `src/clustering.py`

## Classification results

Saved evaluation results on the held-out test set (130 students). These are existing project results; opening the Streamlit app does not retrain the models.

| Model | Accuracy | Macro F1 | ROC-AUC |
|---|---:|---:|---:|
| Logistic Regression | 0.9077 | 0.8227 | 0.9273 |
| Gradient Boosting (depth=2) | 0.9077 | 0.8151 | 0.9550 |
| MLP Neural Network | 0.8846 | 0.7828 | 0.9041 |
| Random Forest (depth=10) | 0.8615 | 0.7700 | 0.9123 |
| Decision Tree (depth=7) | 0.8692 | 0.7436 | 0.7305 |
| KNN (K=3) | 0.8615 | 0.6609 | 0.7450 |
| Gaussian Naive Bayes | 0.7308 | 0.5965 | 0.5968 |

Logistic Regression has the highest Macro F1 in the saved comparison. Gradient Boosting has the highest ROC-AUC. Which metric matters most depends on the evaluation objective; accuracy alone does not describe performance on both classes.

## Clustering results and limitation

K-Means uses 17 student-behavior features, with grades excluded. The saved run uses K=2 and reports a silhouette score of 0.1518 (cluster sizes 439 and 210). This indicates weak separation and substantial overlap. Treat clusters as broad exploratory tendencies, not definitive student types or validated risk categories.

## Project structure

```
app.py                  Streamlit entry point
app/
  components.py         Reusable UI pieces
  data.py               Paths and cached loaders
  fields.py             Student input definitions
  prediction_utils.py   Prediction probability helper
  pages/                Streamlit pages
tests/                  Automated unit tests
.github/workflows/      GitHub Actions workflow
Dataset/                Dataset and data dictionary
EDA_Reports/            EDA report and charts
preprocessed_data/      Train/test data
models/                 Saved models (.joblib)
model_results/          Metrics, plots and reports
src/                    EDA, preprocessing and model scripts
```

## Run locally (Python 3.12)

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install pytest
pytest -q
streamlit run app.py
```

Linux or macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install pytest
pytest -q
streamlit run app.py
```

Open http://localhost:8501.

## GitHub Actions

A workflow in `.github/workflows/tests.yml` installs the app dependencies and runs the unit tests on pushes and pull requests. A passing unit-test workflow does not replace a live browser test or verify that Streamlit Community Cloud has deployed successfully.

## Live deployment

The public application is hosted on Streamlit Community Cloud:

**https://studperf-ai-student-performance.streamlit.app/**

The deployment is connected to this GitHub repository, using the `main` branch and `app.py` as the entry point. Streamlit Community Cloud rebuilds the application when changes are pushed to the connected branch. Dependency changes may trigger a fresh package installation.

### Deployment configuration

- Hosting: Streamlit Community Cloud
- Repository: `Mirza-9037/studperf-ai-student-performance`
- Branch: `main`
- Main file: `app.py`
- Python: `3.12`
- Dependencies: `requirements.txt`

To manage or redeploy the app, open https://share.streamlit.io, sign in with the GitHub account connected to this repository, and select the existing StudPerf Intelligence deployment.

Keep `models/`, `Dataset/` and `model_results/` in the repository. Linux deployment paths are case-sensitive.

## Notes and safety

- The Streamlit app reads saved datasets, models and result files; it does not train models or overwrite project artifacts.
- The `src/` scripts are the training and analysis pipeline. Running them may regenerate or overwrite saved outputs.
- Joblib model files can execute code when loaded. Only load trusted model files from this repository.
- The project demonstrates educational ML analysis. It should not be used to make high-stakes decisions about students.
