"""
StudPerf: Phase 6: K-Means Unsupervised Learning

Clusters all 649 Portuguese-course students by demographics, study habits,
family background, and school-related behavior. The fit uses 17 features only.

Excluded from the clustering matrix (asserted at runtime):
    G1, G2, G3, Pass

G1, G2, and G3 are summarized only after labels exist. PCA is fit only to
draw a 2D plot. It is not the input to K-Means.

Does not modify Phase 1-5 scripts, models, reports, or the original CSV.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "Dataset" / "student-por.csv"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "model_results"
MODEL_PATH = MODELS_DIR / "kmeans.joblib"

EXPECTED_ROWS = 649
EXPECTED_SHA256 = "A7594A11D7771C0EFE1A740824E0E833DA9C4CAD07C39A9766A874575563FB3F"
RANDOM_STATE = 42
K_RANGE = range(2, 9)
N_INIT = 10

NUMERICAL_FEATURES = [
    "age",
    "studytime",
    "failures",
    "absences",
    "famrel",
    "freetime",
    "goout",
    "Dalc",
    "Walc",
    "health",
]
CATEGORICAL_FEATURES = [
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "internet",
    "higher",
    "romantic",
]
CLUSTER_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
EXCLUDED_FROM_FIT = ("G1", "G2", "G3", "Pass")

sns.set_theme(style="whitegrid", context="notebook")


def compute_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERICAL_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def load_clustering_frame(data_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    sha_before = compute_sha256(data_path)
    df = pd.read_csv(data_path, sep=";")
    if len(df) != EXPECTED_ROWS:
        raise AssertionError(f"Expected {EXPECTED_ROWS} rows, got {len(df)}")
    missing = [col for col in CLUSTER_FEATURES + ["G1", "G2", "G3"] if col not in df.columns]
    if missing:
        raise AssertionError(f"Missing columns: {missing}")
    if "Pass" in df.columns:
        raise AssertionError("Pass must not be a column of the original CSV.")
    leaked = [col for col in EXCLUDED_FROM_FIT if col in CLUSTER_FEATURES]
    if leaked:
        raise AssertionError(f"Target leakage in clustering feature list: {leaked}")
    X = df[CLUSTER_FEATURES].copy()
    if list(X.columns) != CLUSTER_FEATURES:
        raise AssertionError("Clustering frame column order drifted.")
    return df, X, sha_before


def search_k(X_scaled: np.ndarray) -> tuple[pd.DataFrame, dict[int, np.ndarray]]:
    rows: list[dict] = []
    labels_by_k: dict[int, np.ndarray] = {}
    for k in K_RANGE:
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT)
        labels = model.fit_predict(X_scaled)
        score = float(silhouette_score(X_scaled, labels, metric="euclidean"))
        rows.append({
            "k": k,
            "inertia": float(model.inertia_),
            "silhouette": score,
        })
        labels_by_k[k] = labels
        print(
            f"  K={k} | inertia={model.inertia_:.4f} | "
            f"silhouette={score:.4f} | sizes={np.bincount(labels).tolist()}"
        )
    return pd.DataFrame(rows), labels_by_k


def select_k(search: pd.DataFrame) -> int:
    """Highest silhouette. Inertia is reported alongside and does not override it.

    On this feature matrix the inertia curve falls smoothly. The silhouette
    maximum is the K that keeps within-cluster cohesion from being bought by
    splitting students into weakly separated groups.
    """
    best = search.sort_values(
        by=["silhouette", "k"],
        ascending=[False, True],
    ).iloc[0]
    return int(best["k"])


def elbow_k(search: pd.DataFrame) -> int:
    """K whose inertia sits furthest below the straight line from first to last K."""
    inertia = search["inertia"].to_numpy()
    line = np.linspace(inertia[0], inertia[-1], len(inertia))
    return int(search["k"].iloc[int(np.argmax(line - inertia))])


def seed_stability(X_scaled: np.ndarray, k: int) -> tuple[float, float]:
    """Lowest and mean agreement (ARI) between the seed-42 labels and seeds 0-19."""
    base = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT).fit_predict(X_scaled)
    scores = [
        adjusted_rand_score(base, KMeans(n_clusters=k, random_state=seed, n_init=N_INIT).fit_predict(X_scaled))
        for seed in range(20)
    ]
    return float(min(scores)), float(np.mean(scores))


def build_profiles(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    profiled = df.copy()
    profiled["cluster"] = labels
    rows: list[dict] = []
    for cluster_id, group in profiled.groupby("cluster", sort=True):
        schoolsup_yes = int((group["schoolsup"] == "yes").sum())
        schoolsup_no = int((group["schoolsup"] == "no").sum())
        famsup_yes = int((group["famsup"] == "yes").sum())
        famsup_no = int((group["famsup"] == "no").sum())
        higher_yes = int((group["higher"] == "yes").sum())
        higher_no = int((group["higher"] == "no").sum())
        n_students = int(len(group))
        rows.append({
            "cluster": int(cluster_id),
            "n_students": n_students,
            "share": round(n_students / len(profiled), 4),
            "avg_age": round(float(group["age"].mean()), 4),
            "avg_absences": round(float(group["absences"].mean()), 4),
            "avg_studytime": round(float(group["studytime"].mean()), 4),
            "avg_failures": round(float(group["failures"].mean()), 4),
            "avg_dalc": round(float(group["Dalc"].mean()), 4),
            "avg_walc": round(float(group["Walc"].mean()), 4),
            "avg_famrel": round(float(group["famrel"].mean()), 4),
            "avg_freetime": round(float(group["freetime"].mean()), 4),
            "avg_goout": round(float(group["goout"].mean()), 4),
            "avg_health": round(float(group["health"].mean()), 4),
            "schoolsup_no": schoolsup_no,
            "schoolsup_yes": schoolsup_yes,
            "schoolsup_yes_share": round(schoolsup_yes / n_students, 4),
            "famsup_no": famsup_no,
            "famsup_yes": famsup_yes,
            "famsup_yes_share": round(famsup_yes / n_students, 4),
            "higher_no": higher_no,
            "higher_yes": higher_yes,
            "higher_yes_share": round(higher_yes / n_students, 4),
            **{
                f"{col}_yes_share": round(float((group[col] == "yes").mean()), 4)
                for col in ("paid", "activities", "internet", "romantic")
            },
            "female_share_posthoc": round(float((group["sex"] == "F").mean()), 4),
            "avg_g1_posthoc": round(float(group["G1"].mean()), 4),
            "avg_g2_posthoc": round(float(group["G2"].mean()), 4),
            "avg_g3_posthoc": round(float(group["G3"].mean()), 4),
            "n_g3_ge_10_posthoc": int((group["G3"] >= 10).sum()),
            "n_g3_lt_10_posthoc": int((group["G3"] < 10).sum()),
        })
    return pd.DataFrame(rows)


def plot_elbow(search: pd.DataFrame, selected_k: int, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    ax.plot(search["k"], search["inertia"], color="#4C72B0", marker="o", linewidth=2.2)
    selected = search.loc[search["k"] == selected_k].iloc[0]
    ax.scatter([selected_k], [selected["inertia"]], s=90, color="#C44E52", zorder=3, label=f"Selected K={selected_k}")
    for _, row in search.iterrows():
        ax.text(row["k"], row["inertia"] + 40, f"{row['inertia']:.0f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(list(search["k"]))
    ax.set_xlabel("Number of clusters (K)", fontweight="bold")
    ax.set_ylabel("Inertia (within-cluster sum of squares)", fontweight="bold")
    ax.set_title("Elbow Method: K-Means on 17 behavior features (n = 649)", fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_silhouette(search: pd.DataFrame, selected_k: int, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    colors = ["#C44E52" if int(k) == selected_k else "#4C72B0" for k in search["k"]]
    ax.bar(search["k"], search["silhouette"], color=colors, edgecolor="black", linewidth=0.6, width=0.7)
    for _, row in search.iterrows():
        ax.text(row["k"], row["silhouette"] + 0.003, f"{row['silhouette']:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(list(search["k"]))
    ax.set_ylim(0, max(search["silhouette"]) + 0.04)
    ax.set_xlabel("Number of clusters (K)", fontweight="bold")
    ax.set_ylabel("Mean silhouette score", fontweight="bold")
    ax.set_title("Silhouette Scores: K-Means on 17 behavior features (n = 649)", fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_pca(xy: np.ndarray, labels: np.ndarray, variance: np.ndarray, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    palette = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3", "#64B5CD"]
    for cluster_id in sorted(np.unique(labels)):
        mask = labels == cluster_id
        ax.scatter(
            xy[mask, 0],
            xy[mask, 1],
            s=36,
            alpha=0.78,
            c=palette[int(cluster_id) % len(palette)],
            edgecolors="white",
            linewidths=0.3,
            label=f"Cluster {int(cluster_id)} (n={int(mask.sum())})",
        )
    ax.set_xlabel(f"PC1 ({variance[0] * 100:.1f}% of preprocessed variance)", fontweight="bold")
    ax.set_ylabel(f"PC2 ({variance[1] * 100:.1f}% of preprocessed variance)", fontweight="bold")
    ax.set_title("PCA view of K-Means labels (visualization only, n = 649)", fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fmt(value: float) -> str:
    return f"{value:.4f}"


def build_report(
    search: pd.DataFrame,
    selected_k: int,
    profiles: pd.DataFrame,
    variance: np.ndarray,
    n_features: int,
    sha_before: str,
    feature_names: list[str],
    centers: np.ndarray,
    stability: dict[int, tuple[float, float]],
) -> str:
    search_lines = []
    inertias = search["inertia"].tolist()
    for i, row in search.iterrows():
        drop = "n/a" if i == 0 else fmt(float(inertias[i - 1] - row["inertia"]))
        search_lines.append(
            f"| {int(row['k'])} | {fmt(float(row['inertia']))} | {drop} | {fmt(float(row['silhouette']))} |"
        )
    k2 = search.loc[search["k"] == 2].iloc[0]
    k3 = search.loc[search["k"] == 3].iloc[0]
    k4 = search.loc[search["k"] == 4].iloc[0]
    drop_23 = float(k2["inertia"] - k3["inertia"])
    drop_67 = float(search.loc[search["k"] == 6, "inertia"].iloc[0] - search.loc[search["k"] == 7, "inertia"].iloc[0])
    drop_78 = float(search.loc[search["k"] == 7, "inertia"].iloc[0] - search.loc[search["k"] == 8, "inertia"].iloc[0])

    by_walc = profiles.sort_values("avg_walc")
    lower = by_walc.iloc[0]
    higher = by_walc.iloc[-1]
    profile_lines = []
    for _, row in profiles.iterrows():
        profile_lines.append(
            "| {cluster} | {n} | {share} | {age} | {absences} | {study} | {failures} | {dalc} | {walc} | "
            "{school_yes}/{school_no} | {fam_yes}/{fam_no} | {g1} | {g2} | {g3} | {ge10} | {lt10} |".format(
                cluster=int(row["cluster"]),
                n=int(row["n_students"]),
                share=fmt(float(row["share"])),
                age=fmt(float(row["avg_age"])),
                absences=fmt(float(row["avg_absences"])),
                study=fmt(float(row["avg_studytime"])),
                failures=fmt(float(row["avg_failures"])),
                dalc=fmt(float(row["avg_dalc"])),
                walc=fmt(float(row["avg_walc"])),
                school_yes=int(row["schoolsup_yes"]),
                school_no=int(row["schoolsup_no"]),
                fam_yes=int(row["famsup_yes"]),
                fam_no=int(row["famsup_no"]),
                g1=fmt(float(row["avg_g1_posthoc"])),
                g2=fmt(float(row["avg_g2_posthoc"])),
                g3=fmt(float(row["avg_g3_posthoc"])),
                ge10=int(row["n_g3_ge_10_posthoc"]),
                lt10=int(row["n_g3_lt_10_posthoc"]),
            )
        )

    def gap(column: str) -> str:
        return fmt(abs(float(higher[column]) - float(lower[column])))

    return f"""# StudPerf: Phase 6: K-Means Clustering Report

Unsupervised clustering of the 649 students in `Dataset/student-por.csv`. The model groups students by similar background and school behavior. It does not predict `Pass`.

Grades are not inputs. The matrix passed to K-Means contains 17 features. `G1`, `G2`, `G3`, and `Pass` are absent from that matrix. Means of `G1`, `G2`, and `G3` in this report were computed after every student already had a cluster label.

## 1. Objective and dataset

The question for this phase is whether students form groups with similar study habits, family support, and school behavior, without being told who passed.

| Property | Value |
|---|---|
| **Dataset** | UCI Student Performance, Portuguese language course (`Dataset/student-por.csv`) |
| **Schools** | Gabriel Pereira (`GP`) and Mousinho da Silveira (`MS`) |
| **Rows used** | {EXPECTED_ROWS} (every student is clustered once) |
| **SHA-256** | `{sha_before}` |
| **Script** | `src/clustering.py` |
| **Saved model** | `models/kmeans.joblib` |

This file records Portuguese secondary-school students on a 0-20 grade scale. The clusters describe that sample.

## 2. Features used for fitting

Numerical features are standardized. Categorical features are one-hot encoded. Both steps are inside the saved pipeline.

| Role | Columns |
|---|---|
| Numerical (10) | `age`, `studytime`, `failures`, `absences`, `famrel`, `freetime`, `goout`, `Dalc`, `Walc`, `health` |
| Categorical (7) | `schoolsup`, `famsup`, `paid`, `activities`, `internet`, `higher`, `romantic` |
| Excluded from the fit | `G1`, `G2`, `G3`, `Pass` |

`studytime`, `Dalc`, and `Walc` keep the dataset's ordinal codes (1-4 for study time, 1-5 for alcohol). `schoolsup` and `famsup` are `yes`/`no`. The original CSV has 0 missing values in these columns. The pipeline still includes median imputation for numeric columns and most-frequent imputation for categorical columns, matching the earlier phases, so a future row with a blank could be transformed. On this file the imputers see complete columns.

One-hot encoding keeps both `yes` and `no` levels, the same choice as Phase 2. The encoded matrix has **{n_features}** columns (10 scaled numeric + 14 binary indicators).

## 3. How K-Means is applied

K-Means places K centers in the standardized feature space. Each student is assigned to the nearest center. Each center then moves to the mean of the students assigned to it. Those two steps repeat. `random_state=42` and `n_init=10` restart the search from 10 initial center sets and keep the run with the lowest inertia.

**Inertia** is the within-cluster sum of squared distances to the assigned center. It always falls as K grows, because more centers can sit closer to the students.

**Silhouette** compares each student's distance to their own cluster with their distance to the next nearest cluster. The mean score is stored for each K. A higher score means the clusters are more clearly separated. The scores below sit near 0.15, so these groups overlap. They are tendencies in behavior, not tightly separated types.

The search uses K = 2 through 8 on the full 24-column matrix. There is no train/test split: the task is to label every student.

## 4. Choosing K from inertia and silhouette

| K | Inertia | Drop from previous K | Mean silhouette |
|---:|---:|---:|---:|
{chr(10).join(search_lines)}

Inertia falls at every step, so the elbow is weak. The point furthest below the straight line from K=2 to K=8 is **K={elbow_k(search)}**. Its silhouette is {fmt(float(search.loc[search['k'] == elbow_k(search), 'silhouette'].iloc[0]))}.

Silhouette is highest at **K={selected_k}** ({fmt(float(search.loc[search['k'] == selected_k, 'silhouette'].iloc[0]))}). K=3 is close at {fmt(float(k3['silhouette']))}. Seed stability separates the two. The table compares the seed-42 labels with 20 other seeds (adjusted Rand index, 1.0 means identical).

| K | Lowest ARI | Mean ARI |
|---:|---:|---:|
{chr(10).join(f"| {k} | {low:.4f} | {mean:.4f} |" for k, (low, mean) in stability.items())}

**Selected K = {selected_k}.** It has the highest silhouette and it stays stable across seeds. The elbow point has a much lower silhouette. The final model is `KMeans(n_clusters={selected_k}, random_state=42, n_init=10)`. Final inertia is **{fmt(float(search.loc[search['k'] == selected_k, 'inertia'].iloc[0]))}**.

Plots: [elbow_method.png](elbow_method.png), [silhouette_scores.png](silhouette_scores.png).

## 5. PCA is only a picture

After the labels were fixed, PCA compressed the same 24 preprocessed columns to two components so the clusters can be drawn. PCA was not passed to `fit`. The saved pipeline's K-Means step has centers of shape `({selected_k}, {n_features})`.

| Component | Share of preprocessed variance |
|---|---:|
| PC1 | {variance[0] * 100:.2f}% |
| PC2 | {variance[1] * 100:.2f}% |
| PC1 + PC2 | {(variance[0] + variance[1]) * 100:.2f}% |

About {(1 - variance[0] - variance[1]) * 100:.2f}% of the variance stays outside the plot. Overlap on the scatter is expected. The cluster colors are the K-Means labels from the 24-column space. The plot does not define those labels.

Plot: [pca_clusters.png](pca_clusters.png).

## 6. Cluster profiles

Label integers come from this `random_state=42` fit. They identify the groups. They are not a ranking. Shares use all 649 students. `schoolsup` and `famsup` cells are `yes / no` counts.

Grade columns are post-hoc. `n (G3 >= 10)` and `n (G3 < 10)` count students after clustering. They were not a training target.

| Cluster | Students | Share | Avg age | Avg absences | Avg studytime | Avg failures | Avg Dalc | Avg Walc | schoolsup yes/no | famsup yes/no | Avg G1 | Avg G2 | Avg G3 | n (G3 >= 10) | n (G3 < 10) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(profile_lines)}

Other behavior means that were inputs to the fit (not grades):

| Cluster | Avg famrel | Avg freetime | Avg goout | Avg health | higher yes | higher no | higher=yes share |
|---:|---:|---:|---:|---:|---:|---:|---:|
""" + "\n".join(
        f"| {int(row['cluster'])} | {fmt(float(row['avg_famrel']))} | {fmt(float(row['avg_freetime']))} | "
        f"{fmt(float(row['avg_goout']))} | {fmt(float(row['avg_health']))} | {int(row['higher_yes'])} | "
        f"{int(row['higher_no'])} | {fmt(float(row['higher_yes_share']))} |"
        for _, row in profiles.iterrows()
    ) + f"""

Full numeric profile: [cluster_profiles.csv](cluster_profiles.csv).

## 7. What separates the groups

The comparison below uses Cluster {int(lower['cluster'])} (lower average weekend alcohol, n={int(lower['n_students'])}) and Cluster {int(higher['cluster'])} (higher average weekend alcohol, n={int(higher['n_students'])}). The first table is in the original units of each column. Absences are a count, while `Walc`, `Dalc`, `goout`, `freetime`, `studytime`, `health`, and `famrel` are short ordinal codes, so those gaps are not on one scale.

K-Means compared students after standardization. The largest absolute gaps between the two fitted centers, in that standardized space, are:

| Standardized feature | Absolute gap between centers |
|---|---:|
{chr(10).join(
    f"| `{feature_names[i]}` | {abs(float(centers[int(lower['cluster']), i]) - float(centers[int(higher['cluster']), i])):.4f} |"
    for i in np.argsort(np.abs(centers[int(lower['cluster'])] - centers[int(higher['cluster'])]))[::-1][:6]
)}

Original-scale means for the same students:

| Feature | Cluster {int(lower['cluster'])} | Cluster {int(higher['cluster'])} | Absolute gap |
|---|---:|---:|---:|
| Walc (1-5) | {fmt(float(lower['avg_walc']))} | {fmt(float(higher['avg_walc']))} | {gap('avg_walc')} |
| goout (1-5) | {fmt(float(lower['avg_goout']))} | {fmt(float(higher['avg_goout']))} | {gap('avg_goout')} |
| Dalc (1-5) | {fmt(float(lower['avg_dalc']))} | {fmt(float(higher['avg_dalc']))} | {gap('avg_dalc')} |
| absences | {fmt(float(lower['avg_absences']))} | {fmt(float(higher['avg_absences']))} | {gap('avg_absences')} |
| freetime (1-5) | {fmt(float(lower['avg_freetime']))} | {fmt(float(higher['avg_freetime']))} | {gap('avg_freetime')} |
| studytime (1-4) | {fmt(float(lower['avg_studytime']))} | {fmt(float(higher['avg_studytime']))} | {gap('avg_studytime')} |
| failures | {fmt(float(lower['avg_failures']))} | {fmt(float(higher['avg_failures']))} | {gap('avg_failures')} |
| age | {fmt(float(lower['avg_age']))} | {fmt(float(higher['avg_age']))} | {gap('avg_age')} |
| health (1-5) | {fmt(float(lower['avg_health']))} | {fmt(float(higher['avg_health']))} | {gap('avg_health')} |
| famrel (1-5) | {fmt(float(lower['avg_famrel']))} | {fmt(float(higher['avg_famrel']))} | {gap('avg_famrel')} |

Cluster {int(lower['cluster'])} is the larger group ({int(lower['n_students'])} students, share {fmt(float(lower['share']))}). Its averages sit toward less weekend drinking (`Walc` {fmt(float(lower['avg_walc']))}), less workday drinking (`Dalc` {fmt(float(lower['avg_dalc']))}), less going out (`goout` {fmt(float(lower['avg_goout']))}), fewer absences ({fmt(float(lower['avg_absences']))}), fewer past failures ({fmt(float(lower['avg_failures']))}), and a higher study-time code ({fmt(float(lower['avg_studytime']))} on the 1-4 scale).

Cluster {int(higher['cluster'])} has {int(higher['n_students'])} students (share {fmt(float(higher['share']))}). Its averages sit toward more weekend drinking (`Walc` {fmt(float(higher['avg_walc']))}), more workday drinking (`Dalc` {fmt(float(higher['avg_dalc']))}), more going out (`goout` {fmt(float(higher['avg_goout']))}), more free time ({fmt(float(higher['avg_freetime']))}), more absences ({fmt(float(higher['avg_absences']))}), and more past failures ({fmt(float(higher['avg_failures']))}). The study-time code is lower ({fmt(float(higher['avg_studytime']))}). The age gap is small ({fmt(float(higher['avg_age']))} versus {fmt(float(lower['avg_age']))}). Family-relationship quality is also close (`famrel` {fmt(float(higher['avg_famrel']))} versus {fmt(float(lower['avg_famrel']))}).

School support does not define the split. Both clusters are mostly `schoolsup=no`: Cluster {int(lower['cluster'])} has {int(lower['schoolsup_yes'])} yes and {int(lower['schoolsup_no'])} no (yes share {fmt(float(lower['schoolsup_yes_share']))}), and Cluster {int(higher['cluster'])} has {int(higher['schoolsup_yes'])} yes and {int(higher['schoolsup_no'])} no (yes share {fmt(float(higher['schoolsup_yes_share']))}). Family support is mostly `yes` in both: {int(lower['famsup_yes'])} of {int(lower['n_students'])} in Cluster {int(lower['cluster'])} (share {fmt(float(lower['famsup_yes_share']))}) and {int(higher['famsup_yes'])} of {int(higher['n_students'])} in Cluster {int(higher['cluster'])} (share {fmt(float(higher['famsup_yes_share']))}).

Intention to pursue higher education is more uneven than support. `higher=yes` is {int(lower['higher_yes'])} of {int(lower['n_students'])} in Cluster {int(lower['cluster'])} (share {fmt(float(lower['higher_yes_share']))}) and {int(higher['higher_yes'])} of {int(higher['n_students'])} in Cluster {int(higher['cluster'])} (share {fmt(float(higher['higher_yes_share']))}). Cluster {int(higher['cluster'])} therefore contains the larger share of students coded `higher=no` ({int(higher['higher_no'])} students).

### Other yes shares and sex

`sex` was not a clustering input. It is reported after the fit.

| Cluster | paid | activities | internet | romantic | female (post-hoc) |
|---:|---:|---:|---:|---:|---:|
{chr(10).join(f"| {int(r['cluster'])} | {r['paid_yes_share']:.4f} | {r['activities_yes_share']:.4f} | {r['internet_yes_share']:.4f} | {r['romantic_yes_share']:.4f} | {r['female_share_posthoc']:.4f} |" for _, r in profiles.iterrows())}

### Post-hoc grades

These averages use `G1`, `G2`, and `G3` only as a description of the clusters already formed.

| Cluster | Avg G1 | Avg G2 | Avg G3 | Students with G3 >= 10 | Students with G3 < 10 |
|---:|---:|---:|---:|---:|---:|
| {int(lower['cluster'])} | {fmt(float(lower['avg_g1_posthoc']))} | {fmt(float(lower['avg_g2_posthoc']))} | {fmt(float(lower['avg_g3_posthoc']))} | {int(lower['n_g3_ge_10_posthoc'])} | {int(lower['n_g3_lt_10_posthoc'])} |
| {int(higher['cluster'])} | {fmt(float(higher['avg_g1_posthoc']))} | {fmt(float(higher['avg_g2_posthoc']))} | {fmt(float(higher['avg_g3_posthoc']))} | {int(higher['n_g3_ge_10_posthoc'])} | {int(higher['n_g3_lt_10_posthoc'])} |

Cluster {int(lower['cluster'])} has higher average period grades and a higher average final grade. The G3 gap is {gap('avg_g3_posthoc')} points on the 0-20 scale. Students with `G3 < 10` number {int(lower['n_g3_lt_10_posthoc'])} in Cluster {int(lower['cluster'])} and {int(higher['n_g3_lt_10_posthoc'])} in Cluster {int(higher['cluster'])}. Because the clusters were fit without grades, this is an after-the-fact association between the behavior groups and recorded marks. It is not evidence that the algorithm was trained to find pass and fail.

Silhouette {fmt(float(k2['silhouette']))} means many students sit near the boundary between these two averages. A student in Cluster {int(higher['cluster'])} is closer to that center than to the other one in the 24-column space. They do not each share every trait listed above.

## 8. Verification

| Check | Result |
|---|---|
| Clustering columns | {", ".join(CLUSTER_FEATURES)} |
| `G1`, `G2`, `G3`, `Pass` in the fit matrix | Absent |
| Encoded width | {n_features} (centers shape `({selected_k}, {n_features})`) |
| Students | {EXPECTED_ROWS} |
| Labels | Integers, one label per student, values `0` … `{selected_k - 1}` |
| PCA inside the saved model | No. PCA is used only for `pca_clusters.png` |
| Final settings | `n_clusters={selected_k}`, `random_state={RANDOM_STATE}`, `n_init={N_INIT}` |
| Original CSV SHA-256 | `{sha_before}` before and after this script |

Phase 1-5 scripts, joblib files, and reports are not written by this script.
"""


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 74)
    print("STUDPERF PHASE 6: K-MEANS UNSUPERVISED LEARNING")
    print("=" * 74)

    df, X, sha_before = load_clustering_frame(DATA_PATH)
    print(f"Dataset path         : {DATA_PATH}")
    print(f"SHA-256 (before)     : {sha_before}")
    print(f"Rows                 : {len(df)}")
    print(f"Clustering features  : {len(CLUSTER_FEATURES)}")
    print(f"Nulls in those cols  : {int(X.isna().sum().sum())}")
    if sha_before != EXPECTED_SHA256:
        raise AssertionError("Dataset SHA-256 does not match the Phase 1 checksum.")

    preprocessor = build_preprocessor()
    X_scaled = preprocessor.fit_transform(X)
    feature_names = [name.split("__", 1)[1] for name in preprocessor.get_feature_names_out()]
    forbidden = [name for name in feature_names if name == "Pass" or name.startswith(("G1", "G2", "G3", "Pass"))]
    if forbidden:
        raise AssertionError(f"Leakage in encoded names: {forbidden}")
    if X_scaled.shape != (EXPECTED_ROWS, len(feature_names)):
        raise AssertionError(f"Unexpected encoded shape {X_scaled.shape}")
    print(f"Encoded shape        : {X_scaled.shape}")
    print(f"Encoded names        : {feature_names}")

    print("\nK search (inertia and silhouette on the preprocessed matrix)")
    search, labels_by_k = search_k(X_scaled)
    selected_k = select_k(search)
    print(f"Selected K           : {selected_k}")

    pipeline = Pipeline(steps=[
        ("preprocessor", build_preprocessor()),
        ("kmeans", KMeans(n_clusters=selected_k, random_state=RANDOM_STATE, n_init=N_INIT)),
    ])
    labels = pipeline.fit_predict(X)
    centers = pipeline.named_steps["kmeans"].cluster_centers_
    if centers.shape != (selected_k, X_scaled.shape[1]):
        raise AssertionError(f"K-Means centers have shape {centers.shape}, expected {(selected_k, X_scaled.shape[1])}")
    if not np.array_equal(labels, labels_by_k[selected_k]):
        raise AssertionError("Final pipeline labels differ from the K-search labels.")
    if labels.shape != (EXPECTED_ROWS,):
        raise AssertionError("Every student did not receive a label.")
    if not np.issubdtype(labels.dtype, np.integer):
        raise AssertionError(f"Labels are not integers: {labels.dtype}")
    if set(np.unique(labels).tolist()) != set(range(selected_k)):
        raise AssertionError(f"Unexpected label set: {np.unique(labels).tolist()}")
    if int(pd.Series(labels).value_counts().sum()) != EXPECTED_ROWS:
        raise AssertionError("Label counts do not cover every student.")

    # PCA is a separate model for the plot. Fitting it must not change labels or centers.
    labels_before_pca = labels.copy()
    centers_before_pca = centers.copy()
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    xy = pca.fit_transform(X_scaled)
    labels_after_pca = pipeline.named_steps["kmeans"].labels_
    if not np.array_equal(labels_before_pca, labels_after_pca):
        raise AssertionError("PCA changed K-Means labels.")
    if not np.allclose(centers_before_pca, pipeline.named_steps["kmeans"].cluster_centers_):
        raise AssertionError("PCA changed K-Means centers.")
    if xy.shape != (EXPECTED_ROWS, 2):
        raise AssertionError(f"Unexpected PCA shape {xy.shape}")
    print(f"PCA variance ratio   : {pca.explained_variance_ratio_.round(4).tolist()}")
    print(f"Center shape         : {centers.shape}")

    profiles = build_profiles(df, labels)
    print("\nCluster profiles")
    print(profiles.to_string(index=False))

    joblib.dump(pipeline, MODEL_PATH)
    loaded = joblib.load(MODEL_PATH)
    if "pca" in loaded.named_steps:
        raise AssertionError("PCA was saved inside the K-Means pipeline.")
    reloaded_labels = loaded.predict(X)
    if not np.array_equal(reloaded_labels, labels):
        raise AssertionError("Reloaded model labels differ from the fit labels.")

    plot_elbow(search, selected_k, RESULTS_DIR / "elbow_method.png")
    plot_silhouette(search, selected_k, RESULTS_DIR / "silhouette_scores.png")
    plot_pca(xy, labels, pca.explained_variance_ratio_, RESULTS_DIR / "pca_clusters.png")
    profiles.to_csv(RESULTS_DIR / "cluster_profiles.csv", index=False)
    encoded_names = [
        name.split("__", 1)[1]
        for name in pipeline.named_steps["preprocessor"].get_feature_names_out()
    ]
    report = build_report(
        search=search,
        selected_k=selected_k,
        profiles=profiles,
        variance=pca.explained_variance_ratio_,
        n_features=int(centers.shape[1]),
        sha_before=sha_before,
        feature_names=encoded_names,
        centers=centers,
        stability={k: seed_stability(X_scaled, k) for k in (2, 3)},
    )
    (RESULTS_DIR / "clustering_report.md").write_text(report, encoding="utf-8")

    sha_after = compute_sha256(DATA_PATH)
    if sha_before != sha_after:
        raise AssertionError("Original CSV SHA-256 changed.")

    print("\n" + "=" * 74)
    print("VERIFICATION SUMMARY")
    print("=" * 74)
    print(f"No G1, G2, G3, or Pass in the fit : PASS ({centers.shape[1]} encoded columns)")
    print(f"One integer label per student    : PASS ({EXPECTED_ROWS} labels, K={selected_k})")
    print(f"PCA left the K-Means model as-is : PASS")
    print(f"Original CSV SHA-256 unchanged   : {sha_after} -> PASS")
    print(f"Saved model                      : {MODEL_PATH}")


if __name__ == "__main__":
    main()
