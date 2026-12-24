"""
StudPerf — Phase 1: Exploratory Data Analysis (EDA)

Loads the official UCI Student Performance Dataset (Portuguese language course:
Dataset/student-por.csv), performs statistical and categorical analysis, defines
the derived binary target variable (Pass = 1 if G3 >= 10 else 0) in memory
without modifying the original CSV, and saves six visualizations in EDA_Reports/.

No machine learning models are trained in this module.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for reliable file output
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "Dataset" / "student-por.csv"
REPORT_DIR = PROJECT_ROOT / "EDA_Reports"

EXPECTED_ROWS = 649
EXPECTED_COLS = 33
PASS_THRESHOLD = 10

STUDYTIME_LABELS = {
    1: "1: <2 hrs",
    2: "2: 2-5 hrs",
    3: "3: 5-10 hrs",
    4: "4: >10 hrs",
}

sns.set_theme(style="whitegrid", context="notebook")


def compute_sha256(file_path: Path) -> str:
    """Return the uppercase SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def load_and_verify_data(data_path: Path) -> tuple[pd.DataFrame, str]:
    """Load student-por.csv with sep=';' and verify shape and integrity."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {data_path}")

    sha_before = compute_sha256(data_path)
    df = pd.read_csv(data_path, sep=";")

    assert len(df) == EXPECTED_ROWS, f"Expected {EXPECTED_ROWS} rows, got {len(df)}"
    assert df.shape[1] == EXPECTED_COLS, f"Expected {EXPECTED_COLS} cols, got {df.shape[1]}"
    assert int(df.isnull().sum().sum()) == 0, "Unexpected missing values found"
    assert int(df.duplicated().sum()) == 0, "Unexpected duplicate rows found"

    return df, sha_before


def create_target(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Create derived binary target column in memory:
        Pass = 1 if G3 >= 10
        Pass = 0 if G3 < 10

    Returns a copy with 'Pass' attached and the list of input feature names
    strictly excluding 'G3' and 'Pass'.
    """
    df_eda = df.copy()
    df_eda["Pass"] = (df_eda["G3"] >= PASS_THRESHOLD).astype(int)

    # Verify target calculation correctness
    assert ((df_eda["Pass"] == 1) == (df_eda["G3"] >= PASS_THRESHOLD)).all()
    assert ((df_eda["Pass"] == 0) == (df_eda["G3"] < PASS_THRESHOLD)).all()

    input_features = [col for col in df_eda.columns if col not in ("G3", "Pass")]
    assert "G3" not in input_features, "Target leakage: G3 must not be in input features"
    assert "Pass" not in input_features, "Target leakage: Pass must not be in input features"

    return df_eda, input_features


def print_overview(df: pd.DataFrame, input_features: list[str], sha256: str) -> None:
    print("=" * 72)
    print("STUDPERF PHASE 1: EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 72)
    print(f"Dataset path     : {DATA_PATH}")
    print(f"SHA-256 (initial): {sha256}")
    print(f"Dataset shape    : {df.shape} ({len(df)} records, {df.shape[1] - 1} original cols + Pass)")
    print(f"Missing values   : {int(df.drop(columns=['Pass']).isnull().sum().sum())}")
    print(f"Duplicate rows   : {int(df.drop(columns=['Pass']).duplicated().sum())}")
    print(f"Input features   : {len(input_features)} (G3 and Pass excluded)")

    print("\n--- Column Information (Original 33 Columns) ---")
    orig_df = df.drop(columns=["Pass"])
    info_df = pd.DataFrame({
        "dtype": orig_df.dtypes.astype(str),
        "non_null": orig_df.notnull().sum(),
        "nulls": orig_df.isnull().sum(),
        "n_unique": orig_df.nunique(),
    })
    print(info_df.to_string())


def analyse_grades(df: pd.DataFrame) -> None:
    print("\n" + "=" * 72)
    print("GRADE DISTRIBUTIONS (G1, G2, G3)")
    print("=" * 72)
    rows = []
    for col in ("G1", "G2", "G3"):
        s = df[col]
        rows.append({
            "grade": col,
            "count": int(s.count()),
            "mean": round(float(s.mean()), 4),
            "median": round(float(s.median()), 4),
            "std": round(float(s.std()), 4),
            "min": int(s.min()),
            "Q1": round(float(s.quantile(0.25)), 2),
            "Q3": round(float(s.quantile(0.75)), 2),
            "max": int(s.max()),
            "skew": round(float(s.skew()), 4),
            "zero_count": int((s == 0).sum()),
            "below_10": int((s < 10).sum()),
        })
    print(pd.DataFrame(rows).to_string(index=False))


def analyse_pass_fail(df: pd.DataFrame) -> None:
    print("\n" + "=" * 72)
    print("PASS / FAIL TARGET DISTRIBUTION (Pass = 1 if G3 >= 10 else 0)")
    print("=" * 72)
    counts = df["Pass"].value_counts().sort_index()
    total = len(df)
    for label, count in counts.items():
        name = "Pass (1)" if label == 1 else "Fail (0)"
        pct = count / total * 100
        print(f"  {name}: {count:3d} students ({pct:6.2f}%)")
    pass_count = int(counts.get(1, 0))
    fail_count = int(counts.get(0, 0))
    ratio = pass_count / fail_count if fail_count > 0 else float("inf")
    print(f"  Class imbalance ratio (Pass : Fail) = {ratio:.2f} : 1")


def analyse_studytime_and_absences(df: pd.DataFrame) -> None:
    print("\n" + "=" * 72)
    print("STUDYTIME ANALYSIS")
    print("=" * 72)
    st_summary = (
        df.groupby("studytime")
        .agg(
            count=("G3", "count"),
            pct=("G3", lambda x: round(len(x) / len(df) * 100, 2)),
            mean_G3=("G3", lambda x: round(float(x.mean()), 3)),
            median_G3=("G3", "median"),
            std_G3=("G3", lambda x: round(float(x.std()), 3)),
            pass_rate_pct=("Pass", lambda x: round(float(x.mean() * 100), 2)),
        )
        .reset_index()
    )
    st_summary["label"] = st_summary["studytime"].map(STUDYTIME_LABELS)
    print(st_summary[["studytime", "label", "count", "pct", "mean_G3", "median_G3", "std_G3", "pass_rate_pct"]].to_string(index=False))

    print("\n" + "=" * 72)
    print("ABSENCES ANALYSIS")
    print("=" * 72)
    ab = df["absences"]
    q1, q3 = float(ab.quantile(0.25)), float(ab.quantile(0.75))
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    outlier_count = int((ab > upper_fence).sum())
    print(f"  count={int(ab.count())}, mean={ab.mean():.4f}, median={ab.median():.2f}, std={ab.std():.4f}")
    print(f"  min={int(ab.min())}, Q1={q1:.2f}, Q3={q3:.2f}, max={int(ab.max())}, skew={ab.skew():.4f}")
    print(f"  zero absences: {int((ab == 0).sum())} ({(ab == 0).mean() * 100:.2f}%)")
    print(f"  IQR={iqr:.2f}, upper fence (Q3 + 1.5*IQR)={upper_fence:.2f}, outliers={outlier_count}")

    bins = [-1, 0, 4, 9, 19, 100]
    labels = ["0", "1-4", "5-9", "10-19", "20+"]
    ab_grp = (
        df.assign(absence_bin=pd.cut(ab, bins=bins, labels=labels))
        .groupby("absence_bin", observed=False)
        .agg(
            count=("G3", "count"),
            mean_G3=("G3", lambda x: round(float(x.mean()), 3)),
            pass_rate_pct=("Pass", lambda x: round(float(x.mean() * 100), 2)),
        )
        .reset_index()
    )
    print("\n  Absence Bins vs Final Grade & Pass Rate:")
    print(ab_grp.to_string(index=False))

    print("\n  Absences by Pass/Fail:")
    print(
        df.groupby("Pass")["absences"]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .round(3)
        .to_string()
    )


def analyse_categorical_features(df: pd.DataFrame) -> None:
    print("\n" + "=" * 72)
    print("CATEGORICAL FEATURES ANALYSIS (17 FEATURES)")
    print("=" * 72)
    cat_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
    for col in cat_cols:
        summary = (
            df.groupby(col)
            .agg(
                count=("G3", "count"),
                pct=("G3", lambda x: round(len(x) / len(df) * 100, 1)),
                mean_G3=("G3", lambda x: round(float(x.mean()), 2)),
                pass_rate_pct=("Pass", lambda x: round(float(x.mean() * 100), 1)),
            )
            .sort_values("count", ascending=False)
        )
        print(f"\n[{col}] (unique={len(summary)})")
        print(summary.to_string())


def analyse_correlations(df: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "=" * 72)
    print("NUMERICAL CORRELATIONS (PEARSON)")
    print("=" * 72)
    num_df = df.select_dtypes(include=[np.number])
    corr_matrix = num_df.corr(method="pearson")

    print("\n--- Correlation with G3 (sorted descending) ---")
    print(corr_matrix["G3"].sort_values(ascending=False).round(4).to_string())

    print("\n--- Correlation with Pass (sorted descending) ---")
    print(corr_matrix["Pass"].sort_values(ascending=False).round(4).to_string())

    print("\n--- Key Pairwise Grade Correlations ---")
    print(f"  r(G1, G2) = {corr_matrix.loc['G1', 'G2']:.4f}")
    print(f"  r(G1, G3) = {corr_matrix.loc['G1', 'G3']:.4f}")
    print(f"  r(G2, G3) = {corr_matrix.loc['G2', 'G3']:.4f}")
    return corr_matrix


def plot_grade_distribution(df: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    colors = ["#4C72B0", "#55A868", "#C44E52"]
    titles = ["G1 (First Period Grade)", "G2 (Second Period Grade)", "G3 (Final Grade)"]

    for ax, col, color, title in zip(axes, ("G1", "G2", "G3"), colors, titles):
        sns.histplot(df[col], bins=range(0, 22), kde=True, color=color, ax=ax, alpha=0.7)
        mean_val = float(df[col].mean())
        med_val = float(df[col].median())
        ax.axvline(10, color="black", linestyle="--", linewidth=1.4, label="Pass threshold (10)")
        ax.axvline(mean_val, color="darkorange", linestyle="-", linewidth=1.5, label=f"Mean ({mean_val:.2f})")
        ax.axvline(med_val, color="purple", linestyle=":", linewidth=1.5, label=f"Median ({med_val:.1f})")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Grade (0–20)")
        ax.set_ylabel("Number of Students")
        ax.set_xlim(0, 20)
        ax.legend(fontsize=8)

    fig.suptitle("Grade Distributions: G1, G2, and G3 (n = 649)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "grade_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_pass_fail_distribution(df: pd.DataFrame, out_dir: Path) -> None:
    counts = df["Pass"].value_counts().sort_index()
    fail_cnt = int(counts.get(0, 0))
    pass_cnt = int(counts.get(1, 0))
    labels = ["Fail (G3 < 10)", "Pass (G3 >= 10)"]
    values = [fail_cnt, pass_cnt]
    colors = ["#D9534F", "#5CB85C"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))

    bars = ax1.bar(labels, values, color=colors, edgecolor="black", linewidth=0.7, width=0.55)
    for bar, val in zip(bars, values):
        pct = val / len(df) * 100
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 12,
            f"{val}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    ax1.set_ylim(0, max(values) * 1.18)
    ax1.set_title("Pass vs Fail Counts", fontweight="bold")
    ax1.set_ylabel("Number of Students")

    ax2.pie(
        values,
        labels=labels,
        colors=colors,
        autopct="%1.1f%%",
        startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 2, "width": 0.45},
        textprops={"fontweight": "bold"},
    )
    ax2.set_title("Pass vs Fail Proportion", fontweight="bold")

    fig.suptitle("Derived Target Distribution: Pass / Fail (n = 649)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "pass_fail_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_studytime_analysis(df: pd.DataFrame, out_dir: Path) -> None:
    df_plot = df.copy()
    order = [1, 2, 3, 4]
    tick_labels = [STUDYTIME_LABELS[k] for k in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    sns.boxplot(
        data=df_plot,
        x="studytime",
        y="G3",
        order=order,
        palette="Blues",
        hue="studytime",
        legend=False,
        ax=ax1,
    )
    ax1.axhline(10, color="red", linestyle="--", linewidth=1.2, label="Pass threshold (10)")
    ax1.set_xticks(range(len(order)))
    ax1.set_xticklabels(tick_labels)
    ax1.set_title("Final Grade (G3) by Weekly Study Time", fontweight="bold")
    ax1.set_xlabel("Weekly Study Time")
    ax1.set_ylabel("Final Grade (G3)")
    ax1.legend(loc="lower right", fontsize=9)

    grouped = df_plot.groupby("studytime").agg(
        count=("Pass", "count"),
        pass_rate=("Pass", lambda x: float(x.mean() * 100)),
    ).reindex(order)
    bars = ax2.bar(tick_labels, grouped["pass_rate"], color="#4C72B0", edgecolor="black", linewidth=0.7)
    for bar, rate, cnt in zip(bars, grouped["pass_rate"], grouped["count"]):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            rate + 1.5,
            f"{rate:.1f}%\n(n={cnt})",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax2.set_ylim(0, 108)
    ax2.set_title("Pass Rate (%) by Weekly Study Time", fontweight="bold")
    ax2.set_xlabel("Weekly Study Time")
    ax2.set_ylabel("Pass Rate (%)")

    fig.suptitle("Weekly Study Time Analysis (n = 649)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "studytime_analysis.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_absences_analysis(df: pd.DataFrame, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    sns.histplot(df["absences"], bins=20, kde=True, color="#DD8452", ax=ax1, alpha=0.75)
    mean_ab = float(df["absences"].mean())
    med_ab = float(df["absences"].median())
    ax1.axvline(mean_ab, color="red", linestyle="-", linewidth=1.4, label=f"Mean ({mean_ab:.2f})")
    ax1.axvline(med_ab, color="black", linestyle="--", linewidth=1.4, label=f"Median ({med_ab:.1f})")
    ax1.set_title("Distribution of School Absences", fontweight="bold")
    ax1.set_xlabel("Number of Absences")
    ax1.set_ylabel("Number of Students")
    ax1.legend(fontsize=9)

    df_plot = df.copy()
    df_plot["Outcome"] = df_plot["Pass"].map({0: "Fail (G3 < 10)", 1: "Pass (G3 >= 10)"})
    sns.boxplot(
        data=df_plot,
        x="Outcome",
        y="absences",
        order=["Fail (G3 < 10)", "Pass (G3 >= 10)"],
        palette={"Fail (G3 < 10)": "#D9534F", "Pass (G3 >= 10)": "#5CB85C"},
        hue="Outcome",
        legend=False,
        ax=ax2,
    )
    ax2.set_title("School Absences by Pass / Fail Outcome", fontweight="bold")
    ax2.set_xlabel("Outcome")
    ax2.set_ylabel("Number of Absences")

    fig.suptitle("School Absences Analysis (n = 649)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "absences_analysis.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_heatmap(corr_matrix: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 11))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.4,
        square=True,
        annot_kws={"size": 7.5},
        cbar_kws={"shrink": 0.8, "label": "Pearson Correlation (r)"},
        ax=ax,
    )
    ax.set_title("Pearson Correlation Heatmap (Numerical Features, Grades & Pass)", fontsize=14, fontweight="bold", pad=14)
    fig.tight_layout()
    fig.savefig(out_dir / "correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_grade_relationship(df: pd.DataFrame, out_dir: Path) -> None:
    pairs = [("G1", "G3"), ("G2", "G3"), ("G1", "G2")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    df_plot = df.copy()
    df_plot["Outcome"] = df_plot["Pass"].map({0: "Fail (G3 < 10)", 1: "Pass (G3 >= 10)"})
    palette = {"Fail (G3 < 10)": "#D9534F", "Pass (G3 >= 10)": "#5CB85C"}

    for ax, (x_col, y_col) in zip(axes, pairs):
        sns.scatterplot(
            data=df_plot,
            x=x_col,
            y=y_col,
            hue="Outcome",
            palette=palette,
            alpha=0.65,
            s=40,
            edgecolor="white",
            linewidth=0.3,
            ax=ax,
        )
        # Ordinary least-squares trend line for visual reference only (not an ML model)
        slope, intercept = np.polyfit(df[x_col], df[y_col], 1)
        x_vals = np.array([df[x_col].min(), df[x_col].max()])
        ax.plot(x_vals, slope * x_vals + intercept, color="black", linestyle="--", linewidth=1.2)
        r_val = float(df[x_col].corr(df[y_col]))
        ax.set_title(f"{x_col} vs {y_col} (r = {r_val:.3f})", fontweight="bold")
        ax.set_xlabel(f"{x_col} Grade (0–20)")
        ax.set_ylabel(f"{y_col} Grade (0–20)")
        ax.set_xlim(-0.5, 20.5)
        ax.set_ylim(-0.5, 20.5)
        ax.legend(title="", fontsize=8, loc="upper left")

    fig.suptitle("Relationships Between Period Grades (G1, G2) and Final Grade (G3)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "grade_relationship.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df_raw, sha_before = load_and_verify_data(DATA_PATH)
    df_eda, input_features = create_target(df_raw)

    print_overview(df_eda, input_features, sha_before)
    analyse_grades(df_eda)
    analyse_pass_fail(df_eda)
    analyse_studytime_and_absences(df_eda)
    analyse_categorical_features(df_eda)
    corr_matrix = analyse_correlations(df_eda)

    # Generate all 6 visualizations
    plot_grade_distribution(df_eda, REPORT_DIR)
    plot_pass_fail_distribution(df_eda, REPORT_DIR)
    plot_studytime_analysis(df_eda, REPORT_DIR)
    plot_absences_analysis(df_eda, REPORT_DIR)
    plot_correlation_heatmap(corr_matrix, REPORT_DIR)
    plot_grade_relationship(df_eda, REPORT_DIR)

    # Verify dataset file was never modified
    sha_after = compute_sha256(DATA_PATH)
    assert sha_before == sha_after, "Dataset integrity check failed: SHA-256 changed!"

    expected_plots = [
        "grade_distribution.png",
        "pass_fail_distribution.png",
        "studytime_analysis.png",
        "absences_analysis.png",
        "correlation_heatmap.png",
        "grade_relationship.png",
    ]
    missing_plots = [name for name in expected_plots if not (REPORT_DIR / name).exists()]
    assert not missing_plots, f"Missing visualization(s): {missing_plots}"

    print("\n" + "=" * 72)
    print("VERIFICATION SUMMARY")
    print("=" * 72)
    print(f"Records loaded          : {len(df_raw)} (Expected: {EXPECTED_ROWS}) -> PASS")
    print(f"Original CSV unchanged  : {sha_before == sha_after} (SHA-256: {sha_after}) -> PASS")
    print(f"Pass/Fail target check  : PASS (G3 >= 10 -> 1, G3 < 10 -> 0; G3 excluded from {len(input_features)} features)")
    print(f"Visualizations created  : {len(expected_plots)}/6 in {REPORT_DIR}")
    for name in expected_plots:
        size_kb = (REPORT_DIR / name).stat().st_size / 1024
        print(f"  - {name} ({size_kb:.1f} KB)")
    print("ML models trained       : None (Phase 1 EDA only)")


if __name__ == "__main__":
    main()
