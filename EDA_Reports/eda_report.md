# StudPerf — Phase 1: Exploratory Data Analysis (EDA) Report

## 1. Dataset Overview

| Property | Value |
|---|---|
| **Dataset** | UCI Student Performance Dataset — Portuguese Language Course (`Dataset/student-por.csv`) |
| **UCI ID** | 320 |
| **Delimiter** | Semicolon (`;`) |
| **Records (Rows)** | `649` (verified) |
| **Original Columns** | `33` (`16` `int64`, `17` `str`) |
| **Missing Values** | `0` |
| **Duplicate Rows** | `0` |
| **SHA-256 Checksum** | `A7594A11D7771C0EFE1A740824E0E833DA9C4CAD07C39A9766A874575563FB3F` (unchanged before and after EDA) |
| **EDA Module** | `src/eda.py` |
| **ML Models Trained** | None (Phase 1 is strictly exploratory) |

---

## 2. Feature Descriptions (from `student.txt`)

| # | Feature | Type | Domain / Values | Description |
|---|---|---|---|---|
| 1 | `school` | Binary (`str`) | `GP`, `MS` | Student's school (`GP` = Gabriel Pereira, `MS` = Mousinho da Silveira) |
| 2 | `sex` | Binary (`str`) | `F`, `M` | Student's sex (`F` = female, `M` = male) |
| 3 | `age` | Numeric (`int64`) | 15–22 | Student's age |
| 4 | `address` | Binary (`str`) | `U`, `R` | Home address type (`U` = urban, `R` = rural) |
| 5 | `famsize` | Binary (`str`) | `LE3`, `GT3` | Family size (`LE3` = <= 3, `GT3` = > 3) |
| 6 | `Pstatus` | Binary (`str`) | `T`, `A` | Parents' cohabitation status (`T` = living together, `A` = apart) |
| 7 | `Medu` | Ordinal (`int64`) | 0–4 | Mother's education (0 none, 1 primary 4th, 2 5th–9th, 3 secondary, 4 higher) |
| 8 | `Fedu` | Ordinal (`int64`) | 0–4 | Father's education (0 none, 1 primary 4th, 2 5th–9th, 3 secondary, 4 higher) |
| 9 | `Mjob` | Nominal (`str`) | `teacher`, `health`, `services`, `at_home`, `other` | Mother's job |
| 10 | `Fjob` | Nominal (`str`) | `teacher`, `health`, `services`, `at_home`, `other` | Father's job |
| 11 | `reason` | Nominal (`str`) | `home`, `reputation`, `course`, `other` | Reason to choose this school |
| 12 | `guardian` | Nominal (`str`) | `mother`, `father`, `other` | Student's guardian |
| 13 | `traveltime` | Ordinal (`int64`) | 1–4 | Home-to-school travel time (1 `<15m`, 2 `15–30m`, 3 `30m–1h`, 4 `>1h`) |
| 14 | `studytime` | Ordinal (`int64`) | 1–4 | Weekly study time (1 `<2h`, 2 `2–5h`, 3 `5–10h`, 4 `>10h`) |
| 15 | `failures` | Numeric (`int64`) | `n` if 1<=n<3, else 4 (0–3 observed) | Number of past class failures |
| 16 | `schoolsup` | Binary (`str`) | `yes`, `no` | Extra educational support |
| 17 | `famsup` | Binary (`str`) | `yes`, `no` | Family educational support |
| 18 | `paid` | Binary (`str`) | `yes`, `no` | Extra paid classes within the course subject |
| 19 | `activities` | Binary (`str`) | `yes`, `no` | Extra-curricular activities |
| 20 | `nursery` | Binary (`str`) | `yes`, `no` | Attended nursery school |
| 21 | `higher` | Binary (`str`) | `yes`, `no` | Wants to take higher education |
| 22 | `internet` | Binary (`str`) | `yes`, `no` | Internet access at home |
| 23 | `romantic` | Binary (`str`) | `yes`, `no` | In a romantic relationship |
| 24 | `famrel` | Ordinal (`int64`) | 1–5 | Quality of family relationships (1 very bad to 5 excellent) |
| 25 | `freetime` | Ordinal (`int64`) | 1–5 | Free time after school (1 very low to 5 very high) |
| 26 | `goout` | Ordinal (`int64`) | 1–5 | Going out with friends (1 very low to 5 very high) |
| 27 | `Dalc` | Ordinal (`int64`) | 1–5 | Workday alcohol consumption (1 very low to 5 very high) |
| 28 | `Walc` | Ordinal (`int64`) | 1–5 | Weekend alcohol consumption (1 very low to 5 very high) |
| 29 | `health` | Ordinal (`int64`) | 1–5 | Current health status (1 very bad to 5 very good) |
| 30 | `absences` | Numeric (`int64`) | 0–93 documented (0–32 observed) | Number of school absences |
| 31 | `G1` | Numeric (`int64`) | 0–20 | First period grade |
| 32 | `G2` | Numeric (`int64`) | 0–20 | Second period grade |
| 33 | `G3` | Numeric (`int64`) | 0–20 | Final grade (original output target) |

---

## 3. Target Variable Definition

A derived binary classification target `Pass` was created **in memory only** (the original `Dataset/student-por.csv` was not modified):

- `Pass = 1` if `G3 >= 10`
- `Pass = 0` if `G3 < 10`

**Target Leakage Prevention:** `G3` (and `Pass`) are strictly excluded from the `32` input features used for downstream modeling. Note that in later modeling phases, experiments should also carefully decide whether to include or exclude `G1` and `G2` depending on whether the goal is **early prediction** (before period grades exist) or **mid-term/final prediction**.

### Class Distribution

| Class | Label | Count | Percentage |
|---|---|---:|---:|
| Fail | `0` (`G3 < 10`) | 100 | 15.41% |
| Pass | `1` (`G3 >= 10`) | 549 | 84.59% |

- **Class imbalance ratio (Pass : Fail)** = **`5.49 : 1`**

---

## 4. Statistical Observations

### 4.1 Grade Distributions (`G1`, `G2`, `G3`)

| Grade | Count | Mean | Median | Std | Min | Q1 | Q3 | Max | Skew | Zero Count | Below 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `G1` | 649 | 11.3991 | 11.0 | 2.7453 | 0 | 10.0 | 13.0 | 19 | -0.0028 | 1 | 157 |
| `G2` | 649 | 11.5701 | 11.0 | 2.9136 | 0 | 10.0 | 13.0 | 19 | -0.3603 | 7 | 145 |
| `G3` | 649 | 11.9060 | 12.0 | 3.2307 | 0 | 10.0 | 14.0 | 19 | -0.9129 | 15 | 100 |

- Average grades rise slightly from `G1` (11.40) to `G2` (11.57) to `G3` (11.91), while standard deviation and negative skewness increase.
- Zero grades increase from `1` in `G1` to `7` in `G2` and `15` in `G3`.

### 4.2 Weekly Study Time (`studytime`)

| Level | Label | Count | % | Mean `G3` | Median `G3` | Std `G3` | Pass Rate (%) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `<2 hrs` | 212 | 32.67% | 10.844 | 11.0 | 3.219 | 76.42% |
| 2 | `2–5 hrs` | 305 | 47.00% | 12.092 | 12.0 | 3.243 | 86.56% |
| 3 | `5–10 hrs` | 97 | 14.95% | 13.227 | 13.0 | 2.502 | 92.78% |
| 4 | `>10 hrs` | 35 | 5.39% | 13.057 | 13.0 | 3.038 | 94.29% |

- Pass rate increases monotonically with study time, from **76.42%** (`<2 hrs`) to **94.29%** (`>10 hrs`).
- Nearly 80% of students study fewer than 5 hours per week (`studytime` 1 or 2).

### 4.3 School Absences (`absences`)

- **Summary**: `mean = 3.6595`, `median = 2.00`, `std = 4.6408`, `min = 0`, `Q1 = 0`, `Q3 = 6`, `max = 32`, `skew = 2.0207`.
- **Zero absences**: `244` students (`37.60%`).
- **IQR outliers**: `IQR = 6.00`, upper fence `Q3 + 1.5 × IQR = 15.00`, **`21` outliers**.
- **By Pass/Fail**: Failing students average `4.610` absences (median `2.5`, max `26`) vs passing students at `3.486` absences (median `2.0`, max `32`).

| Absence Bin | Count | Mean `G3` | Pass Rate (%) |
|---|---:|---:|---:|
| `0` | 244 | 12.041 | 86.07% |
| `1–4` | 222 | 12.072 | 86.49% |
| `5–9` | 113 | 11.770 | 81.42% |
| `10–19` | 62 | 11.177 | 80.65% |
| `20+` | 8 | 10.750 | 62.50% |

### 4.4 Notable Categorical Feature Patterns (17 features)

| Feature | Notable Observation (Count, Mean `G3`, Pass Rate) |
|---|---|
| `school` | `GP` (`n=423`, mean `12.58`, `92.4%` pass) substantially outperforms `MS` (`n=226`, mean `10.65`, `69.9%` pass). |
| `higher` | Students wanting higher education (`n=580`, mean `12.28`, `88.4%` pass) strongly outperform those who do not (`n=69`, mean `8.80`, `52.2%` pass). |
| `address` | Urban (`n=452`, mean `12.26`, `87.6%` pass) vs Rural (`n=197`, mean `11.09`, `77.7%` pass). |
| `sex` | Female (`n=383`, mean `12.25`, `86.9%` pass) vs Male (`n=266`, mean `11.41`, `81.2%` pass). |
| `internet` | With internet (`n=498`, mean `12.17`, `86.3%` pass) vs without (`n=151`, mean `11.03`, `78.8%` pass). |
| `Mjob` / `Fjob` | Children of teachers show the highest mean `G3` (`Mjob=teacher`: `13.14`, `94.4%` pass; `Fjob=teacher`: `13.58`, `91.7%` pass). |
| `reason` | Students choosing school by `reputation` have the highest pass rate (`93.0%`, mean `12.94`) vs `other` (`75.0%`, mean `10.69`). |
| `romantic` | Not in a relationship (`n=410`, mean `12.13`, `86.8%` pass) vs in a relationship (`n=239`, mean `11.52`, `80.8%` pass). |
| `Pstatus` | Almost identical outcomes: `T` (`11.91`, `84.5%` pass) vs `A` (`11.91`, `85.0%` pass). |

### 4.5 Numerical Correlations (Pearson)

**Top positive & negative correlations with `G3`:**
- Strongest positive: `G2` (`0.9185`), `G1` (`0.8264`), `studytime` (`0.2498`), `Medu` (`0.2402`), `Fedu` (`0.2118`)
- Strongest negative: `failures` (`-0.3933`), `Dalc` (`-0.2047`), `Walc` (`-0.1766`), `traveltime` (`-0.1272`), `freetime` (`-0.1227`), `age` (`-0.1065`), `health` (`-0.0989`), `absences` (`-0.0914`), `goout` (`-0.0876`)

**Top positive & negative correlations with derived `Pass`:**
- Strongest positive: `G3` (`0.6632`, target source), `G2` (`0.5923`), `G1` (`0.5631`), `studytime` (`0.1651`), `Fedu` (`0.1462`), `Medu` (`0.1448`)
- Strongest negative: `failures` (`-0.3802`), `Dalc` (`-0.1236`), `Walc` (`-0.1162`), `age` (`-0.1107`), `freetime` (`-0.0933`), `absences` (`-0.0875`)

**Key pairwise grade correlations:**
- `r(G1, G2) = 0.8650`
- `r(G1, G3) = 0.8264`
- `r(G2, G3) = 0.9185`

---

## 5. Visualization Explanations

All plots were generated by `src/eda.py` and saved in `EDA_Reports/`:

1. **[grade_distribution.png](grade_distribution.png)** — Histograms with KDE curves, mean, median, and the passing threshold (`10`) for `G1`, `G2`, and `G3`. Shows slight upward drift in average grades and a growing tail of zero grades by `G3`.
2. **[pass_fail_distribution.png](pass_fail_distribution.png)** — Bar chart and donut chart showing class balance for the derived target: `549` Pass (`84.6%`) vs `100` Fail (`15.4%`).
3. **[studytime_analysis.png](studytime_analysis.png)** — Side-by-side boxplot of `G3` and pass-rate bar chart across weekly study time levels. Demonstrates higher median grades and steadily increasing pass rates as study time rises.
4. **[absences_analysis.png](absences_analysis.png)** — Histogram of `absences` (strongly right-skewed, `skew = 2.02`, 21 IQR outliers above 15) alongside a Pass vs Fail boxplot showing slightly higher average absences among failing students.
5. **[correlation_heatmap.png](correlation_heatmap.png)** — Full annotated Pearson correlation heatmap across all numerical variables, grades (`G1`, `G2`, `G3`), and derived `Pass`. Highlights strong grade collinearity, negative impact of `failures`, and modest positive links with `studytime` and parental education.
6. **[grade_relationship.png](grade_relationship.png)** — Scatter plots of `G1 vs G3`, `G2 vs G3`, and `G1 vs G2` colored by `Pass/Fail` with least-squares reference lines and correlation coefficients, visually confirming the strong linear relationship between period grades.

---

## 6. Important Findings

1. **Prior grades dominate correlation**: `G2` (`r = 0.9185`) and `G1` (`r = 0.8264`) are by far the strongest linear predictors of `G3`.
2. **Non-grade risk & protective factors**: `failures` (`r = -0.3933` with `G3`, `-0.3802` with `Pass`), aspiration for higher education (`higher`: `52.2%` vs `88.4%` pass rate), school (`MS`: `69.9%` vs `GP`: `92.4%` pass rate), `studytime`, parental education (`Medu`, `Fedu`), and alcohol consumption (`Dalc`, `Walc`) show meaningful associations with academic outcomes.
3. **Class imbalance matters for Phase 2+**: With `84.59%` Pass and only `15.41%` Fail (`5.49 : 1`), raw accuracy alone will be misleading; future modeling should report macro/weighted F1, precision, recall, and ROC-AUC (or PR-AUC) alongside accuracy, and consider class weighting or resampling.
4. **High-absence tail**: Although overall linear correlation between `absences` and `G3` is weak (`r = -0.0914`), students with `20+` absences (`n=8`) show a much lower pass rate (`62.50%`), though the sample size is very small.

---

## 7. Dataset Limitations

1. **Small sample size (`n = 649`)**: Limits statistical power for rare subgroups (e.g., `absences >= 20` has only 8 students; `studytime = 4` has 35 students).
2. **Geographic & course scope**: Data comes from only **two Portuguese secondary schools** (`GP` and `MS`) and a single subject (Portuguese language). Findings may not generalize to other countries, curricula, or subjects without external validation.
3. **Severe class imbalance**: Only `100` failing students (`15.41%`), which increases variance in recall/precision estimates for the minority class.
4. **Zero-grade ambiguity**: There are `15` records with `G3 = 0` (`1` in `G1`, `7` in `G2`). The dataset does not distinguish between genuine zero scores, dropouts, or missing exam attendance.
5. **Observational & self-reported features**: Several behavioral attributes (`Dalc`, `Walc`, `studytime`, `freetime`, `goout`, `health`) are self-reported ordinal scales and may be subject to reporting bias. Relationships observed here are **associational, not causal**.
6. **Overlap with Math dataset**: Per `student.txt`, `382` students also appear in `student-mat.csv`, so the two files should not be naively concatenated without handling duplicates.
