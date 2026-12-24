# StudPerf Dataset Information Report

## 1. Source & Integrity Verification

| Property | Value |
|---|---|
| **Dataset Name** | UCI Student Performance Dataset (Portuguese Language Course) |
| **UCI Repository ID** | 320 |
| **Download URL** | `https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student.zip` |
| **Archive File** | `Dataset/student.zip` (20,478 bytes) |
| **Extracted Directory** | `Dataset/extracted/` (`student-mat.csv`, `student-por.csv`, `student-merge.R`, `student.txt`) |
| **Target Dataset File** | `Dataset/student-por.csv` (93,220 bytes) |
| **Delimiter** | Semicolon (`;`) |
| **SHA-256 Checksum** | `A7594A11D7771C0EFE1A740824E0E833DA9C4CAD07C39A9766A874575563FB3F` |
| **Integrity Note** | No records were modified, filtered, or fabricated. Matches the official UCI archive byte-for-byte. |
| **ML Model Training** | None performed yet (per project stage requirement). |

## 2. Dataset Overview

| Metric | Value |
|---|---|
| **Shape** | `(649, 33)` |
| **Total Records (Rows)** | `649` (Expected: `649` — **Verified**) |
| **Total Features (Columns)** | `33` |
| **Missing Values** | `0` across all 33 columns |
| **Duplicate Rows** | `0` |
| **Data Type Breakdown** | `16` numeric (`int64`), `17` categorical/string (`str` in pandas 3.0.6) |
| **Loaded With** | Python 3.12 (`pandas 3.0.6`), `pd.read_csv(r"Dataset\student-por.csv", sep=";")` |

## 3. Column Schema, Data Types, Missing Values & Descriptions

Descriptions are sourced from the official `student.txt` file included in the UCI archive.

| # | Column | Dtype | Missing | Type / Values | Description |
|---|---|---|---|---|---|
| 1 | `school` | `str` | 0 | Binary: `GP`, `MS` | Student's school (`GP` = Gabriel Pereira, `MS` = Mousinho da Silveira) |
| 2 | `sex` | `str` | 0 | Binary: `F`, `M` | Student's sex (`F` = female, `M` = male) |
| 3 | `age` | `int64` | 0 | Numeric: 15–22 | Student's age |
| 4 | `address` | `str` | 0 | Binary: `U`, `R` | Home address type (`U` = urban, `R` = rural) |
| 5 | `famsize` | `str` | 0 | Binary: `LE3`, `GT3` | Family size (`LE3` = <= 3, `GT3` = > 3) |
| 6 | `Pstatus` | `str` | 0 | Binary: `T`, `A` | Parents' cohabitation status (`T` = together, `A` = apart) |
| 7 | `Medu` | `int64` | 0 | Ordinal: 0–4 | Mother's education (0 none, 1 primary, 2 5th–9th, 3 secondary, 4 higher) |
| 8 | `Fedu` | `int64` | 0 | Ordinal: 0–4 | Father's education (0 none, 1 primary, 2 5th–9th, 3 secondary, 4 higher) |
| 9 | `Mjob` | `str` | 0 | Nominal: 5 categories | Mother's job (`teacher`, `health`, `services`, `at_home`, `other`) |
| 10 | `Fjob` | `str` | 0 | Nominal: 5 categories | Father's job (`teacher`, `health`, `services`, `at_home`, `other`) |
| 11 | `reason` | `str` | 0 | Nominal: 4 categories | Reason to choose this school (`home`, `reputation`, `course`, `other`) |
| 12 | `guardian` | `str` | 0 | Nominal: 3 categories | Student's guardian (`mother`, `father`, `other`) |
| 13 | `traveltime` | `int64` | 0 | Ordinal: 1–4 | Home to school travel time (1 <15m, 2 15–30m, 3 30m–1h, 4 >1h) |
| 14 | `studytime` | `int64` | 0 | Ordinal: 1–4 | Weekly study time (1 <2h, 2 2–5h, 3 5–10h, 4 >10h) |
| 15 | `failures` | `int64` | 0 | Numeric: 0–3 in file | Number of past class failures (`n` if 1<=n<3, else 4 per UCI doc) |
| 16 | `schoolsup` | `str` | 0 | Binary: `yes`, `no` | Extra educational support |
| 17 | `famsup` | `str` | 0 | Binary: `yes`, `no` | Family educational support |
| 18 | `paid` | `str` | 0 | Binary: `yes`, `no` | Extra paid classes within the course subject (Portuguese) |
| 19 | `activities` | `str` | 0 | Binary: `yes`, `no` | Extra-curricular activities |
| 20 | `nursery` | `str` | 0 | Binary: `yes`, `no` | Attended nursery school |
| 21 | `higher` | `str` | 0 | Binary: `yes`, `no` | Wants to take higher education |
| 22 | `internet` | `str` | 0 | Binary: `yes`, `no` | Internet access at home |
| 23 | `romantic` | `str` | 0 | Binary: `yes`, `no` | In a romantic relationship |
| 24 | `famrel` | `int64` | 0 | Ordinal: 1–5 | Quality of family relationships (1 very bad to 5 excellent) |
| 25 | `freetime` | `int64` | 0 | Ordinal: 1–5 | Free time after school (1 very low to 5 very high) |
| 26 | `goout` | `int64` | 0 | Ordinal: 1–5 | Going out with friends (1 very low to 5 very high) |
| 27 | `Dalc` | `int64` | 0 | Ordinal: 1–5 | Workday alcohol consumption (1 very low to 5 very high) |
| 28 | `Walc` | `int64` | 0 | Ordinal: 1–5 | Weekend alcohol consumption (1 very low to 5 very high) |
| 29 | `health` | `int64` | 0 | Ordinal: 1–5 | Current health status (1 very bad to 5 very good) |
| 30 | `absences` | `int64` | 0 | Numeric: 0–32 in file | Number of school absences |
| 31 | `G1` | `int64` | 0 | Numeric: 0–19 in file | First period grade (0–20 scale) |
| 32 | `G2` | `int64` | 0 | Numeric: 0–19 in file | Second period grade (0–20 scale) |
| 33 | `G3` | `int64` | 0 | Numeric: 0–19 in file | Final grade (0–20 scale, output target) |

## 4. First Five Rows

```text
  school sex  age address famsize Pstatus  Medu  Fedu     Mjob      Fjob  reason guardian  traveltime  studytime  failures schoolsup famsup paid activities nursery higher internet romantic  famrel  freetime  goout  Dalc  Walc  health  absences  G1  G2  G3
0     GP   F   18       U     GT3       A     4     4  at_home   teacher  course   mother           2          2         0       yes     no   no         no     yes    yes       no       no       4         3      4     1     1       3         4   0  11  11
1     GP   F   17       U     GT3       T     1     1  at_home     other  course   father           1          2         0        no    yes   no         no      no    yes      yes       no       5         3      3     1     1       3         2   9  11  11
2     GP   F   15       U     LE3       T     1     1  at_home     other   other   mother           1          2         0       yes     no   no         no     yes    yes      yes       no       4         3      2     2     3       3         6  12  13  12
3     GP   F   15       U     GT3       T     4     2   health  services    home   mother           1          3         0        no    yes   no        yes     yes    yes      yes      yes       3         2      2     1     1       5         0  14  14  14
4     GP   F   16       U     GT3       T     3     3    other     other    home   father           1          2         0        no    yes   no         no     yes    yes       no       no       4         3      2     1     2       5         0  11  13  13
```

## 5. Statistical Summary

### Numeric Columns (16)

| Column | count | mean | std | min | 25% | 50% | 75% | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `age` | 649 | 16.744222 | 1.218138 | 15 | 16 | 17 | 18 | 22 |
| `Medu` | 649 | 2.514638 | 1.134552 | 0 | 2 | 2 | 4 | 4 |
| `Fedu` | 649 | 2.306626 | 1.099931 | 0 | 1 | 2 | 3 | 4 |
| `traveltime` | 649 | 1.568567 | 0.748660 | 1 | 1 | 1 | 2 | 4 |
| `studytime` | 649 | 1.930663 | 0.829510 | 1 | 1 | 2 | 2 | 4 |
| `failures` | 649 | 0.221880 | 0.593235 | 0 | 0 | 0 | 0 | 3 |
| `famrel` | 649 | 3.930663 | 0.955717 | 1 | 4 | 4 | 5 | 5 |
| `freetime` | 649 | 3.180277 | 1.051093 | 1 | 3 | 3 | 4 | 5 |
| `goout` | 649 | 3.184900 | 1.175766 | 1 | 2 | 3 | 4 | 5 |
| `Dalc` | 649 | 1.502311 | 0.924834 | 1 | 1 | 1 | 2 | 5 |
| `Walc` | 649 | 2.280431 | 1.284380 | 1 | 1 | 2 | 3 | 5 |
| `health` | 649 | 3.536210 | 1.446259 | 1 | 2 | 4 | 5 | 5 |
| `absences` | 649 | 3.659476 | 4.640759 | 0 | 0 | 2 | 6 | 32 |
| `G1` | 649 | 11.399076 | 2.745265 | 0 | 10 | 11 | 13 | 19 |
| `G2` | 649 | 11.570108 | 2.913639 | 0 | 10 | 11 | 13 | 19 |
| `G3` | 649 | 11.906009 | 3.230656 | 0 | 10 | 12 | 14 | 19 |

### Categorical / String Columns (17)

| Column | count | unique | top | freq |
|---|---:|---:|---|---:|
| `school` | 649 | 2 | `GP` | 423 |
| `sex` | 649 | 2 | `F` | 383 |
| `address` | 649 | 2 | `U` | 452 |
| `famsize` | 649 | 2 | `GT3` | 457 |
| `Pstatus` | 649 | 2 | `T` | 569 |
| `Mjob` | 649 | 5 | `other` | 258 |
| `Fjob` | 649 | 5 | `other` | 367 |
| `reason` | 649 | 4 | `course` | 285 |
| `guardian` | 649 | 3 | `mother` | 455 |
| `schoolsup` | 649 | 2 | `no` | 581 |
| `famsup` | 649 | 2 | `yes` | 398 |
| `paid` | 649 | 2 | `no` | 610 |
| `activities` | 649 | 2 | `no` | 334 |
| `nursery` | 649 | 2 | `yes` | 521 |
| `higher` | 649 | 2 | `yes` | 580 |
| `internet` | 649 | 2 | `yes` | 498 |
| `romantic` | 649 | 2 | `no` | 410 |
