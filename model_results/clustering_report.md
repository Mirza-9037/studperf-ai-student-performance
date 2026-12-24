# StudPerf: Phase 6: K-Means Clustering Report

Unsupervised clustering of the 649 students in `Dataset/student-por.csv`. The model groups students by similar background and school behavior. It does not predict `Pass`.

Grades are not inputs. The matrix passed to K-Means contains 17 features. `G1`, `G2`, `G3`, and `Pass` are absent from that matrix. Means of `G1`, `G2`, and `G3` in this report were computed after every student already had a cluster label.

## 1. Objective and dataset

The question for this phase is whether students form groups with similar study habits, family support, and school behavior, without being told who passed.

| Property | Value |
|---|---|
| **Dataset** | UCI Student Performance, Portuguese language course (`Dataset/student-por.csv`) |
| **Schools** | Gabriel Pereira (`GP`) and Mousinho da Silveira (`MS`) |
| **Rows used** | 649 (every student is clustered once) |
| **SHA-256** | `A7594A11D7771C0EFE1A740824E0E833DA9C4CAD07C39A9766A874575563FB3F` |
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

One-hot encoding keeps both `yes` and `no` levels, the same choice as Phase 2. The encoded matrix has **24** columns (10 scaled numeric + 14 binary indicators).

## 3. How K-Means is applied

K-Means places K centers in the standardized feature space. Each student is assigned to the nearest center. Each center then moves to the mean of the students assigned to it. Those two steps repeat. `random_state=42` and `n_init=10` restart the search from 10 initial center sets and keep the run with the lowest inertia.

**Inertia** is the within-cluster sum of squared distances to the assigned center. It always falls as K grows, because more centers can sit closer to the students.

**Silhouette** compares each student's distance to their own cluster with their distance to the next nearest cluster. The mean score is stored for each K. A higher score means the clusters are more clearly separated. The scores below sit near 0.15, so these groups overlap. They are tendencies in behavior, not tightly separated types.

The search uses K = 2 through 8 on the full 24-column matrix. There is no train/test split: the task is to label every student.

## 4. Choosing K from inertia and silhouette

| K | Inertia | Drop from previous K | Mean silhouette |
|---:|---:|---:|---:|
| 2 | 6996.9669 | n/a | 0.1518 |
| 3 | 6527.4524 | 469.5145 | 0.1432 |
| 4 | 6155.3276 | 372.1249 | 0.0862 |
| 5 | 5889.0846 | 266.2429 | 0.0740 |
| 6 | 5652.9325 | 236.1521 | 0.0750 |
| 7 | 5446.9386 | 205.9939 | 0.0779 |
| 8 | 5241.2846 | 205.6540 | 0.0802 |

Inertia falls at every step, so the elbow is weak. The point furthest below the straight line from K=2 to K=8 is **K=4**. Its silhouette is 0.0862.

Silhouette is highest at **K=2** (0.1518). K=3 is close at 0.1432. Seed stability separates the two. The table compares the seed-42 labels with 20 other seeds (adjusted Rand index, 1.0 means identical).

| K | Lowest ARI | Mean ARI |
|---:|---:|---:|
| 2 | 0.9875 | 0.9988 |
| 3 | 0.3154 | 0.9277 |

**Selected K = 2.** It has the highest silhouette and it stays stable across seeds. The elbow point has a much lower silhouette. The final model is `KMeans(n_clusters=2, random_state=42, n_init=10)`. Final inertia is **6996.9669**.

Plots: [elbow_method.png](elbow_method.png), [silhouette_scores.png](silhouette_scores.png).

## 5. PCA is only a picture

After the labels were fixed, PCA compressed the same 24 preprocessed columns to two components so the clusters can be drawn. PCA was not passed to `fit`. The saved pipeline's K-Means step has centers of shape `(2, 24)`.

| Component | Share of preprocessed variance |
|---|---:|
| PC1 | 18.11% |
| PC2 | 11.43% |
| PC1 + PC2 | 29.54% |

About 70.46% of the variance stays outside the plot. Overlap on the scatter is expected. The cluster colors are the K-Means labels from the 24-column space. The plot does not define those labels.

Plot: [pca_clusters.png](pca_clusters.png).

## 6. Cluster profiles

Label integers come from this `random_state=42` fit. They identify the groups. They are not a ranking. Shares use all 649 students. `schoolsup` and `famsup` cells are `yes / no` counts.

Grade columns are post-hoc. `n (G3 >= 10)` and `n (G3 < 10)` count students after clustering. They were not a training target.

| Cluster | Students | Share | Avg age | Avg absences | Avg studytime | Avg failures | Avg Dalc | Avg Walc | schoolsup yes/no | famsup yes/no | Avg G1 | Avg G2 | Avg G3 | n (G3 >= 10) | n (G3 < 10) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 439 | 0.6764 | 16.5968 | 2.7950 | 2.0843 | 0.1162 | 1.1298 | 1.6492 | 52/387 | 277/162 | 11.9248 | 12.1321 | 12.5353 | 393 | 46 |
| 1 | 210 | 0.3236 | 17.0524 | 5.4667 | 1.6095 | 0.4429 | 2.2810 | 3.6000 | 16/194 | 121/89 | 10.3000 | 10.3952 | 10.5905 | 156 | 54 |

Other behavior means that were inputs to the fit (not grades):

| Cluster | Avg famrel | Avg freetime | Avg goout | Avg health | higher yes | higher no | higher=yes share |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3.9704 | 2.9431 | 2.7585 | 3.4214 | 412 | 27 | 0.9385 |
| 1 | 3.8476 | 3.6762 | 4.0762 | 3.7762 | 168 | 42 | 0.8000 |

Full numeric profile: [cluster_profiles.csv](cluster_profiles.csv).

## 7. What separates the groups

The comparison below uses Cluster 0 (lower average weekend alcohol, n=439) and Cluster 1 (higher average weekend alcohol, n=210). The first table is in the original units of each column. Absences are a count, while `Walc`, `Dalc`, `goout`, `freetime`, `studytime`, `health`, and `famrel` are short ordinal codes, so those gaps are not on one scale.

K-Means compared students after standardization. The largest absolute gaps between the two fitted centers, in that standardized space, are:

| Standardized feature | Absolute gap between centers |
|---|---:|
| `Walc` | 1.5200 |
| `Dalc` | 1.2456 |
| `goout` | 1.1215 |
| `freetime` | 0.6980 |
| `absences` | 0.5761 |
| `studytime` | 0.5728 |

Original-scale means for the same students:

| Feature | Cluster 0 | Cluster 1 | Absolute gap |
|---|---:|---:|---:|
| Walc (1-5) | 1.6492 | 3.6000 | 1.9508 |
| goout (1-5) | 2.7585 | 4.0762 | 1.3177 |
| Dalc (1-5) | 1.1298 | 2.2810 | 1.1512 |
| absences | 2.7950 | 5.4667 | 2.6717 |
| freetime (1-5) | 2.9431 | 3.6762 | 0.7331 |
| studytime (1-4) | 2.0843 | 1.6095 | 0.4748 |
| failures | 0.1162 | 0.4429 | 0.3267 |
| age | 16.5968 | 17.0524 | 0.4556 |
| health (1-5) | 3.4214 | 3.7762 | 0.3548 |
| famrel (1-5) | 3.9704 | 3.8476 | 0.1228 |

Cluster 0 is the larger group (439 students, share 0.6764). Its averages sit toward less weekend drinking (`Walc` 1.6492), less workday drinking (`Dalc` 1.1298), less going out (`goout` 2.7585), fewer absences (2.7950), fewer past failures (0.1162), and a higher study-time code (2.0843 on the 1-4 scale).

Cluster 1 has 210 students (share 0.3236). Its averages sit toward more weekend drinking (`Walc` 3.6000), more workday drinking (`Dalc` 2.2810), more going out (`goout` 4.0762), more free time (3.6762), more absences (5.4667), and more past failures (0.4429). The study-time code is lower (1.6095). The age gap is small (17.0524 versus 16.5968). Family-relationship quality is also close (`famrel` 3.8476 versus 3.9704).

School support does not define the split. Both clusters are mostly `schoolsup=no`: Cluster 0 has 52 yes and 387 no (yes share 0.1185), and Cluster 1 has 16 yes and 194 no (yes share 0.0762). Family support is mostly `yes` in both: 277 of 439 in Cluster 0 (share 0.6310) and 121 of 210 in Cluster 1 (share 0.5762).

Intention to pursue higher education is more uneven than support. `higher=yes` is 412 of 439 in Cluster 0 (share 0.9385) and 168 of 210 in Cluster 1 (share 0.8000). Cluster 1 therefore contains the larger share of students coded `higher=no` (42 students).

### Other yes shares and sex

`sex` was not a clustering input. It is reported after the fit.

| Cluster | paid | activities | internet | romantic | female (post-hoc) |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.0524 | 0.4465 | 0.7494 | 0.3485 | 0.6879 |
| 1 | 0.0762 | 0.5667 | 0.8048 | 0.4095 | 0.3857 |

### Post-hoc grades

These averages use `G1`, `G2`, and `G3` only as a description of the clusters already formed.

| Cluster | Avg G1 | Avg G2 | Avg G3 | Students with G3 >= 10 | Students with G3 < 10 |
|---:|---:|---:|---:|---:|---:|
| 0 | 11.9248 | 12.1321 | 12.5353 | 393 | 46 |
| 1 | 10.3000 | 10.3952 | 10.5905 | 156 | 54 |

Cluster 0 has higher average period grades and a higher average final grade. The G3 gap is 1.9448 points on the 0-20 scale. Students with `G3 < 10` number 46 in Cluster 0 and 54 in Cluster 1. Because the clusters were fit without grades, this is an after-the-fact association between the behavior groups and recorded marks. It is not evidence that the algorithm was trained to find pass and fail.

Silhouette 0.1518 means many students sit near the boundary between these two averages. A student in Cluster 1 is closer to that center than to the other one in the 24-column space. They do not each share every trait listed above.

## 8. Verification

| Check | Result |
|---|---|
| Clustering columns | age, studytime, failures, absences, famrel, freetime, goout, Dalc, Walc, health, schoolsup, famsup, paid, activities, internet, higher, romantic |
| `G1`, `G2`, `G3`, `Pass` in the fit matrix | Absent |
| Encoded width | 24 (centers shape `(2, 24)`) |
| Students | 649 |
| Labels | Integers, one label per student, values `0` … `1` |
| PCA inside the saved model | No. PCA is used only for `pca_clusters.png` |
| Final settings | `n_clusters=2`, `random_state=42`, `n_init=10` |
| Original CSV SHA-256 | `A7594A11D7771C0EFE1A740824E0E833DA9C4CAD07C39A9766A874575563FB3F` before and after this script |

Phase 1-5 scripts, joblib files, and reports are not written by this script.
