# StudPerf — Phase 5: Ensemble Learning and Neural Network Report

This report documents the Phase 5 models that are already trained and saved. No model was retrained, no cross-validation was rerun, and no earlier phase file was changed in order to write it. Every number below is taken from `model_results/ensemble_models_metrics.json`, `model_results/ensemble_model_comparison.csv`, and `model_results/all_models_comparison.csv`, together with the configurations in `src/ensemble_models.py`.

Training cross-validation scores and held-out test scores are separate. A CV score describes how a setting behaved on folds of the 519 training rows. A test score describes the saved model on the 130 rows that were held out until final evaluation.

## 1. Project objective and dataset

StudPerf predicts whether a student passes the Portuguese language course. The label is derived from the final grade and is not itself an input feature:

- `Pass = 1` if `G3 >= 10`
- `Pass = 0` if `G3 < 10`

| Property | Value |
|---|---|
| **Dataset** | UCI Student Performance, Portuguese language course (`Dataset/student-por.csv`, UCI ID 320) |
| **Schools in the file** | Gabriel Pereira (`GP`) and Mousinho da Silveira (`MS`), two Portuguese secondary schools |
| **Delimiter** | Semicolon (`;`) |
| **Records** | `649` rows, `33` original columns |
| **SHA-256** | `A7594A11D7771C0EFE1A740824E0E833DA9C4CAD07C39A9766A874575563FB3F` |
| **Input features** | `32` columns. `G3` and `Pass` are excluded. `G1` and `G2` are kept. |
| **Encoded width** | `58` features after the Phase 2 pipeline (`15` scaled numeric + `43` one-hot) |
| **Split** | 80% / 20%, `random_state=42`, `stratify=y` → `519` train / `130` test |
| **Decision threshold** | `0.50` on `P(Pass = 1)` |
| **Training script** | `src/ensemble_models.py` |
| **Saved models** | `models/random_forest.joblib`, `models/gradient_boosting.joblib`, `models/mlp_neural_network.joblib` |

The same preprocessing used in Phases 2–4 is fitted inside each model pipeline on training data only: median imputation and standard scaling for numeric columns, most-frequent imputation and one-hot encoding for categorical columns. Each saved Phase 5 pipeline was fitted on `519` training rows.

`G1` (first period grade) and `G2` (second period grade) are included. A prediction therefore uses information that already exists after earlier grading periods. It is a mid-course prediction of the final pass/fail outcome, not a prediction made before any period grade is known.

The records come from Portuguese secondary schools and use the course’s 0–20 grade scale. This study does not validate the models on Pakistani students, schools, or grading systems.

## 2. Dataset size and class distribution

Full dataset (`n = 649`), from the Phase 1 and Phase 2 reports:

| Class | Rule | Count | Share |
|---|---|---:|---:|
| Fail (`0`) | `G3 < 10` | 100 | 15.41% |
| Pass (`1`) | `G3 >= 10` | 549 | 84.59% |

Pass : Fail = `5.49 : 1`.

The stratified split keeps that balance:

| Split | Records | Fail (`0`) | Pass (`1`) |
|---|---:|---:|---:|
| Training | 519 | 80 (15.41%) | 439 (84.59%) |
| Held-out test | 130 | 20 (15.38%) | 110 (84.62%) |

On the test set, one fail error changes fail recall by `1/20 = 0.05`.

## 3. What the three Phase 5 models do

### 3.1 Random Forest

A decision tree asks a sequence of yes/no questions about the features and ends in a Pass or Fail leaf. One tree can memorize quirks of the 519 training students. A random forest grows many trees and lets them vote.

Each tree sees a bootstrap sample of the training rows and, at each split, only a random subset of features. The forest’s `P(Pass)` is the share of trees that vote Pass. With `class_weight="balanced"`, mistakes on the smaller Fail class count more during training, so the forest is pushed to notice failing students and not only the large Pass majority.

### 3.2 Gradient Boosting

Gradient boosting also uses trees, but it builds them one after another instead of independently. The first tree makes a rough prediction. Each later tree trains on the remaining errors of the trees already built. The final score adds those small corrections together. A learning rate of `0.1` shrinks each correction so one tree cannot dominate. Shallow trees (the selected depth is 2) are weak on their own. Together, 100 of them can rank students from likely fail to likely pass.

### 3.3 MLP neural network

A multilayer perceptron (MLP) is a small feed-forward network. The Phase 5 network has two hidden layers, 64 units then 32 units. Each unit computes a weighted sum of its inputs and passes it through a ReLU function, which keeps positive signals and sets negative signals to zero. The output unit turns the last layer into `P(Pass)`.

Training uses Adam, which updates the weights from the classification loss. `early_stopping=True` watches an internal slice of the training fit and stops when that slice stops improving, which limits how long the network can keep fitting the training rows. The stored network stopped at iteration `44` of `max_iter=500`.

## 4. Configurations and selected hyperparameters

Fixed settings come from `src/ensemble_models.py`. The only searched settings are `max_depth` for the forest and for gradient boosting. The MLP architecture was not searched. Selection uses mean macro F1 on the training folds. If two settings tie on the mean, the lower standard deviation wins.

| Model | Fixed settings | Values compared on training CV | Selected value |
|---|---|---|---|
| Random Forest | `n_estimators=100`, `class_weight="balanced"`, `random_state=42` | `max_depth` in `{5, 10, None}` | `max_depth=10` |
| Gradient Boosting | `n_estimators=100`, `learning_rate=0.1`, `random_state=42` | `max_depth` in `{2, 3, 4}` | `max_depth=2` |
| MLP | `hidden_layer_sizes=(64, 32)`, `activation="relu"`, `solver="adam"`, `max_iter=500`, `early_stopping=True`, `random_state=42` | none (one configuration) | `(64, 32)` as specified |

`max_depth=None` means a forest tree may grow until the training leaves are pure or too small to split. That setting lost to depth 10 on training CV macro F1.

After selection, each chosen pipeline was fit on all `519` training rows. The test set was not used to pick `max_depth`.

## 5. 5-fold stratified cross-validation

Cross-validation here is `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` and it runs only on the 519 training rows. The 130 test rows stay outside every fold.

The procedure:

1. Split the training rows into 5 folds. Each fold keeps about the same Pass/Fail share as the full training set.
2. For each fold, hold that fold out and fit the pipeline on the other four. The preprocessor is fit inside the pipeline, so scaling and one-hot encoding are fit on those four folds only.
3. Score the held-out fold with macro F1. Macro F1 is the unweighted average of the Fail F1 and the Pass F1, so the smaller Fail class counts as much as Pass.
4. Average the five fold scores. That average is the **training CV macro F1**. It is not a test score.

The primary metric name stored in the JSON is `f1_macro`. The fold count stored is `5`.

## 6. Training CV results and held-out test metrics

### 6.1 Random Forest — training CV only

| `max_depth` | Mean macro F1 | Std | Fold scores |
|---:|---:|---:|---|
| 5 | 0.8555 | 0.0338 | `[0.8998, 0.8210, 0.8143, 0.8849, 0.8577]` |
| **10 (selected)** | **0.8698** | 0.0368 | `[0.8998, 0.8712, 0.8019, 0.9052, 0.8709]` |
| None | 0.8628 | 0.0346 | `[0.8998, 0.8712, 0.8019, 0.8892, 0.8518]` |

### 6.2 Gradient Boosting — training CV only

| `max_depth` | Mean macro F1 | Std | Fold scores |
|---:|---:|---:|---|
| **2 (selected)** | **0.8480** | 0.0501 | `[0.8598, 0.9141, 0.7663, 0.8762, 0.8239]` |
| 3 | 0.8407 | 0.0353 | `[0.8242, 0.8992, 0.7915, 0.8510, 0.8376]` |
| 4 | 0.8403 | 0.0469 | `[0.8242, 0.9297, 0.8052, 0.8409, 0.8015]` |

### 6.3 MLP — training CV only, and the separate final-fit record

| Quantity | Where it comes from | Value |
|---|---|---|
| Mean macro F1 | 5 training folds | 0.6937 |
| Std | 5 training folds | 0.0853 |
| Fold scores | 5 training folds | `[0.8409, 0.6232, 0.6128, 0.6557, 0.7359]` |
| `final_n_iter` | final fit on all 519 training rows | 44 (limit 500) |
| `best_validation_score` | internal validation score of that final fit | 0.9615 |
| Convergence warnings | `warnings` in the JSON | none (`[]`) |

`best_validation_score = 0.9615` is the early-stopping score stored from the final fit. In scikit-learn that score is validation accuracy on the slice the MLP holds out while it trains. It is not a macro F1, it is not a 5-fold CV score, and it is not a score on the 130-row test set. The training CV macro F1 for the same architecture is `0.6937`.

### 6.4 Held-out test metrics (`n = 130`, threshold `0.50`)

These rows are the saved models after they were fit on all 519 training rows. The `cv_macro_f1_*` columns are copied from the selected training CV result so the two stages can be read side by side. They are not test scores.

| Model | Test accuracy | Test precision | Test pass recall | Test fail recall | Test F1 (Pass) | Test macro F1 | Test ROC-AUC | Training CV macro F1 | CV std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Forest (depth=10) | 0.8615 | 0.9510 | 0.8818 | 0.7500 | 0.9151 | 0.7700 | 0.9123 | 0.8698 | 0.0368 |
| Gradient Boosting (depth=2) | 0.9077 | 0.9375 | 0.9545 | 0.6500 | 0.9459 | 0.8151 | 0.9550 | 0.8480 | 0.0501 |
| MLP Neural Network | 0.8846 | 0.9358 | 0.9273 | 0.6500 | 0.9315 | 0.7828 | 0.9041 | 0.6937 | 0.0853 |

Confusion-matrix counts on the same test rows (`tn`, `fp`, `fn`, `tp`):

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Random Forest (depth=10) | 15 | 5 | 13 | 97 |
| Gradient Boosting (depth=2) | 13 | 7 | 5 | 105 |
| MLP Neural Network | 13 | 7 | 8 | 102 |

Class-wise test report stored for the Phase 5 models (support is 20 Fail and 110 Pass):

| Model | Fail precision | Fail recall | Fail F1 | Pass precision | Pass recall | Pass F1 |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest (depth=10) | 0.5357 | 0.7500 | 0.6250 | 0.9510 | 0.8818 | 0.9151 |
| Gradient Boosting (depth=2) | 0.7222 | 0.6500 | 0.6842 | 0.9375 | 0.9545 | 0.9459 |
| MLP Neural Network | 0.6190 | 0.6500 | 0.6341 | 0.9358 | 0.9273 | 0.9315 |

Predicted `P(Pass)` on the test set:

| Model | Mean | Min | Max |
|---|---:|---:|---:|
| Random Forest (depth=10) | 0.7731 | 0.101519 | 1.000000 |
| Gradient Boosting (depth=2) | 0.8397 | 0.010810 | 0.998568 |
| MLP Neural Network | 0.8283 | 0.006920 | 0.999893 |

Probability rows sum to `1.0` for all three models.

Gap between the selected training CV macro F1 and the held-out test macro F1:

| Model | Training CV macro F1 | Test macro F1 | Test minus CV |
|---|---:|---:|---:|
| Random Forest (depth=10) | 0.8698 | 0.7700 | −0.0998 |
| Gradient Boosting (depth=2) | 0.8480 | 0.8151 | −0.0329 |
| MLP Neural Network | 0.6937 | 0.7828 | +0.0891 |

## 7. Confusion matrices

Rows are the actual class. Columns are the predicted class at threshold `0.50`. Labels are Fail = 0 and Pass = 1.

- **TN**: actual Fail predicted Fail.
- **FP**: actual Fail predicted Pass (a failing student missed by the model).
- **FN**: actual Pass predicted Fail (a passing student flagged as fail).
- **TP**: actual Pass predicted Pass.

Fail recall is `TN / (TN + FP)` with `TN + FP = 20`. Pass recall is `TP / (TP + FN)` with `TP + FN = 110`.

### Random Forest (depth=10) — `15 / 5 / 13 / 97`

|  | Predicted Fail | Predicted Pass |
|---|---:|---:|
| **Actual Fail** | TN = 15 | FP = 5 |
| **Actual Pass** | FN = 13 | TP = 97 |

The forest finds 15 of 20 failing students (fail recall `0.7500`) and misses 5. It also flags 13 passing students as fail, so pass recall is `0.8818` (`97/110`). Fail precision is `0.5357`: of the 28 students predicted to fail (`15 + 13`), 15 actually failed. Balanced class weights help the rare class at this threshold, and they also create more false fail flags.

Plot: [random_forest_confusion_matrix.png](random_forest_confusion_matrix.png).

### Gradient Boosting (depth=2) — `13 / 7 / 5 / 105`

|  | Predicted Fail | Predicted Pass |
|---|---:|---:|
| **Actual Fail** | TN = 13 | FP = 7 |
| **Actual Pass** | FN = 5 | TP = 105 |

Boosting finds 13 of 20 failing students (fail recall `0.6500`) and misses 7. It correctly keeps 105 of 110 passing students (pass recall `0.9545`) and flags only 5 passers as fail. Fail precision is `0.7222` (`13 / 18` predicted fails). At `0.50` this is a more conservative fail flag than the forest: fewer true fails caught, fewer passing students disturbed.

Plot: [gradient_boosting_confusion_matrix.png](gradient_boosting_confusion_matrix.png).

### MLP — `13 / 7 / 8 / 102`

|  | Predicted Fail | Predicted Pass |
|---|---:|---:|
| **Actual Fail** | TN = 13 | FP = 7 |
| **Actual Pass** | FN = 8 | TP = 102 |

The network matches gradient boosting on fail recall (`0.6500`, 13 of 20) and misses 8 passing students (pass recall `0.9273`, `102/110`). Fail precision is `0.6190` (`13 / 21` predicted fails).

Plot: [mlp_confusion_matrix.png](mlp_confusion_matrix.png).

## 8. All seven models on the held-out test set

The table is `model_results/all_models_comparison.csv`. Every row uses the same 130 test students and threshold `0.50`. Phase 3 and Phase 4 models have no Phase 5 CV column because that column was stored only for the three new models. Their own training CV, where it exists, remains in `additional_models_metrics.json` and is not repeated here.

| Model | Accuracy | Precision | Pass recall | Fail recall | F1 (Pass) | Macro F1 | ROC-AUC | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9077 | 0.9455 | 0.9455 | 0.7000 | 0.9455 | 0.8227 | 0.9273 | 14 | 6 | 6 | 104 |
| Gaussian Naive Bayes | 0.7308 | 0.8947 | 0.7727 | 0.5000 | 0.8293 | 0.5965 | 0.5968 | 10 | 10 | 25 | 85 |
| KNN (K=3) | 0.8615 | 0.8833 | 0.9636 | 0.3000 | 0.9217 | 0.6609 | 0.7450 | 6 | 14 | 4 | 106 |
| Decision Tree (depth=7) | 0.8692 | 0.9189 | 0.9273 | 0.5500 | 0.9231 | 0.7436 | 0.7305 | 11 | 9 | 8 | 102 |
| Random Forest (depth=10) | 0.8615 | 0.9510 | 0.8818 | 0.7500 | 0.9151 | 0.7700 | 0.9123 | 15 | 5 | 13 | 97 |
| Gradient Boosting (depth=2) | 0.9077 | 0.9375 | 0.9545 | 0.6500 | 0.9459 | 0.8151 | 0.9550 | 13 | 7 | 5 | 105 |
| MLP Neural Network | 0.8846 | 0.9358 | 0.9273 | 0.6500 | 0.9315 | 0.7828 | 0.9041 | 13 | 7 | 8 | 102 |

Charts drawn from these seven saved models: [all_models_comparison.png](all_models_comparison.png) and [roc_comparison_all_models.png](roc_comparison_all_models.png).

## 9. Best model by each criterion

All three rankings use the held-out test columns in `all_models_comparison.csv`.

**Macro F1.** Logistic Regression, `0.8227`. Next is Gradient Boosting at `0.8151`, then the MLP at `0.7828`.

**ROC-AUC.** Gradient Boosting, `0.9550`. Next is Logistic Regression at `0.9273`, then Random Forest at `0.9123`, then the MLP at `0.9041`.

**Fail recall.** Random Forest, `0.7500` (15 of 20). Next is Logistic Regression at `0.7000` (14 of 20). Gradient Boosting and the MLP tie at `0.6500` (13 of 20).

## 10. Why Logistic Regression remains best on macro F1

Macro F1 averages Fail F1 and Pass F1 with equal weight. Accuracy can look strong while the Fail class is weak, because 110 of the 130 test students passed. Macro F1 does not allow that.

On the test set Logistic Regression and Gradient Boosting have the same accuracy, `0.9077`. Their Pass F1 scores are almost the same: `0.9455` for logistic regression and `0.9459` for gradient boosting. The Fail class is where they separate.

Logistic Regression’s test confusion matrix is TN `14`, FP `6`, FN `6`, TP `104`. The Phase 3 report records Fail precision, Fail recall, and Fail F1 all at `0.7000`. Gradient Boosting’s matrix is TN `13`, FP `7`, FN `5`, TP `105`, and its stored Fail F1 is `0.6842`. Logistic regression catches one more failing student (14 versus 13) and its Fail F1 is higher. That raises macro F1 from `0.8151` to `0.8227` even though gradient boosting has a slightly higher Pass F1 and one fewer false fail flag among passing students (FN 5 versus 6).

Random Forest has the best fail recall (`0.7500`) and the highest Pass precision (`0.9510`), but it predicts Fail for 13 students who passed. Pass recall falls to `0.8818` and Pass F1 to `0.9151`. Fail precision is only `0.5357`, so Fail F1 is `0.6250`. The macro average is `0.7700`, below both logistic regression and gradient boosting. Balanced class weights moved the forest toward the rare class at the `0.50` threshold. Macro F1 still penalizes the extra false fail flags.

The MLP’s test macro F1 is `0.7828`, also below logistic regression. Its Fail F1 is `0.6341`.

Logistic regression is a linear classifier with L2 regularization, trained on 519 rows and 58 encoded features. It stays the best balanced classifier at the project’s fixed threshold. No later model in the combined CSV exceeds its test macro F1 of `0.8227`.

## 11. Why Gradient Boosting has the highest ROC-AUC

ROC-AUC measures ranking across every threshold. It asks whether failing students tend to receive lower `P(Pass)` than passing students. It does not use the `0.50` cutoff that produces the confusion matrix.

Gradient boosting’s test ROC-AUC is `0.9550`. Logistic regression is next at `0.9273`, then Random Forest at `0.9123` and the MLP at `0.9041`. The tree, KNN, and Naive Bayes scores are lower (`0.7305`, `0.7450`, and `0.5968`).

The saved boosting model is 100 successive trees of depth 2 with learning rate `0.1`. Each tree adds a small correction to the errors left by the earlier trees. On this feature set, where `G1` and `G2` already carry a strong grade signal, those additive corrections order the test students more cleanly than a single linear score or a vote of deep forest trees. On the test set, boosting’s `P(Pass)` runs from `0.010810` to `0.998568` (mean `0.8397`), so the scores are spread across the probability range rather than piled on one value.

The high AUC and the `0.50` confusion matrix describe different decisions. At `0.50`, boosting misses 7 of 20 failing students (fail recall `0.6500`), which is worse fail recall than logistic regression (`0.7000`) and the forest (`0.7500`). The ranking is strong. The default cutoff is not the cutoff that maximizes fail recall. This project did not store a search over other thresholds, so no other cutoff is reported.

## 12. Imbalance, the small test set, generalization, and the MLP

**Class imbalance.** The training set has 439 pass and 80 fail (`5.49 : 1`). A model can score well on accuracy by predicting Pass often. KNN shows that pattern on the test set: pass recall `0.9636` and fail recall `0.3000` (only 6 of 20 fails caught). Macro F1 and fail recall are the checks that keep the majority class from hiding that miss. Random Forest is the only Phase 5 model with `class_weight="balanced"`. Gradient boosting and the MLP use the default unweighted loss. The decision threshold stays `0.50` for every model.

**Small test set.** Twenty failing students means each fail error moves fail recall by `0.05`. The gap between the forest (`0.7500`, 15/20) and logistic regression (`0.7000`, 14/20) is one student. The gap between logistic regression and boosting or the MLP (`0.6500`, 13/20) is also one student. Those ranks are real on this split. They are fragile. The single `random_state=42` test split is the only held-out evaluation stored for all seven models.

**Overfitting and generalization.** Compare training CV macro F1 with test macro F1, and keep the two numbers labeled.

- Random Forest’s selected CV mean is `0.8698`. Its test macro F1 is `0.7700`, lower by `0.0998`. Depth 10 with 100 trees and balanced weights fit the training folds more optimistically than the untouched test rows. The unlimited-depth forest was already slightly worse in CV (`0.8628`), so the search did avoid the most flexible setting, and a gap to the test set remains.
- Gradient boosting’s selected CV mean is `0.8480` and its test macro F1 is `0.8151`, lower by `0.0329`. Depth 2 was also the best of `{2, 3, 4}` in CV. The shallower trees and the learning rate of `0.1` line up with the smaller drop.
- The single decision tree from Phase 4 (depth 7, test macro F1 `0.7436`, test ROC-AUC `0.7305`) is well below the forest and boosting on ROC-AUC (`0.9123` and `0.9550`). Averaging many trees, or adding them as small corrections, generalizes the grade signal better than one tree on this split.

**MLP.** The training CV macro F1 is `0.6937` with standard deviation `0.0853`. The five fold scores swing from `0.8409` down to `0.6128`. That spread is the largest of the three Phase 5 models. The held-out test macro F1 is `0.7828`, which is `0.0891` above the CV mean, and the test ROC-AUC is `0.9041`. A test score above the CV mean is not evidence that the network beat its training behavior in a stable way. It says the five training folds disagreed, and one 130-row split landed higher than their average. The final fit stopped at iteration `44` with an internal validation score of `0.9615`. That `0.9615` must stay labeled as the early-stopping validation accuracy of the final fit. Reading it as test accuracy, or as macro F1, would overstate the network. On the test confusion matrix the MLP ties boosting on fail recall (`0.6500`) and trails both boosting and logistic regression on macro F1 and ROC-AUC. With 519 training rows, 58 encoded inputs, and about 15% fail labels, a 64-by-32 network has many weights relative to the minority class, which matches the unstable fold scores.

## 13. Scope of the prediction

`G1` and `G2` stay in the 32 input features. Both are grades on the 0–20 scale from the first and second periods. `G3` is used only to define `Pass`, then removed. The models can look at how the student already performed in earlier periods when they estimate the chance of a final pass. Results in this report describe that setting. They do not describe an early-warning model that would have to run before `G1` and `G2` exist.

The source file is the UCI Portuguese-course sample from Gabriel Pereira and Mousinho da Silveira. Nothing in the saved metrics measures performance for Pakistani students, another curriculum, or another grading scale.

## 14. Artifacts this phase added

Phase 5 left the Phase 3 and Phase 4 model files in place and wrote its own outputs:

- `models/random_forest.joblib`
- `models/gradient_boosting.joblib`
- `models/mlp_neural_network.joblib`
- `model_results/ensemble_model_comparison.csv`
- `model_results/ensemble_models_metrics.json`
- `model_results/random_forest_confusion_matrix.png`
- `model_results/gradient_boosting_confusion_matrix.png`
- `model_results/mlp_confusion_matrix.png`

The combined files `all_models_comparison.csv`, `all_models_comparison.png`, and `roc_comparison_all_models.png` contain all seven models. The Phase 3 pair comparison (`model_comparison.csv`, `model_comparison.png`, `roc_comparison.png`) and the Phase 4 pair comparison (`additional_model_comparison.csv`) are unchanged by this documentation step.
