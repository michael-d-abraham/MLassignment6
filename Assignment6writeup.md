# Assignment 6 - Part A: Regularization and Hyperparameter Tuning

## Task 1: Establish a Baseline

I trained a baseline Logistic Regression model using the default settings (C=1.0) from Assignment 5. The model uses the same preprocessing pipeline with median imputation for numeric features and one-hot encoding for categorical features.

**Results:**
- Training PR-AUC: 0.6434
- Validation PR-AUC: 0.6373
- Gap: 0.0061

**Diagnosis:** ACCEPTABLE FIT

The training and validation PR-AUC scores are very close together (gap of only 0.0061). This means the model is generalizing well and not overfitting. The small gap suggests good bias-variance balance. The model isn't memorizing the training data, which is a good sign.

## Task 2: Add Explicit Regularization Control

I used L2 regularization in Logistic Regression, controlled by the C parameter. C is the inverse regularization strength:
- Low C (e.g., 0.01) = more regularization = simpler model
- High C (e.g., 100) = less regularization = more complex model

I tested multiple C values: [0.001, 0.01, 0.1, 1, 10, 100] while keeping everything else fixed (same preprocessing, same random seed, same max_iter).

## Task 3: Validation Curve

I created a validation curve (see `validation_curve.png`) showing how training and validation PR-AUC change as C varies.

**Results:**
| C     | Train PR-AUC | Val PR-AUC | Gap   |
|-------|--------------|------------|-------|
| 0.001 | 0.6314       | 0.6307     | 0.0007|
| 0.01  | 0.6418       | 0.6395     | 0.0023|
| 0.1   | 0.6484       | 0.6429     | 0.0056| ← BEST
| 1.0   | 0.6450       | 0.6392     | 0.0059|
| 10.0  | 0.6439       | 0.6385     | 0.0054|
| 100.0 | 0.6437       | 0.6383     | 0.0054|

**Overfitting Analysis:** No clear overfitting was detected in the tested C range. The validation performance stays relatively stable across all C values, and the gaps between train and validation are all small (under 0.01). This suggests the model is well-regularized across the entire range.

**Chosen C:** 0.1

I chose C=0.1 because it gives the highest validation PR-AUC (0.6429). The train-validation gap is small (0.0056), indicating good generalization. While several C values perform similarly, I chose the lower C value for better regularization, which should help with generalization.

## Task 4: Hyperparameter Search

I ran a small grid search using 5-fold cross-validation over C values [0.01, 0.1, 1, 10]. This is a disciplined search with only 4 values × 5 folds = 20 total fits.

**Grid Search Results:**
| C    | Mean CV PR-AUC | Train PR-AUC |
|------|----------------|--------------|
| 0.01 | 0.6395         | 0.6418       |
| 0.1  | 0.6429         | 0.6484       | ← BEST
| 1.0  | 0.6392         | 0.6450       |
| 10.0 | 0.6385         | 0.6439       |

**Best Setting:** C = 0.1 with CV PR-AUC = 0.6429

**Metric Used:** PR-AUC (Average Precision) - I used this because the dataset is imbalanced (27% churn rate), and PR-AUC is more informative than accuracy for imbalanced data.

**Comparison to Baseline:** The baseline (C=1.0) had CV PR-AUC of 0.6392, while the best (C=0.1) is 0.6429. The improvement is small (+0.0037), suggesting the baseline was already near-optimal.

## Task 5: Final Test Evaluation

I combined the training and validation sets (5634 samples) to train the final models, then evaluated both on the test set (1409 samples). This was the first and only time I used the test set.

**Test Set Results:**

| Metric   | Baseline (C=1.0) | Tuned (C=0.1) | Change   |
|----------|------------------|---------------|----------|
| PR-AUC   | 0.6179           | 0.6169        | -0.0010  |
| Accuracy | 0.7942           | 0.7928        | -0.0014  |
| Precision| 0.6329           | 0.6314        | -0.0015  |
| Recall   | 0.5348           | 0.5267        | -0.0080  |
| F1       | 0.5797           | 0.5743        | -0.0054  |
| ROC-AUC  | 0.8362           | 0.8349        | -0.0013  |

**Did regularization help?** No significant change. The difference in PR-AUC is only -0.0010, which is within the noise level. Regularization tuning didn't meaningfully change performance.

**What does this imply?** The model was already well-regularized. The baseline C=1.0 had good bias-variance balance, and different C values didn't meaningfully change performance. This suggests:
- The dataset is large enough (7043 samples) that default regularization was sufficient
- The signal is strong enough that the model generalizes well without heavy tuning
- The baseline model was already near-optimal

Both models show good performance (PR-AUC > 0.6), indicating the dataset has strong predictive signal. The fact that regularization didn't help much is actually a good sign - it means we didn't have an overfitting problem to begin with.
