# Model Evaluation

## 📚 Overview

Model evaluation is critical for understanding whether a model will perform well in production. It answers fundamental questions:
- Does the model actually work?
- How will it perform on new, unseen data?
- Which model is better?
- What are the model's strengths and weaknesses?

**Why It Matters:**
- Training accuracy ≠ real-world performance
- Easy to fool yourself with biased evaluation
- Wrong metrics lead to wrong decisions
- Directly impacts business outcomes

**Key Principle:**
**Never evaluate on training data!** Always use separate test data.

## 🎯 Classification Metrics

### Confusion Matrix Foundation

All classification metrics derive from the confusion matrix:

|  | Predicted Positive | Predicted Negative |
|---|---|---|
| **Actual Positive** | TP (True Positive) | FN (False Negative) |
| **Actual Negative** | FP (False Positive) | TN (True Negative) |

**Definitions:**
- **TP**: Correctly predicted positive (correct diagnosis of disease)
- **FN**: Missed positive (disease missed, predicted negative)
- **FP**: Incorrectly predicted positive (false alarm)
- **TN**: Correctly predicted negative (correctly identified as healthy)

### 1. Accuracy

**Definition:** Proportion of correct predictions.

$$Accuracy = \frac{TP + TN}{TP + TN + FP + FN}$$

**Interpretation:** Of all predictions, what percentage was correct?

**Example:** 95 out of 100 predictions correct → 95% accuracy

**When to Use:**
- ✓ Balanced classes
- ✓ Equal cost of errors
- ✗ Imbalanced data (misleading)

**Limitations:**
With 99% negative class and 1% positive:
- Model predicting all negatives: 99% accuracy (useless!)
- Doesn't reflect real performance

### 2. Precision

**Definition:** Of predicted positives, how many were actually positive?

$$Precision = \frac{TP}{TP + FP}$$

**Interpretation:** What is the false alarm rate?

**Example:** Spam detection
- Model predicts 10 emails as spam
- 8 are actually spam
- Precision = 8/10 = 80%

**When to Use:**
- ✓ Cost of false positives high (spam filtering: wrongly blocking legitimate email)
- ✓ Want to minimize false alarms
- ✗ False negatives okay

### 3. Recall (Sensitivity)

**Definition:** Of actual positives, how many did we find?

$$Recall = \frac{TP}{TP + FN}$$

**Interpretation:** What is the miss rate?

**Example:** Disease diagnosis
- 100 patients actually have disease
- Model identifies 80
- Recall = 80/100 = 80% (miss 20 patients!)

**When to Use:**
- ✓ Cost of false negatives high (disease diagnosis: missing disease is bad)
- ✓ Want to find all positives
- ✗ False positives okay

### 4. F1-Score

**Definition:** Harmonic mean of precision and recall.

$$F1 = 2 \cdot \frac{Precision \cdot Recall}{Precision + Recall}$$

**Interpretation:** Balanced measure when precision and recall both matter.

**Example:**
- Precision = 80%, Recall = 70%
- F1 = 2 × (0.8 × 0.7) / (0.8 + 0.7) = 1.12 / 1.5 = 74.7%

**Properties:**
- Emphasizes lower value
- If either precision or recall is 0, F1 = 0
- Useful for imbalanced data

**When to Use:**
- ✓ Imbalanced classification
- ✓ Both false positives and false negatives matter
- ✓ Want single metric for comparison

### 5. Specificity

**Definition:** Of actual negatives, how many did we correctly identify?

$$Specificity = \frac{TN}{TN + FP}$$

Complement to recall (which is sensitivity).

**True Negative Rate (TNR)** = Specificity

### 6. ROC Curve (Receiver Operating Characteristic)

**Idea:** Plot True Positive Rate (TPR) vs False Positive Rate (FPR) as threshold varies.

**TPR:** Same as Recall = TP / (TP + FN)

**FPR:** False Positive Rate = FP / (FP + TN) = 1 - Specificity

**How It Works:**
1. For classification, get probability scores (not just labels)
2. Vary decision threshold from 0 to 1
3. At each threshold, compute TPR and FPR
4. Plot points (FPR, TPR)

**Interpretation:**
```
TPR ↑
    │     ╱╱╱
    │   ╱╱   ╱╱
    │ ╱╱   ╱╱   (Perfect)
    │     ╱╱╱ (Good)
    │   ╱  
    │ ╱ (Random)
    └─────────→ FPR
```

**AUC (Area Under Curve):**
- Perfect classifier: AUC = 1.0
- Random classifier: AUC = 0.5
- Worse than random: AUC < 0.5

**Interpretation of AUC:**
Probability that model ranks random positive higher than random negative.

**When to Use:**
- ✓ Imbalanced data
- ✓ Care about all thresholds
- ✓ Want to visualize trade-off
- ✓ Need single number comparison (AUC)

#### Example

```python
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

# Get probability predictions
y_proba = model.predict_proba(X_test)[:, 1]

# Compute ROC curve
fpr, tpr, thresholds = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)

# Plot
plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.3f}')
plt.plot([0, 1], [0, 1], 'k--', label='Random')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend()
plt.show()
```

### 7. Precision-Recall Curve

**Alternative to ROC**, especially for imbalanced data.

**Plot:** Precision vs Recall as threshold varies.

**Why Better for Imbalanced?**
- ROC uses TNR, which is always high when negatives dominant
- PR curve focuses on positive class performance

**Area Under PR Curve (AUC-PR):**
- Like AUC, but uses precision-recall space
- More sensitive to imbalance

### 8. Metrics Summary

| Metric | Formula | Interpretation | Best For |
|--------|---------|-----------------|----------|
| Accuracy | (TP+TN)/(TP+TN+FP+FN) | % correct | Balanced data |
| Precision | TP/(TP+FP) | False alarm rate | Minimize false positives |
| Recall | TP/(TP+FN) | Miss rate | Minimize false negatives |
| Specificity | TN/(TN+FP) | True negative rate | Complement to recall |
| F1-Score | 2PR/(P+R) | Balanced P+R | Imbalanced, both matter |
| AUC-ROC | Area under ROC | Rank probability | Imbalanced, visualize |
| AUC-PR | Area under PR | Same as AUC-ROC | Severe imbalance |

---

## 📈 Regression Metrics

### 1. Mean Squared Error (MSE)

**Definition:** Average of squared prediction errors.

$$MSE = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2$$

**Interpretation:** Penalizes large errors more (squared).

**Example:**
- Predictions: [1, 2, 3], Actual: [1.1, 1.9, 3.5]
- Errors: [0.1, 0.1, 0.5]
- Squared errors: [0.01, 0.01, 0.25]
- MSE = 0.27/3 = 0.09

**Properties:**
- ✓ Mathematically convenient (differentiable)
- ✓ Penalizes outliers
- ✗ Units are squared (hard to interpret)
- ✗ Sensitive to scale

### 2. Root Mean Squared Error (RMSE)

**Definition:** Square root of MSE.

$$RMSE = \sqrt{MSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}$$

**Interpretation:** Average prediction error in original units.

**Example (continued):**
- RMSE = √0.09 = 0.3

**Properties:**
- ✓ Same units as target variable (interpretable)
- ✓ Common baseline metric
- ✗ Sensitive to outliers (squared term)

**When to Use:**
- ✓ Standard regression metric
- ✓ When outliers should be penalized
- ✗ When robustness to outliers needed

### 3. Mean Absolute Error (MAE)

**Definition:** Average of absolute prediction errors.

$$MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|$$

**Interpretation:** Average prediction error magnitude.

**Example (continued):**
- MAE = (0.1 + 0.1 + 0.5)/3 = 0.233

**Properties:**
- ✓ Interpretable (same units as target)
- ✓ Robust to outliers (no squaring)
- ✗ Not differentiable at 0

**RMSE vs MAE:**

| Metric | Outlier Sensitivity | Differentiability | Interpretation |
|--------|-------------------|------------------|-----------------|
| RMSE | High (penalizes outliers) | Yes | Average error magnitude |
| MAE | Low (robust) | No (at 0) | Median-like |

**When to Use:**
- ✓ Outliers present
- ✓ Want robust metric
- ✓ When large errors and small errors equally bad

### 4. R² Score (Coefficient of Determination)

**Definition:** Proportion of variance explained by model.

$$R^2 = 1 - \frac{SS_{res}}{SS_{tot}} = 1 - \frac{\sum(y_i - \hat{y}_i)^2}{\sum(y_i - \bar{y})^2}$$

Where:
- $SS_{res}$ = residual sum of squares (prediction error)
- $SS_{tot}$ = total sum of squares (baseline variance)
- $\bar{y}$ = mean of actual values

**Interpretation:**
- R² = 1: Perfect predictions
- R² = 0: Model no better than predicting mean
- R² < 0: Model worse than baseline

**Example:**
- Data variance: 10
- Model residual: 4
- R² = 1 - 4/10 = 0.6 (60% variance explained)

**Properties:**
- ✓ Normalized (0-1 for good models)
- ✓ Interpretable percentage
- ✗ Doesn't penalize overfitting (use adjusted R²)

**Adjusted R²:**

$$R^2_{adj} = 1 - \frac{(1-R^2)(n-1)}{n-p-1}$$

Where p = number of features.

Penalizes adding features; use for model comparison.

**When to Use:**
- ✓ Compare regression models
- ✓ Quick performance assessment
- ✓ Relative performance measure

### 5. Mean Absolute Percentage Error (MAPE)

**Definition:** Average percentage error.

$$MAPE = \frac{1}{n}\sum_{i=1}^{n}\left|\frac{y_i - \hat{y}_i}{y_i}\right| \times 100$$

**Interpretation:** Average percentage deviation from actual.

**Example:** If MAPE = 10%, predictions off by 10% on average.

**Properties:**
- ✓ Scale-independent (percentage)
- ✓ Interpretable
- ✗ Undefined when $y_i = 0$
- ✗ Asymmetric (overestimate penalized differently)

**When to Use:**
- ✓ When percentage error matters (sales, demand)
- ✓ Need scale-independent metric
- ✗ Zero values in target

---

## 🔄 Cross-Validation

**Problem:** Single train-test split gives noisy performance estimate.

**Solution:** Cross-validation uses multiple splits.

### K-Fold Cross-Validation

**How It Works:**

1. Split data into K folds (typically K=5 or 10)
2. For each fold:
   - Use fold as test set
   - Use other K-1 folds as train set
   - Train model and evaluate
3. Average K scores for final estimate

**Visualization (K=5):**
```
Original Data: [1 2 3 4 5 6 7 8 9 10]

Fold 1: train=[2,3,4,5,6,7,8,9,10], test=[1]
Fold 2: train=[1,3,4,5,6,7,8,9,10], test=[2]
Fold 3: train=[1,2,4,5,6,7,8,9,10], test=[3]
Fold 4: train=[1,2,3,5,6,7,8,9,10], test=[4]
Fold 5: train=[1,2,3,4,6,7,8,9,10], test=[5]

Final Score = average(Score1, Score2, ..., Score5)
```

**Benefits:**
- ✓ Better estimates (uses all data)
- ✓ Detects overfitting (train vs CV gap)
- ✓ Stable metric
- ✓ Standard evaluation practice

**Limitations:**
- ✗ K times slower than single split
- ✗ Requires K=30+ for very small data

#### Stratified K-Fold

**For classification with imbalanced classes**, maintain class distribution in each fold.

**How It Differs:**
- Regular K-fold: Random split (class distribution may vary per fold)
- Stratified: Each fold has same class ratio as original data

**Example (Class ratio 30% positive):**
```
Regular K-fold: Fold 1 might be 20% positive, Fold 2 might be 40%
Stratified K-fold: All folds are ~30% positive
```

#### Time Series Cross-Validation

**For temporal data**, can't randomly shuffle (violates temporal order).

**Walk-Forward Validation:**
```
Data: [1 2 3 4 5 6 7 8 9 10] (time increases)

Split 1: train=[1,2,3,4], test=[5,6]
Split 2: train=[1,2,3,4,5,6], test=[7,8]
Split 3: train=[1,2,3,4,5,6,7,8], test=[9,10]
```

Training set grows over time, test set always future of training.

### Leave-One-Out Cross-Validation (LOOCV)

**Extreme case: K = number of samples**

1. For each sample:
   - Train on all other samples
   - Test on that one sample
2. Average results

**Properties:**
- ✓ Unbiased estimate
- ✓ Uses maximum data for training
- ✗ Computationally expensive (n models!)
- ✗ High variance

**Use Case:** Very small datasets where every sample matters.

### Cross-Validation Implementation

```python
from sklearn.model_selection import cross_val_score, KFold, StratifiedKFold

# Basic K-fold
scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
print(f"Scores: {scores}")
print(f"Mean: {scores.mean():.3f} (+/- {scores.std():.3f})")

# For classification
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=skf, scoring='f1')

# Manual K-fold for more control
from sklearn.model_selection import cross_validate

cv_results = cross_validate(model, X, y, cv=5, 
                            scoring=['accuracy', 'precision', 'recall'],
                            return_train_score=True)
```

---

## ⚖️ Bias-Variance Trade-off

### Core Concepts

**Error = Bias² + Variance + Irreducible Error**

**Bias:** Error from oversimplified model
- High bias = model misses true relationship (underfitting)
- Examples: Linear model on non-linear data, shallow decision tree

**Variance:** Model's sensitivity to training data
- High variance = model changes a lot with different data (overfitting)
- Examples: Very deep decision tree, high-degree polynomial

**Irreducible Error:** Noise in data we can't reduce

### Visualization

```
Error vs Model Complexity

Error ↑
     │     ╱╲
     │    ╱  ╲
     │   ╱    ╲
     │  ╱      ╲
     │ ╱        ╲
     │╱          ╲___________
     └─────────────────────→ Complexity
       Underfitting  ↑ Overfitting
                  Sweet spot
     
     ─ Bias (decreases)
     ─ Variance (increases)  
     ─ Total Error
```

### Bias and Variance in Practice

**Underfitting (High Bias, Low Variance):**
- Training error ≈ Test error (both high)
- Model too simple
- Solution: More complex model, more features

**Good Fit (Balanced):**
- Training error low, test error similar
- Model complexity just right

**Overfitting (Low Bias, High Variance):**
- Training error << test error (big gap)
- Model too complex
- Solution: Simpler model, regularization, more data

### Diagnosing the Problem

```python
import matplotlib.pyplot as plt
from sklearn.model_selection import learning_curve

# Generate learning curve
train_sizes, train_scores, val_scores = learning_curve(
    model, X, y, cv=5, n_jobs=-1,
    train_sizes=np.linspace(0.1, 1.0, 10)
)

# Plot
plt.plot(train_sizes, train_scores.mean(axis=1), label='Train', marker='o')
plt.plot(train_sizes, val_scores.mean(axis=1), label='Val', marker='o')
plt.xlabel('Training Set Size')
plt.ylabel('Score')
plt.legend()
plt.show()

# Interpretation:
# Both low: Underfitting (add complexity)
# Train high, val low: Overfitting (reduce complexity)
# Both high: Good fit
```

### Bias-Variance in Different Models

| Model | Bias | Variance | Use Case |
|-------|------|----------|----------|
| Linear Regression | High | Low | Linear data |
| Decision Tree (deep) | Low | High | Complex data but risk overfitting |
| Random Forest | Low | Low | Robust, general purpose |
| KNN (K=1) | Low | High | Local structure but overfits |
| KNN (K=n) | High | Low | Too smoothed, underfits |

---

## 📊 Choosing the Right Metric

### Decision Framework

**For Classification:**

1. **Balanced data, equal cost of errors?**
   - Use: Accuracy, F1-score

2. **Imbalanced data?**
   - Use: Precision, Recall, F1, AUC-ROC, AUC-PR

3. **Minimize false positives?**
   - Use: Precision

4. **Minimize false negatives?**
   - Use: Recall

5. **Visualize threshold trade-off?**
   - Use: ROC or Precision-Recall curve

**For Regression:**

1. **Penalize large errors heavily?**
   - Use: RMSE, MSE

2. **Robust to outliers?**
   - Use: MAE

3. **Percentage error matters?**
   - Use: MAPE

4. **Compare models with different scales?**
   - Use: R²

5. **Interpretability key?**
   - Use: MAE or MAPE

---

## 💡 Interview Questions

### Conceptual Questions

**1. What's the difference between accuracy and F1-score? When would you use each?**

*Good Answer:*
"Accuracy = (TP+TN)/total, measures % correct predictions. F1-score = 2×(precision×recall)/(precision+recall), harmonic mean balancing false positives and false negatives.

Use accuracy when:
- Classes balanced
- Cost of false positives ≈ false negatives
- Easy-to-understand metric needed

Use F1-score when:
- Imbalanced classes
- Both false positives and false negatives costly
- Want single metric for comparison

Example: In 99% negative, 1% positive data, model predicting all negatives gets 99% accuracy but 0% F1-score, correctly reflecting uselessness."

**2. Explain the ROC curve and AUC. Why is it useful for imbalanced data?**

*Good Answer:*
"ROC (Receiver Operating Characteristic) plots True Positive Rate (sensitivity) vs False Positive Rate (1-specificity) as decision threshold varies.

AUC (Area Under Curve) is probability that model ranks random positive higher than random negative. Values:
- 1.0 = perfect classifier
- 0.5 = random guessing
- <0.5 = worse than random

Why useful for imbalanced data:
- Accuracy is misleading when negatives dominant (TNR always high)
- ROC uses both TPR (positive rate) and FPR (negative rate)
- Shows model's ability to distinguish classes at all thresholds
- Better than accuracy for imbalanced problems

Alternative for severe imbalance: Precision-Recall curve (AUC-PR)"

**3. What is the bias-variance trade-off?**

*Good Answer:*
"Total error = Bias² + Variance + Irreducible Error

Bias: Error from oversimplified model (doesn't learn true relationship)
- High bias = underfitting (model too simple)
- Example: Linear model on non-linear data

Variance: Error from overfitting to training data specifics
- High variance = overfit (model memorizes noise)
- Example: Very deep decision tree

Trade-off:
- Simple models: high bias, low variance
- Complex models: low bias, high variance

Goal: Find sweet spot minimizing total error.

Detection:
- High bias: Training and test error both high
- High variance: Large gap between training and test error
- Good fit: Both low and similar"

**4. Why should we use cross-validation instead of a single train-test split?**

*Good Answer:*
"Single train-test split problems:
- Noisy estimate (depends on particular split)
- Doesn't use all data for training (lose information)
- May get unlucky split (e.g., all hard samples in test)

Cross-validation benefits:
- Better estimate: Multiple splits average out noise
- Uses all data: Each sample used for training and testing
- Stable: Standard practice, reproducible results
- Detects overfitting: Compare train vs validation scores in each fold

Implementation (K-fold):
1. Split data into K folds
2. For each fold: train on K-1, test on 1
3. Average K scores

More folds = better estimate but slower. Typical K=5 or 10."

**5. You have imbalanced data (90% negative, 10% positive). How would you evaluate your classification model?**

*Good Answer:*
"Single metric insufficient. Use combination:

1. Accuracy: Useless (model predicting all negative gets 90%)

2. Precision: Of predicted positives, how many correct?
   - Important for: Spam filtering (don't want false alarms)

3. Recall: Of actual positives, how many found?
   - Important for: Disease diagnosis (don't want to miss patients)

4. F1-Score: Balances precision and recall
   - Better than accuracy for imbalanced data

5. AUC-ROC: Rank probability across all thresholds
   - Unaffected by class imbalance

6. AUC-PR: For severe imbalance, better than AUC-ROC
   - Focuses on positive class performance

Best practice:
- Use stratified K-fold (maintain class ratio in each fold)
- Report: Precision, Recall, F1, AUC-ROC
- Plot: ROC curve or Precision-Recall curve
- Choose threshold based on business requirements"

### Implementation Questions

**6. Implement confusion matrix and compute precision/recall.**

*Good Answer (Python):*
```python
import numpy as np

def confusion_matrix(y_true, y_pred):
    """Compute 2x2 confusion matrix"""
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    tn = np.sum((y_pred == 0) & (y_true == 0))
    return np.array([[tn, fp], [fn, tp]])

def metrics(y_true, y_pred):
    """Compute classification metrics"""
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    tn = np.sum((y_pred == 0) & (y_true == 0))
    
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }

# Example
y_true = [0, 1, 1, 0, 1]
y_pred = [0, 1, 0, 0, 1]
print(metrics(y_true, y_pred))
```

**7. Write code for stratified K-fold cross-validation.**

*Good Answer:*
```python
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

# Stratified K-fold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

scores = []
for train_idx, test_idx in skf.split(X, y):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    
    # Train
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    score = f1_score(y_test, y_pred)
    scores.append(score)

# Results
print(f"Scores: {scores}")
print(f"Mean F1: {np.mean(scores):.3f} (+/- {np.std(scores):.3f})")
```

**8. Create a learning curve to diagnose bias vs variance.**

*Good Answer:*
```python
from sklearn.model_selection import learning_curve
import numpy as np
import matplotlib.pyplot as plt

def plot_learning_curve(model, X, y, cv=5):
    """Plot learning curve to diagnose overfitting"""
    
    # Generate learning curve
    train_sizes, train_scores, val_scores = learning_curve(
        model, X, y, cv=cv, n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 10),
        scoring='f1'
    )
    
    # Compute mean and std
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)
    
    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes, train_mean, label='Train', marker='o')
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.2)
    
    plt.plot(train_sizes, val_mean, label='Validation', marker='s')
    plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.2)
    
    plt.xlabel('Training Set Size')
    plt.ylabel('F1 Score')
    plt.title('Learning Curve')
    plt.legend()
    plt.grid(True)
    plt.show()
    
    # Diagnose
    final_train = train_mean[-1]
    final_val = val_mean[-1]
    gap = final_train - final_val
    
    if final_train < 0.7 and final_val < 0.7:
        print("Underfitting: Both scores low. Increase model complexity.")
    elif gap > 0.1:
        print("Overfitting: Large train-val gap. Reduce complexity or add data.")
    else:
        print("Good fit: Scores similar and reasonable.")

# Usage
plot_learning_curve(model, X, y, cv=5)
```

---

## ✅ Key Takeaways

1. **Never Evaluate on Training Data**: Always use held-out test set or cross-validation

2. **Confusion Matrix**: Foundation for all classification metrics; understand TP, FP, TN, FN

3. **Accuracy**: % correct; only use with balanced data

4. **Precision vs Recall**: Trade-off based on false positive vs false negative cost

5. **F1-Score**: Single balanced metric for imbalanced classification

6. **AUC-ROC**: Plots TPR vs FPR; robust to imbalance; visualizes threshold trade-off

7. **Regression Metrics**: RMSE for outlier sensitivity, MAE for robustness, R² for variance explained

8. **Cross-Validation**: Multiple train-test splits → better performance estimates

9. **Stratified K-Fold**: Maintains class distribution; essential for imbalanced classification

10. **Bias-Variance**: Error = Bias² + Variance; underfitting vs overfitting trade-off

11. **Learning Curves**: Visualize bias vs variance; diagnose model problems

12. **Choose Metrics Wisely**: Different metrics for different problems; use multiple metrics

13. **Class Imbalance**: Accuracy misleading; use F1, AUC-ROC, AUC-PR, precision/recall

14. **Model Comparison**: Use same metric and same cross-validation split scheme

15. **Domain Knowledge**: Business requirements (cost of errors) should guide metric choice

---

[← Back to Machine Learning](./README.md)
