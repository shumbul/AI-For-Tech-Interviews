# Ensemble Methods

## 📚 Overview

Ensemble methods combine multiple models to achieve better predictive performance than any single model alone.

**Core Principle:**
"Wisdom of the crowd" - collectively, diverse models often outperform individual models.

**Why It Works:**
- Different models make different mistakes
- Combining reduces both bias and variance
- Captures different aspects of data
- Achieves state-of-the-art performance

**Key Insight:**
For ensemble to work, models must be **diverse** but **reasonably accurate**.

$$\text{Ensemble Error} \approx \text{Diversity} + \text{Average Individual Error}$$

**Examples:**
- Random Forest: Ensemble of decision trees
- Gradient Boosting: Boosted decision trees (XGBoost, LightGBM)
- Voting: Combine logistic regression, SVM, random forest
- Neural Network Ensemble: Train multiple NNs, average predictions

**When to Use:**
- ✓ Need maximum accuracy
- ✓ Have computational resources
- ✓ Want robustness
- ✗ Need fast inference (multiple models slower)
- ✗ Need interpretability (ensemble harder to explain)

## 🔀 Bagging (Bootstrap Aggregating)

**Idea:** Train multiple models on different random samples of data, average predictions.

### How It Works

1. **Bootstrap Sampling:**
   - Create M samples by randomly sampling with replacement from training data
   - Each sample has same size as original but different composition

2. **Train Models:**
   - Train separate model on each bootstrap sample
   - Models are independent

3. **Aggregate:**
   - **Classification:** Majority vote or average probabilities
   - **Regression:** Average predictions

### Why It Works

**Variance Reduction:**

If we have M independent models with variance $\sigma^2$:
$$Var(\text{ensemble}) = \frac{\sigma^2}{M}$$

Averaging M independent predictions reduces variance by factor of M.

**Assumption:** Models must be somewhat independent. Different training data → different models.

### Bootstrap Intuition

```
Original Data: [1, 2, 3, 4, 5]

Bootstrap Sample 1: [2, 3, 3, 5, 1] (with replacement)
Bootstrap Sample 2: [1, 1, 4, 2, 5] (different composition)
Bootstrap Sample 3: [3, 3, 4, 4, 5] (different composition)
```

Some samples appear multiple times, others not at all. This variation creates diverse models.

### Out-of-Bag (OOB) Error

**Key Advantage:**
For each sample, ~36.8% of samples are left out of bootstrap (not sampled).

Can use these out-of-bag samples as validation set without separate test split!

```python
# OOB error estimation (no external test set needed!)
oob_score = rf.oob_score_
```

**Mathematical:**
Probability sample is NOT selected in bootstrap:
$$P(\text{not selected}) = \left(1 - \frac{1}{n}\right)^n \approx e^{-1} \approx 0.368$$

### Pros & Cons

| Aspect | Pros | Cons |
|--------|------|------|
| Variance | ✓ Reduces variance | - |
| Bias | - Doesn't reduce bias | Single model variance might be high |
| Speed | ✗ M times slower | - |
| Parallelizable | ✓ Easy to parallelize | - |
| OOB Error | ✓ Built-in validation | - |
| Diversity | ✓ Different samples → diverse | Models still similar |

### Random Forest (Bagging + Random Features)

**Extension of Bagging:**
Additionally, at each split, only consider random subset of features.

Two sources of diversity:
1. Different bootstrap samples
2. Different feature subsets

```python
from sklearn.ensemble import RandomForestClassifier

# Bagging parameters
rf = RandomForestClassifier(
    n_estimators=100,      # M bootstrap samples
    max_depth=10,          # Individual tree depth
    min_samples_split=10,  # Minimum to split
    max_features='sqrt'    # Random feature subset (sqrt(d))
)

rf.fit(X_train, y_train)
predictions = rf.predict(X_test)

# OOB score (built-in validation)
print(f"OOB Score: {rf.oob_score_:.4f}")

# Feature importance
importance = rf.feature_importances_
```

**Parameters to Tune:**

| Parameter | Effect | Typical Range |
|-----------|--------|---------------|
| n_estimators | More trees = better | 100-1000 |
| max_depth | Tree depth; deeper = overfit | 5-20 |
| max_features | Features per split; lower = more diversity | √d, log d |
| min_samples_split | Minimum to split; higher = simpler trees | 2-20 |

---

## 🚀 Boosting

**Idea:** Sequentially train models, each focusing on examples the previous failed on.

**Key Difference from Bagging:**
- Bagging: Parallel, models independent
- Boosting: Sequential, models build on previous

### How It Works

1. **Initialize:** Equal weight for all training examples
2. **Train Model 1:** On all data
3. **Update Weights:** Increase weight of misclassified examples
4. **Train Model 2:** Focuses on hard examples (high weights)
5. **Update Weights:** Again increase weight of newly misclassified
6. **Train Model 3:** On even harder examples
7. **Aggregate:** Weighted combination (good models have higher weight)

**Intuition:**
Like focusing studying on the topics you struggle with.

### AdaBoost (Adaptive Boosting)

**Algorithm:**

Initialize: $w_i = \frac{1}{n}$ for all samples

For iteration $t = 1, 2, ..., M$:

1. **Train weak learner:**
   $$h_t = \text{train\_model}(X, y, \text{weights}=w)$$

2. **Compute weighted error:**
   $$\epsilon_t = \sum_{i: h_t(x_i) \neq y_i} w_i$$

3. **Compute model weight:**
   $$\alpha_t = \frac{1}{2} \ln\left(\frac{1 - \epsilon_t}{\epsilon_t}\right)$$

   - Good models ($\epsilon_t$ low): high $\alpha_t$
   - Bad models ($\epsilon_t$ high): low $\alpha_t$

4. **Update sample weights:**
   $$w_i := w_i \cdot \exp(-\alpha_t y_i h_t(x_i))$$

   - Misclassified: weight increases
   - Correctly classified: weight decreases

5. **Normalize:** $w := w / \sum w$

**Final Prediction:**
$$H(x) = \text{sign}\left(\sum_{t=1}^{M} \alpha_t h_t(x)\right)$$

Weighted majority vote of all models.

### Gradient Boosting

**More General Framework:**

Instead of explicit weight updates, fit each new model to **residuals** (errors) of previous models.

**Algorithm:**

1. Initialize: $f_0(x) = \text{mean}(y)$
2. For iteration $t = 1, ..., M$:
   - Compute residuals: $r_i = y_i - f_{t-1}(x_i)$
   - Train model on residuals: $h_t = \text{train}(X, r)$
   - Update: $f_t(x) = f_{t-1}(x) + \eta h_t(x)$
   
   Where $\eta$ is learning rate (typically 0.01-0.1).

**Intuition:**
Each model tries to correct previous model's mistakes (residuals).

**Mathematical:**
Optimize predictions sequentially:
$$\min \sum L(y_i, f_t(x_i)) = \sum L(y_i, f_{t-1}(x_i) + h_t(x_i))$$

### XGBoost, LightGBM, CatBoost

**Modern Implementations:**

**XGBoost (Extreme Gradient Boosting):**
- Optimized gradient boosting
- Handles sparse data well
- Feature importance
- Fast training
- Standard in Kaggle

```python
from xgboost import XGBClassifier

model = XGBClassifier(
    n_estimators=100,      # Number of boosting rounds
    learning_rate=0.1,     # Eta: shrinkage (lower = more robust)
    max_depth=5,           # Tree depth (shallow trees for boosting)
    min_child_weight=1,    # Minimum leaf weight
    gamma=0,               # Regularization
    subsample=0.8,         # Row sampling (for variance reduction)
    colsample_bytree=0.8   # Column sampling (random features)
)

model.fit(X_train, y_train, eval_set=[(X_val, y_val)], early_stopping_rounds=10)
predictions = model.predict(X_test)

# Feature importance
importances = model.feature_importances_
```

**LightGBM (Light Gradient Boosting Machine):**
- Faster than XGBoost
- Lower memory usage
- Leaf-wise tree growth (vs level-wise)
- Better for large datasets

```python
from lightgbm import LGBMClassifier

model = LGBMClassifier(
    n_estimators=100,
    learning_rate=0.1,
    num_leaves=31,         # Max leaves in tree
    max_depth=5,
    feature_fraction=0.8   # Random features
)

model.fit(X_train, y_train)
```

**CatBoost (Categorical Boosting):**
- Excellent handling of categorical features (no encoding needed)
- Reduces overfitting
- Less hyperparameter tuning needed

```python
from catboost import CatBoostClassifier

model = CatBoostClassifier(
    iterations=100,
    learning_rate=0.1,
    depth=5,
    cat_features=['category1', 'category2']  # Specify categorical
)

model.fit(X_train, y_train)
```

### Boosting Trade-offs

| Aspect | Pros | Cons |
|--------|------|------|
| Accuracy | ✓ Often best accuracy | - |
| Variance | ✓ Reduces variance | - |
| Bias | ✓ Reduces bias | - |
| Speed | ✗ Sequential training | Can't parallelize |
| Overfitting | ✗ Risk with too many rounds | Early stopping helps |
| Interpretability | - | Hard to interpret sequence |
| Parameters | ✗ Many to tune | Learning rate, depth, rounds, etc. |

### Boosting vs Bagging

| Aspect | Bagging | Boosting |
|--------|---------|----------|
| Model Training | Parallel | Sequential |
| Independence | Independent | Dependent |
| Variance | ↓ Reduces | ↓ Reduces (more) |
| Bias | → Same | ↓ Reduces |
| Overfitting | Less prone | More prone (needs monitoring) |
| Speed | Faster (parallel) | Slower (sequential) |
| Weak Learners | Any learner | Weak learners preferred |

---

## 🔗 Stacking

**Idea:** Train multiple models, then train a meta-model to combine their predictions.

### How It Works

**Level 0 (Base Models):**
Train diverse models:
- Logistic Regression
- Random Forest
- SVM
- Neural Network

**Level 1 (Meta-Model):**
Train model to predict target from base model predictions.

### Architecture

```
                    ┌─ Logistic Regression ─┐
                    │                       ├─ Predictions (features)
X_train ──────────┼─ Random Forest ────────┼──→ Meta-model ──→ Final Prediction
                    │                       │
                    └─ SVM ────────────────┘

Example:
Base Models give: [0.7, 0.8, 0.6] (logistic, RF, SVM predictions)
Meta-Model learns: These 3 predictions → final prediction
```

### Algorithm

**Step 1: Train Base Models**
```python
models = [
    LogisticRegression(),
    RandomForestClassifier(),
    SVC(probability=True)
]

for model in models:
    model.fit(X_train, y_train)
```

**Step 2: Generate Meta-Features**
```python
# Get predictions from base models
meta_features = []
for model in models:
    pred = model.predict_proba(X_train)[:, 1]  # Class 1 probability
    meta_features.append(pred)

X_meta = np.column_stack(meta_features)  # Shape: (n_samples, 3)
```

**Step 3: Train Meta-Model**
```python
meta_model = LogisticRegression()
meta_model.fit(X_meta, y_train)
```

**Step 4: Predict**
```python
# Get base model predictions on test data
meta_test = []
for model in models:
    pred = model.predict_proba(X_test)[:, 1]
    meta_test.append(pred)

X_meta_test = np.column_stack(meta_test)

# Final prediction
final_pred = meta_model.predict(X_meta_test)
```

### Cross-Validation for Stacking

**Problem:** If we train base models on full data, meta-model trains on in-sample predictions (overfits).

**Solution:** K-fold cross-validation

```python
from sklearn.model_selection import cross_val_predict

# Generate meta-features via cross-validation
meta_features = np.zeros((X_train.shape[0], len(models)))

for i, model in enumerate(models):
    # Use cross-validation predictions
    pred = cross_val_predict(model, X_train, y_train, cv=5, method='predict_proba')
    meta_features[:, i] = pred[:, 1]

# Train meta-model on CV-generated features
meta_model = LogisticRegression()
meta_model.fit(meta_features, y_train)

# Final step: retrain base models on full data for test predictions
for i, model in enumerate(models):
    model.fit(X_train, y_train)
```

### Pros & Cons

| Aspect | Pros | Cons |
|--------|------|------|
| Performance | ✓ Often best accuracy | - |
| Flexibility | ✓ Any base models | - |
| Insight | ✓ Learn what models work | ✗ Complex, hard to interpret |
| Speed | ✗ Slow (train M+1 models) | - |
| Data | ✗ Needs enough data | Multiple models risk overfitting |
| CV Handling | - Needs proper CV strategy | - |

### When to Use Stacking

- ✓ Maximum accuracy needed (Kaggle competitions)
- ✓ Multiple diverse models available
- ✓ Sufficient data
- ✓ Interpretability not critical
- ✗ Need fast inference
- ✗ Limited data or computational resources

---

## 🗳️ Voting & Averaging

**Simple Ensemble Approaches**

### Voting

**Hard Voting:** Majority vote (classification)
```python
from sklearn.ensemble import VotingClassifier

ensemble = VotingClassifier(
    estimators=[
        ('lr', LogisticRegression()),
        ('rf', RandomForestClassifier()),
        ('svm', SVC())
    ],
    voting='hard'  # Majority vote
)

ensemble.fit(X_train, y_train)
predictions = ensemble.predict(X_test)
```

**Soft Voting:** Average probabilities (better)
```python
ensemble = VotingClassifier(
    estimators=[
        ('lr', LogisticRegression()),
        ('rf', RandomForestClassifier()),
        ('svm', SVC(probability=True))
    ],
    voting='soft'  # Average probabilities
)
```

### Weighted Average

**Give more weight to better models:**

```python
# Compute validation scores for each model
val_scores = []
for model in models:
    score = cross_val_score(model, X_train, y_train, cv=5).mean()
    val_scores.append(score)

# Normalize scores to weights
weights = np.array(val_scores) / sum(val_scores)

# Weighted average prediction
pred = sum(w * m.predict_proba(X_test)[:, 1] 
           for w, m in zip(weights, models))
predictions = (pred > 0.5).astype(int)
```

---

## 📊 Ensemble Comparison

| Method | Type | Training | Accuracy | Interpretability | Use Case |
|--------|------|----------|----------|------------------|----------|
| Random Forest | Bagging | Parallel | ⭐⭐⭐⭐ | ⭐⭐⭐ | General purpose |
| AdaBoost | Boosting | Sequential | ⭐⭐⭐⭐ | ⭐⭐ | Balanced, interpretability |
| Gradient Boosting | Boosting | Sequential | ⭐⭐⭐⭐⭐ | ⭐ | Max accuracy needed |
| XGBoost | Boosting | Sequential | ⭐⭐⭐⭐⭐ | ⭐ | Kaggle, production |
| LightGBM | Boosting | Sequential | ⭐⭐⭐⭐⭐ | ⭐ | Large datasets |
| Stacking | Meta | Sequential | ⭐⭐⭐⭐⭐ | ⭐ | Competition, max accuracy |
| Voting | Meta | Parallel | ⭐⭐⭐⭐ | ⭐⭐ | Simple, quick |

---

## 💡 Interview Questions

### Conceptual Questions

**1. Explain bagging and why it works.**

*Good Answer:*
"Bagging (Bootstrap Aggregating) trains multiple models on different random samples (with replacement) of training data, then averages predictions.

Why it works:
- Creates diverse models by sampling with replacement
- Averaging independent predictions reduces variance
- If models have variance σ², ensemble has variance σ²/M (M = number of models)
- Doesn't reduce bias, but reduces high variance

Key insight: Diversity is critical. If models make same mistakes, averaging doesn't help.

Example: Random Forest is bagging + random features
```python
Variance reduction: σ²/M where M = number of trees
Increasing from 10 to 100 trees: variance ÷ 10
```

Applications:
- Random Forest
- Bootstrap aggregating
- Dropout in neural networks (sampled neurons)"

**2. What's the difference between bagging and boosting?**

*Good Answer:*
"Bagging (parallel):
- Train models independently on bootstrap samples
- Models are unaware of each other
- Reduces variance
- Examples: Random Forest

Boosting (sequential):
- Train models sequentially, each on examples previous failed on
- Models build on each other
- Focuses on hard examples
- Reduces both bias and variance
- Examples: AdaBoost, XGBoost, LightGBM

Comparison:
- Bagging: Variance reduction (models independent)
- Boosting: Bias + variance reduction (sequential, adaptive)
- Bagging: Parallelizable (faster)
- Boosting: Sequential (slower)
- Bagging: Less prone to overfitting
- Boosting: Risk of overfitting (needs monitoring)

When to use:
- Bagging: When you have high variance model (deep trees)
- Boosting: When you need best possible accuracy"

**3. How does XGBoost improve on gradient boosting?**

*Good Answer:*
"XGBoost optimizations over vanilla gradient boosting:

1. **Regularization:**
   - L1/L2 penalties on weights
   - Tree pruning with complexity penalty
   - Prevents overfitting

2. **Handling Missing Values:**
   - Learns which direction to send missing values
   - No need to impute

3. **Sparsity Awareness:**
   - Efficient handling of sparse data
   - Skips missing values in split finding

4. **Column (Feature) Subsampling:**
   - Random features per tree (like Random Forest)
   - Reduces variance, prevents overfitting

5. **Parallel Tree Boosting:**
   - Parallelizes feature split finding
   - Much faster than sequential GB

6. **Cache-Aware Access:**
   - Optimized for modern CPUs
   - Fast in practice

7. **Built-in Cross-Validation:**
   - Early stopping monitoring
   - Prevent overfitting automatically

Result: XGBoost often outperforms vanilla GB and is much faster."

**4. When would you use stacking vs simpler ensembles?**

*Good Answer:*
"Stacking trains a meta-model to combine base model predictions. More complex than voting/averaging.

Use Stacking when:
- ✓ Maximum accuracy absolutely needed
- ✓ Have time/resources for complex model
- ✓ Kaggle competition or critical application
- ✓ Multiple diverse models available
- ✓ Enough data (risk of overfitting with stacking)

Use Simpler Ensembles (voting/averaging) when:
- ✓ Accuracy sufficient (not max needed)
- ✓ Need fast training/inference
- ✓ Limited data
- ✓ Interpretability important
- ✓ Production constraints (memory, latency)

Example:
- Kaggle: Use stacking (accuracy > speed)
- Production system: Use voting/Random Forest (balance)
- Quick baseline: Use voting

Key requirement for stacking: Proper cross-validation to avoid overfitting on meta-features."

**5. Explain how early stopping prevents boosting overfitting.**

*Good Answer:*
"Boosting risk: With too many iterations, model overfits.
- Training error keeps decreasing
- Validation error increases after some point
- Model memorizes training data

Early Stopping Solution:
1. Monitor validation error at each boosting round
2. Stop when validation error stops improving (doesn't decrease for N rounds)
3. Return best round's model

```python
model.fit(X_train, y_train, 
          eval_set=[(X_val, y_val)],
          early_stopping_rounds=10)
          # Stop if val error doesn't improve for 10 rounds
```

Why it works:
- Boosting sequentially adds features/models
- Early rounds: reducing bias
- Later rounds: memorizing noise
- Early stopping catches the sweet spot

Typical pattern:
```
Error
  ↑
  │     ╱╱╱ Training (keeps decreasing)
  │    ╱   ╱╱╱
  │   ╱         ╱╱╱╱ Validation (increases → overfit!)
  │  ╱                   ↑ Early stop here
  │╱
  └──────────────────→ Boosting Rounds
```"

### Implementation Questions

**6. Implement random forest bagging from scratch.**

*Good Answer (Python):*
```python
import numpy as np
from collections import Counter

class SimpleBag:
    def __init__(self, n_estimators=10):
        self.n_estimators = n_estimators
        self.models = []
    
    def fit(self, X, y):
        """Train models on bootstrap samples"""
        n_samples = X.shape[0]
        
        for _ in range(self.n_estimators):
            # Bootstrap sample
            indices = np.random.choice(n_samples, n_samples, replace=True)
            X_sample = X[indices]
            y_sample = y[indices]
            
            # Train model
            model = DecisionTreeClassifier(max_depth=5)
            model.fit(X_sample, y_sample)
            self.models.append(model)
    
    def predict(self, X):
        """Majority vote"""
        predictions = np.array([model.predict(X) for model in self.models])
        
        # Majority vote
        final_predictions = []
        for i in range(X.shape[0]):
            votes = predictions[:, i]
            final_pred = Counter(votes).most_common(1)[0][0]
            final_predictions.append(final_pred)
        
        return np.array(final_predictions)
```

**7. Implement stacking with cross-validation.**

*Good Answer:*
```python
from sklearn.model_selection import cross_val_predict
import numpy as np

def stacking_cv(models, X_train, y_train, X_test, cv=5):
    """Stacking with proper cross-validation"""
    
    # Step 1: Generate meta-features using cross-validation
    meta_features = np.zeros((X_train.shape[0], len(models)))
    
    for i, model in enumerate(models):
        # Get cross-validation predictions
        pred = cross_val_predict(model, X_train, y_train, 
                                 cv=cv, method='predict_proba')
        meta_features[:, i] = pred[:, 1]  # Class 1 probability
    
    # Step 2: Train meta-model on CV predictions
    meta_model = LogisticRegression()
    meta_model.fit(meta_features, y_train)
    
    # Step 3: Retrain base models on full data
    for model in models:
        model.fit(X_train, y_train)
    
    # Step 4: Generate meta-features for test
    meta_test = np.zeros((X_test.shape[0], len(models)))
    
    for i, model in enumerate(models):
        pred = model.predict_proba(X_test)
        meta_test[:, i] = pred[:, 1]
    
    # Step 5: Final prediction
    final_pred = meta_model.predict(meta_test)
    return final_pred
```

**8. What hyperparameters would you tune for XGBoost?**

*Good Answer:*
```python
import xgboost as xgb
from sklearn.model_selection import GridSearchCV

# Key XGBoost hyperparameters to tune

params_to_tune = {
    # Tree growth
    'max_depth': [3, 5, 7, 9],           # Shallow for boosting
    'min_child_weight': [1, 3, 5],       # Min leaf weight
    'gamma': [0, 0.1, 0.5],              # Regularization
    
    # Learning
    'learning_rate': [0.01, 0.05, 0.1],  # Shrinkage (lower = more robust)
    
    # Sampling (variance reduction)
    'subsample': [0.6, 0.8, 1.0],        # Row sampling ratio
    'colsample_bytree': [0.6, 0.8, 1.0], # Feature sampling ratio
}

# Typical approach: Grid search or random search
# Start with defaults, tune iteratively

model = xgb.XGBClassifier(
    n_estimators=100,
    learning_rate=0.05,
    max_depth=5,
    min_child_weight=1,
    gamma=0,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

# Tuning strategy:
# 1. Start with defaults
# 2. Tune tree parameters (depth, min_child_weight)
# 3. Tune sampling (subsample, colsample)
# 4. Tune regularization (gamma, lambda)
# 5. Lower learning rate, increase n_estimators
# 6. Use early stopping to find optimal n_estimators

model.fit(X_train, y_train, 
          eval_set=[(X_val, y_val)],
          early_stopping_rounds=10,
          verbose=False)
```

---

## ✅ Best Practices

1. **Ensemble Models Deserve Effort**
   - Often best performing models
   - Worth optimizing

2. **Diversity is Key**
   - Use different algorithms
   - Different hyperparameters
   - Different feature sets
   - Models that make different mistakes

3. **Avoid Correlated Predictions**
   - If all models give same output, ensemble adds nothing
   - Use diverse models

4. **Proper Cross-Validation**
   - For stacking, use CV to generate meta-features
   - Prevents meta-model overfitting

5. **Early Stopping with Boosting**
   - Monitor validation error
   - Stop when improvement plateaus
   - Critical for preventing overfitting

6. **Tuning Order**
   - First: Get single model working
   - Then: Try ensembles
   - Finally: Optimize ensemble

7. **Computational Cost**
   - Ensembles slower (M models instead of 1)
   - Consider inference time requirements
   - Trade-off accuracy vs speed

8. **Reproducibility**
   - Set random_state consistently
   - Document ensemble composition
   - Important for production

---

## ✨ Key Takeaways

1. **Ensemble Principle**: Multiple models beat single model through diversity

2. **Bagging**: Parallel training, variance reduction (Random Forest)

3. **Boosting**: Sequential training, bias + variance reduction (XGBoost)

4. **Stacking**: Meta-model learns to combine base models (max accuracy)

5. **Diversity Critical**: Different models must make different mistakes

6. **Random Forest**: Practical bagging, feature importance, parallelizable

7. **Gradient Boosting**: Sequential residual fitting, reduces all error components

8. **XGBoost**: Optimized GB, handles sparse data, fast, state-of-the-art

9. **Early Stopping**: Prevents boosting overfitting, essential for production

10. **Voting/Averaging**: Simple ensemble, good baseline, fast

11. **Cross-Validation**: For stacking, generate meta-features properly

12. **Trade-offs**: Accuracy vs interpretability vs speed vs complexity

---

[← Back to Machine Learning](./README.md)
