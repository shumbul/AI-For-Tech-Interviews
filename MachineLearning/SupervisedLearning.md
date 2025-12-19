# Supervised Learning

## 📚 Overview

Supervised learning is a paradigm where the model learns from labeled training data to predict outputs for new, unseen inputs. Each training example consists of an input (features) and a target output (label).

**Key Characteristic:**
The algorithm has access to the "correct answers" during training and uses this supervision to learn patterns.

**Mathematical Definition:**
Given a training set $D = \{(x_i, y_i)\}_{i=1}^{n}$ where $x_i \in \mathbb{R}^d$ is the input feature vector and $y_i$ is the target label, supervised learning aims to find a function $f: \mathbb{R}^d \to \mathbb{R}$ (or discrete labels) that minimizes prediction error on unseen data.

**Why Called "Supervised":**
A human "supervisor" labels the training data, guiding the learning process.

## 🎯 Two Main Categories

### 1. Classification

**Goal:** Predict discrete class labels from a finite set.

**Examples:**
- Email: Spam or Not Spam (binary)
- Disease: Cancer, Diabetes, Heart Disease (multiclass)
- Image: Cat, Dog, Bird (multiclass)
- Sentiment: Positive, Negative, Neutral (multiclass)

**Output Space:**
$$y \in \{1, 2, ..., K\}$$ where K is the number of classes.

**Types:**
- **Binary Classification**: 2 classes (spam/not spam)
- **Multiclass Classification**: >2 classes, mutually exclusive
- **Multilabel Classification**: Multiple labels per sample

### 2. Regression

**Goal:** Predict continuous numerical values.

**Examples:**
- House price prediction
- Stock price forecasting
- Temperature prediction
- Salary estimation

**Output Space:**
$$y \in \mathbb{R}$$ (any real number)

**Types:**
- **Univariate Regression**: Predict one continuous value
- **Multivariate Regression**: Predict multiple continuous values

## 📊 Classification Algorithms

### 1. Logistic Regression

**Despite the name, it's a classification algorithm** (the name comes from the logistic function used).

#### Mathematical Foundation

The logistic (sigmoid) function:
$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

This maps any input to a probability between 0 and 1.

**Model:**
$$P(y=1|x) = \sigma(w^T x + b) = \frac{1}{1 + e^{-(w^T x + b)}}$$

**Decision Boundary:**
$$y = 1 \text{ if } P(y=1|x) > 0.5, \text{ else } y = 0$$

#### Loss Function

**Binary Cross-Entropy Loss:**
$$L = -\frac{1}{n}\sum_{i=1}^{n}[y_i \log(\hat{y}_i) + (1-y_i)\log(1-\hat{y}_i)]$$

Where $\hat{y}_i$ is the predicted probability.

#### Optimization

Gradient descent on the cross-entropy loss:
$$w := w - \alpha \frac{\partial L}{\partial w}$$

#### Pros & Cons

| Aspect | Pros | Cons |
|--------|------|------|
| Interpretability | ✓ Highly interpretable weights | - |
| Speed | ✓ Fast to train and predict | - |
| Probability | ✓ Outputs probabilities | - |
| Simplicity | ✓ Linear decision boundary | ✗ Can't capture non-linearity |
| Data | ✓ Works with small datasets | ✗ May underfit complex data |
| Multi-class | ✓ Softmax extension available | - |
| Tuning | ✓ Few hyperparameters | - |

#### When to Use
- ✓ Interpretability is critical
- ✓ Fast training needed
- ✓ Linearly separable data
- ✓ Baseline model
- ✓ Probability predictions needed

#### Example

**Problem:** Predict if a student will pass (1) or fail (0) based on study hours.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

# Training data
X = np.array([[2], [3], [4], [5], [6], [7]])  # study hours
y = np.array([0, 0, 0, 1, 1, 1])  # pass/fail

# Train model
model = LogisticRegression()
model.fit(X, y)

# Predict
print(model.predict([[4.5]]))[0]  # Probability close to decision boundary
print(model.predict_proba([[4.5]])[0])  # Get probabilities [P(fail), P(pass)]
```

---

### 2. Decision Trees

**Idea:** Recursively partition feature space into regions using axis-aligned splits.

#### How It Works

1. Start with all data at root
2. Find best feature and threshold to split
3. Recursively split child nodes
4. Stop when pure (all same label) or max depth reached

**Split Criterion:**

For classification, measure impurity:

**Gini Index:**
$$Gini = 1 - \sum_{k=1}^{K} p_k^2$$

where $p_k$ is proportion of class k.

Lower Gini = more pure. Choose split that minimizes weighted child Gini.

**Information Gain (Entropy):**
$$Entropy = -\sum_{k=1}^{K} p_k \log_2(p_k)$$

$$IG = Entropy_{parent} - \sum_{child} \frac{|D_{child}|}{|D_{parent}|} Entropy_{child}$$

Choose split with highest information gain.

#### Example Tree

```
                    [Age?]
                   /      \
              <=30          >30
              /              \
        [Income?]         [Job?]
        /      \           /    \
    Low    High         CS     Non-CS
     /      /             /       /
   No   [Exp?]         Yes     [Exp?]
       /      \                /    \
    Low    High            Low    High
    /       /              /        /
   No      Yes            No      Yes
```

#### Pros & Cons

| Aspect | Pros | Cons |
|--------|------|------|
| Interpretability | ✓ Easy to visualize | - |
| Non-linearity | ✓ Captures non-linear relationships | - |
| Mixed features | ✓ Handles categorical and numerical | - |
| Speed | ✓ Fast inference | - |
| No scaling | ✓ Invariant to feature scaling | - |
| Overfitting | ✗ Prone to overfitting | Important: needs pruning |
| Instability | ✗ Small data changes → big tree changes | - |
| Bias | ✗ Tends to favor high-cardinality features | - |

#### Hyperparameters

- **max_depth**: Maximum tree depth (prevents overfitting)
- **min_samples_split**: Minimum samples to split a node
- **min_samples_leaf**: Minimum samples in leaf node
- **max_features**: Features to consider for split

#### When to Use
- ✓ Need interpretability
- ✓ Mixed feature types
- ✓ Non-linear relationships
- ✓ Small-medium datasets
- ✗ Not good for large-scale alone (use ensemble)

---

### 3. Random Forest

**Ensemble of decision trees** that vote on the final prediction.

#### How It Works

1. **Bootstrap Sampling**: Create n samples by randomly sampling with replacement from training data
2. **Build Trees**: Train a decision tree on each bootstrap sample
   - At each split, consider only random subset of features
   - Trees are deep (low bias, high variance)
3. **Aggregate**: For classification, use majority vote

#### Why It Works

**Bias-Variance Trade-off:**
- Individual trees: High variance, low bias
- Averaging many independent predictions: Reduces variance
- Random feature subsets: Decorrelate trees

**Mathematical Intuition:**
If trees are independent with variance $\sigma^2$, ensemble variance:
$$Var_{ensemble} = \frac{\sigma^2}{B}$$

where B is number of trees. Averaging reduces variance by factor of B.

#### Pros & Cons

| Aspect | Pros | Cons |
|--------|------|------|
| Performance | ✓ Excellent, robust performance | - |
| Features | ✓ Feature importance estimates | - |
| Parallelization | ✓ Easy to parallelize | - |
| Non-linearity | ✓ Captures complex patterns | - |
| Interpretability | ✗ Hard to interpret | Less transparent than single tree |
| Speed | ✗ Slower than single tree | Inference requires many trees |
| Hyperparameter | ✓ Few critical hyperparameters | - |

#### Key Parameters

- **n_estimators**: Number of trees (more = better but slower)
- **max_depth**: Tree depth (typically 10-20 for forests)
- **max_features**: Features per split (typically √d for classification)
- **min_samples_split**: Minimum for split

#### Feature Importance

Random Forest provides **feature importance** by measuring how much each feature decreases impurity across all trees:

$$Importance_j = \frac{1}{B} \sum_{b=1}^{B} Decrease_{j,b}$$

#### Example

```python
from sklearn.ensemble import RandomForestClassifier

# Train
rf = RandomForestClassifier(n_estimators=100, max_depth=10)
rf.fit(X_train, y_train)

# Predict
predictions = rf.predict(X_test)
probabilities = rf.predict_proba(X_test)  # Per-class probabilities

# Feature importance
importances = rf.feature_importances_
for i, imp in enumerate(importances):
    print(f"Feature {i}: {imp:.4f}")
```

---

### 4. Support Vector Machines (SVM)

**Goal:** Find the maximum-margin decision boundary separating classes.

#### Mathematical Formulation

**Linear SVM:**

Find $(w, b)$ that maximizes the margin while minimizing misclassification:

$$\min_{w,b} \frac{1}{2}\|w\|^2 + C\sum_{i=1}^{n}\xi_i$$

Subject to:
$$y_i(w^T x_i + b) \geq 1 - \xi_i \text{ for all } i$$

Where:
- Margin = $\frac{2}{\|w\|}$
- $\xi_i$ = slack variables (allow misclassification)
- $C$ = trade-off between margin and misclassification

#### Non-Linear SVMs: Kernel Trick

For non-linearly separable data, use kernel trick:

$$K(x_i, x_j) = \phi(x_i)^T \phi(x_j)$$

Compute similarity in high-dimensional space without explicitly transforming.

**Common Kernels:**

| Kernel | Formula | Use Case |
|--------|---------|----------|
| Linear | $K(x_i, x_j) = x_i^T x_j$ | Linearly separable |
| RBF (Radial Basis Function) | $K(x_i, x_j) = \exp(-\gamma \|x_i - x_j\|^2)$ | Non-linear, default choice |
| Polynomial | $K(x_i, x_j) = (\gamma x_i^T x_j + r)^d$ | Polynomial features |
| Sigmoid | $K(x_i, x_j) = \tanh(\gamma x_i^T x_j + r)$ | Neural network-like |

#### Pros & Cons

| Aspect | Pros | Cons |
|--------|------|------|
| Performance | ✓ Excellent for medium-sized data | - |
| Theory | ✓ Strong theoretical foundations | - |
| High-dim | ✓ Works well with high-dimensional data | - |
| Scalability | ✗ Slow for large datasets (O(n²) or O(n³)) | Critical issue for big data |
| Probability | ✗ No direct probability estimates | Need Platt scaling |
| Kernels | ✓ Flexible with custom kernels | Complex to tune |
| Multiclass | ✗ One-vs-one or one-vs-rest | Less elegant than other methods |

#### Hyperparameters

- **C**: Trade-off between margin and misclassification (smaller = larger margin)
- **kernel**: Type of kernel (linear, rbf, poly, sigmoid)
- **gamma**: RBF kernel coefficient (large = complex decision boundary)
- **degree**: Polynomial kernel degree

#### When to Use
- ✓ Medium-sized datasets (<100K samples)
- ✓ High-dimensional features
- ✓ Need strong theoretical guarantees
- ✗ Very large datasets
- ✗ Need probability outputs
- ✗ Multiclass with many classes

---

### 5. Naive Bayes

**Idea:** Use Bayes' theorem with assumption that features are independent given the class.

#### Mathematical Foundation

**Bayes' Theorem:**
$$P(y|x) = \frac{P(x|y)P(y)}{P(x)}$$

**Naive Bayes Assumption:**
Features are conditionally independent given the class:
$$P(x_1, x_2, ..., x_d | y) = \prod_{j=1}^{d} P(x_j | y)$$

**Classification Rule:**
$$y = \arg\max_k P(y=k) \prod_{j=1}^{d} P(x_j | y=k)$$

#### Variants

**Gaussian Naive Bayes:**
Assumes $P(x_j | y)$ follows Gaussian distribution:
$$P(x_j | y) = \frac{1}{\sqrt{2\pi\sigma_j^2}} \exp\left(-\frac{(x_j - \mu_j)^2}{2\sigma_j^2}\right)$$

**Multinomial Naive Bayes:**
For discrete features (word counts in text):
$$P(x_j | y) = \frac{N_{jy} + \alpha}{N_y + \alpha d}$$

where $N_{jy}$ = count of feature j in class y (with Laplace smoothing $\alpha$).

#### Pros & Cons

| Aspect | Pros | Cons |
|--------|------|------|
| Speed | ✓ Very fast to train | - |
| Small data | ✓ Works with small datasets | - |
| Probability | ✓ Natural probability outputs | - |
| Text | ✓ Excellent for text classification | - |
| Assumptions | ✗ Independence assumption rarely true | Often surprisingly effective despite this |
| Performance | - | Often mediocre compared to modern methods |

#### When to Use
- ✓ Text classification (spam, sentiment)
- ✓ Small training data
- ✓ Need fast training/inference
- ✓ Probability outputs needed
- ✗ Features highly dependent
- ✗ Need state-of-the-art performance

#### Example: Spam Detection

```python
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer

# Vectorize text
vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(emails_train)

# Train
nb = MultinomialNB()
nb.fit(X_train, spam_labels)

# Predict
predictions = nb.predict(vectorizer.transform(emails_test))
probabilities = nb.predict_proba(vectorizer.transform(emails_test))
```

---

## 📈 Regression Algorithms

### 1. Linear Regression

**Goal:** Find the line $y = mx + b$ that best fits the data.

#### Mathematical Formulation

**Model:**
$$\hat{y} = w^T x + b$$

where $w \in \mathbb{R}^d$ are weights and $b$ is bias.

**Loss Function (Mean Squared Error):**
$$MSE = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2$$

#### Closed-Form Solution

Linear regression has an analytical solution:
$$w = (X^T X)^{-1} X^T y$$

This is the **Normal Equation** that minimizes MSE directly without iteration.

**Computational Complexity:**
- Time: $O(d^3)$ for matrix inversion
- Good for $d < 10000$

#### Gradient Descent Approach

For large datasets, use gradient descent:
$$w := w - \alpha \frac{\partial MSE}{\partial w}$$

$$\frac{\partial MSE}{\partial w} = \frac{2}{n}X^T(Xw - y)$$

#### Assumptions

Linear regression assumes:
1. **Linearity**: Relationship between X and y is linear
2. **Independence**: Observations are independent
3. **Homoscedasticity**: Constant error variance
4. **Normality**: Errors are normally distributed
5. **No multicollinearity**: Features aren't highly correlated

#### Pros & Cons

| Aspect | Pros | Cons |
|--------|------|------|
| Simplicity | ✓ Simple, fast, interpretable | - |
| Analysis | ✓ Closed-form solution available | - |
| Interpretability | ✓ Weights show feature impact | - |
| Speed | ✓ Very fast training and inference | - |
| Non-linearity | ✗ Can only model linear relationships | Needs feature engineering |
| Outliers | ✗ Sensitive to outliers | Can heavily influence fit |
| Assumptions | ✗ Strict assumptions often violated | - |

#### When to Use
- ✓ Quick baseline model
- ✓ Interpretability critical
- ✓ Linear relationship expected
- ✗ Non-linear relationships
- ✗ Outliers present

---

### 2. Polynomial Regression

**Extension of linear regression** to capture non-linear relationships.

#### Idea

Instead of $y = w_1 x + b$, use polynomial features:

$$y = w_0 + w_1 x + w_2 x^2 + w_3 x^3 + ... + w_p x^p$$

**In matrix form:**
$$X_{poly} = [1, x, x^2, x^3, ..., x^p]$$

Then apply linear regression on $X_{poly}$.

#### Degree Selection

- **Degree 1**: Linear (underfitting)
- **Degree 2-3**: Often good balance
- **Degree 4+**: Risk of overfitting

#### Visualization Example

```
Degree 1        Degree 2        Degree 5
(underfit)      (good)          (overfit)
   /           ╭─╮            ╱╲╱╲╱╲╱╲
  /  •        ╭─  ─╮          •  •  •  •
 /  • •    • ╱      ╲•    ╱╲╱╲  •
     •   •  •        •  ╱╲    ╲•
```

#### Pros & Cons

| Aspect | Pros | Cons |
|--------|------|------|
| Flexibility | ✓ More flexible than linear | - |
| Non-linearity | ✓ Captures polynomial patterns | - |
| Interpretability | ✓ Still interpretable | Less so than linear |
| Overfitting | ✗ High risk of overfitting | Regularization needed |
| Extrapolation | ✗ Extrapolates poorly beyond data range | - |

---

### 3. Ridge & Lasso Regression

**Regularized linear regression** that prevents overfitting by penalizing large weights.

#### Ridge Regression (L2 Regularization)

**Loss Function:**
$$L = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2 + \lambda \sum_{j=1}^{d} w_j^2$$

Penalty = $\lambda \|w\|_2^2$ (squared norm of weights)

**Effect:**
- Shrinks weights toward zero
- Keeps all features (no feature selection)
- Good for multicollinearity

#### Lasso Regression (L1 Regularization)

**Loss Function:**
$$L = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2 + \lambda \sum_{j=1}^{d} |w_j|$$

Penalty = $\lambda \|w\|_1$ (absolute value norm)

**Effect:**
- Shrinks some weights to exactly zero
- Performs feature selection
- Sparse solution

#### Comparison

| Aspect | Ridge | Lasso |
|--------|-------|-------|
| Feature Selection | ✗ Keeps all | ✓ Zeros out features |
| Sparse Solution | ✗ No | ✓ Yes |
| Multicollinearity | ✓ Handles well | - Works |
| Interpretability | - | ✓ Better (fewer features) |

#### Hyperparameter: Lambda ($\lambda$)

- $\lambda = 0$: No regularization (overfitting risk)
- $\lambda = \infty$: All weights = 0 (underfitting)
- **Optimal $\lambda$**: Found via cross-validation

**Typical Range:** $\lambda \in 10^{-5}$ to $10^{3}$

#### Example

```python
from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import cross_val_score

# Ridge regression
ridge = Ridge(alpha=1.0)  # alpha = lambda
ridge.fit(X_train, y_train)
ridge_score = ridge.score(X_test, y_test)

# Lasso regression
lasso = Lasso(alpha=0.1)
lasso.fit(X_train, y_train)
lasso_score = lasso.score(X_test, y_test)

# Find optimal alpha using cross-validation
alphas = np.logspace(-5, 3, 100)
cv_scores = [cross_val_score(Ridge(alpha=a), X_train, y_train).mean() 
             for a in alphas]
optimal_alpha = alphas[np.argmax(cv_scores)]
```

---

### 4. Support Vector Regression (SVR)

**SVM applied to regression** instead of classification.

#### Idea

Find the function that fits the data within a margin $\epsilon$ (epsilon-insensitive loss).

**Loss Function:**
$$L = C\sum_{i=1}^{n}\max(0, |y_i - \hat{y}_i| - \epsilon) + \frac{1}{2}\|w\|^2$$

- Only penalize errors larger than $\epsilon$
- Margin of tolerance around predictions
- Kernel trick for non-linear regression

#### Parameters

- **epsilon ($\epsilon$)**: Margin of tolerance (smaller = tighter fit)
- **C**: Trade-off between margin and error
- **kernel**: Linear, RBF, polynomial

#### When to Use
- ✓ Non-linear relationships
- ✓ Small-medium datasets
- ✗ Large datasets (slow)

---

## 🔍 Key Concepts

### 1. Bias-Variance Trade-off

**Bias:** Error from oversimplified model (underfitting)
- High bias = model misses true relationship
- Example: Linear model on non-linear data

**Variance:** Model's sensitivity to training data variations (overfitting)
- High variance = model changes a lot with small data changes
- Example: Very deep decision tree

**Total Error:**
$$Error = Bias^2 + Variance + Irreducible Error$$

**Trade-off:**
- Simple models: High bias, low variance
- Complex models: Low bias, high variance
- Goal: Find sweet spot

### 2. Model Complexity

**Too Simple (Underfitting):**
- High bias, low variance
- Poor training AND test performance
- Misses underlying patterns

**Sweet Spot (Good Fit):**
- Balanced bias-variance
- Good training and test performance
- Generalizes well

**Too Complex (Overfitting):**
- Low bias, high variance
- Excellent training, poor test performance
- Memorizes noise

### 3. Cross-Validation

**K-Fold Cross-Validation:**
1. Split data into K folds
2. Train on K-1 folds, test on 1 fold
3. Repeat K times (each fold as test)
4. Average K test scores for final estimate

**Benefits:**
- ✓ Better use of limited data
- ✓ More reliable performance estimate
- ✓ Detects overfitting

#### Stratified K-Fold

For classification with imbalanced classes, use **stratified k-fold** that maintains class distribution in each fold.

---

## 📊 Algorithm Comparison

| Algorithm | Type | Linearity | Speed | Interpretability | When to Use |
|-----------|------|-----------|-------|-----------------|-------------|
| Logistic Regression | Classification | Linear | ⚡⚡⚡ | ⭐⭐⭐ | Baseline, interpretability needed |
| Decision Tree | Classification | Non-linear | ⚡⚡ | ⭐⭐⭐ | Mixed features, small data |
| Random Forest | Classification | Non-linear | ⚡ | ⭐⭐ | Robust, feature importance |
| SVM | Classification | Linear/Non-linear | ⚡ | ⭐ | Medium data, high-dim |
| Naive Bayes | Classification | Linear | ⚡⚡⚡ | ⭐⭐ | Text, small data |
| K-NN | Classification | Non-linear | 🐢 | ⭐⭐⭐ | Small data, prototype-based |
| Linear Regression | Regression | Linear | ⚡⚡⚡ | ⭐⭐⭐ | Baseline, interpretability |
| Polynomial Regression | Regression | Non-linear | ⚡⚡ | ⭐⭐ | Polynomial relationships |
| Ridge/Lasso | Regression | Linear | ⚡⚡⚡ | ⭐⭐⭐ | Multicollinearity, regularization |
| SVR | Regression | Non-linear | ⚡ | ⭐ | Non-linear, medium data |

---

## 💡 Interview Questions

### Conceptual Questions

**1. Explain the difference between classification and regression.**

*Good Answer:*
"Classification predicts discrete class labels from a finite set, while regression predicts continuous numerical values. For example, predicting whether an email is spam (classification) vs. predicting spam score 0-1 (regression). The choice affects loss functions (cross-entropy vs. MSE) and evaluation metrics (accuracy vs. RMSE)."

**2. What is overfitting and how do you detect it?**

*Good Answer:*
"Overfitting occurs when a model learns noise in training data and performs well on training data but poorly on test data. You detect it by:
- Large gap between train and test error
- Train accuracy ≈ 100%, test accuracy << 100%
- Plot learning curves: train loss decreasing but validation loss increasing
- Use cross-validation: one fold might have high variance in performance

Solutions: Add regularization, reduce model complexity, more training data, data augmentation."

**3. Explain bias-variance tradeoff.**

*Good Answer:*
"Total error = Bias² + Variance + Irreducible error. Bias is error from oversimplified models (underfitting), variance is sensitivity to data variations (overfitting). Simple models have high bias, low variance. Complex models have low bias, high variance. The goal is to find the sweet spot that minimizes total error. You navigate this tradeoff by adjusting model complexity, using regularization, or getting more data."

**4. When would you use logistic regression vs. random forest for classification?**

*Good Answer:*
"Use Logistic Regression when:
- Interpretability is critical (weights show feature importance)
- Need fast training/inference
- Data is linearly separable or you've engineered good features
- You need probability outputs with confidence
- Limited training data

Use Random Forest when:
- Maximum accuracy is priority
- Features have complex non-linear relationships
- You don't need to explain individual predictions
- You need feature importance estimates
- You have sufficient data (RF needs more data than LR)"

**5. What is the difference between Ridge and Lasso regression?**

*Good Answer:*
"Both add regularization penalty to prevent overfitting:
- Ridge: L2 penalty on squared weights (shrinks all toward 0, but never to 0). Good for multicollinearity.
- Lasso: L1 penalty on absolute weights (can shrink to exactly 0). Performs feature selection and creates sparse solutions.

Choose Ridge when you want to keep all features, Lasso when you want feature selection. Sometimes Elastic Net combines both."

### Implementation Questions

**6. Implement logistic regression from scratch.**

*Good Answer (Python):*
```python
import numpy as np

class LogisticRegression:
    def __init__(self, learning_rate=0.01, iterations=1000):
        self.lr = learning_rate
        self.iterations = iterations
        
    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))
    
    def fit(self, X, y):
        m, n = X.shape
        self.w = np.zeros(n)
        self.b = 0
        
        for _ in range(self.iterations):
            # Forward pass
            z = np.dot(X, self.w) + self.b
            y_pred = self.sigmoid(z)
            
            # Gradients
            dw = (1/m) * np.dot(X.T, (y_pred - y))
            db = (1/m) * np.sum(y_pred - y)
            
            # Update
            self.w -= self.lr * dw
            self.b -= self.lr * db
    
    def predict(self, X):
        z = np.dot(X, self.w) + self.b
        return (self.sigmoid(z) > 0.5).astype(int)
    
    def predict_proba(self, X):
        z = np.dot(X, self.w) + self.b
        return self.sigmoid(z)
```

**7. Explain how random forest reduces variance.**

*Good Answer:*
"Random Forest reduces variance through:
1. Bootstrap Aggregating (Bagging): Training each tree on different random samples of data. If trees are independent with variance σ², the ensemble variance becomes σ²/B where B is number of trees.
2. Random Feature Subsets: Each split considers only random subset of features, decorrelating trees further. This ensures averaging many trees actually reduces variance (not just averaging correlated predictions).
3. Deep Trees: Individual trees are deep (low bias), reducing overall bias while variance reduction from averaging dominates.

Mathematically, as long as trees aren't perfectly correlated, ensemble variance < individual tree variance."

**8. How would you handle multicollinearity in linear regression?**

*Good Answer:*
"Multicollinearity (correlated features) causes:
- Unstable weights (small data changes → large weight changes)
- Poor interpretability
- Numerical instability in matrix inversion

Solutions:
1. Ridge Regression: L2 penalty shrinks correlated weights toward zero
2. Lasso: L1 penalty eliminates one of correlated features
3. Drop correlated features: Manually remove highly correlated features
4. PCA: Transform to uncorrelated principal components
5. Domain knowledge: Use subject expertise to select features

For inference, Ridge is preferred. For feature selection, Lasso is better."

---

## ✅ Key Takeaways

1. **Classification vs Regression**: Classification predicts discrete labels, regression predicts continuous values

2. **Logistic Regression**: Fast, interpretable baseline for classification using sigmoid function

3. **Decision Trees**: Non-linear, interpretable, prone to overfitting without pruning

4. **Random Forest**: Ensemble of trees, excellent all-rounder, less interpretable but more robust

5. **SVM**: Powerful for non-linear classification, slow on large data, kernel trick enables flexibility

6. **Naive Bayes**: Fast, works with small data, strong independence assumption often violated but surprisingly effective

7. **Linear Regression**: Simple baseline, has closed-form solution, sensitive to outliers

8. **Ridge/Lasso**: Add regularization to prevent overfitting, Ridge keeps all features, Lasso does feature selection

9. **Bias-Variance Trade-off**: Core concept in ML, manage by adjusting model complexity

10. **Cross-Validation**: Essential for reliable performance estimation and detecting overfitting

11. **Hyperparameter Tuning**: Most algorithms have critical hyperparameters requiring careful tuning via cross-validation

12. **No Free Lunch**: No algorithm works best for all problems; choose based on data, constraints, and requirements

---

[← Back to Machine Learning](./README.md)
