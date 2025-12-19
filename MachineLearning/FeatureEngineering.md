# Feature Engineering

## 📚 Overview

Feature engineering is the process of selecting, transforming, and creating features (input variables) to improve machine learning model performance.

**Why It Matters:**
- "Garbage in, garbage out": Bad features → bad predictions
- Often more important than algorithm choice
- Domain knowledge applied here is crucial
- Can dramatically improve model performance (10-100x)
- Separates good data scientists from great ones

**Quote:** "At the end of the day, some machine learning projects succeed and some fail. Most of the time, it is not a complicated statistical algorithm that is the difference between success and failure. It is whether the data and features used train an accurate enough predictive model." — Andrew Ng

**Three Components:**
1. **Feature Selection**: Choose relevant features from many
2. **Feature Transformation**: Scale, normalize, encode
3. **Feature Creation**: Engineer new features from raw data

## 🔍 Feature Selection

**Goal:** Choose subset of most relevant features.

**Benefits:**
- ✓ Simpler models (easier to interpret)
- ✓ Faster training and inference
- ✓ Reduce overfitting (fewer parameters)
- ✓ Remove noise
- ✓ Improve model performance
- ✓ Reduce multicollinearity

### 1. Filter Methods

**Idea:** Select features based on statistical properties, independent of model.

#### Correlation with Target

**For Regression:**
Compute correlation between each feature and target. Select features with high |correlation|.

$$\text{Correlation}(X_i, y) = \frac{\text{Cov}(X_i, y)}{\sigma_{X_i} \sigma_y}$$

Range: [-1, 1]
- 1: Perfect positive correlation
- -1: Perfect negative correlation
- 0: No correlation

**Limitations:**
- Only detects linear relationships
- Ignores interactions
- Spurious correlations possible

```python
import pandas as pd

# Compute correlation with target
correlations = X.corrwith(y).abs().sort_values(ascending=False)
print(correlations)

# Select top K features
top_k = 10
selected = correlations.head(top_k).index.tolist()
```

#### Information Gain / Mutual Information

**For Classification:**

Mutual Information measures dependency between feature and target:

$$MI(X_i, y) = H(y) - H(y|X_i)$$

Where:
- $H(y)$ = entropy of y
- $H(y|X_i)$ = conditional entropy of y given $X_i$

High MI = feature provides information about target.

```python
from sklearn.feature_selection import mutual_info_classif

# Compute mutual information
mi_scores = mutual_info_classif(X, y, random_state=42)
mi_series = pd.Series(mi_scores, index=X.columns).sort_values(ascending=False)

# Select top K
top_k = 10
selected = mi_series.head(top_k).index.tolist()
```

#### Chi-Square Test

**For Categorical Features:**

Tests independence between feature and target.

$$\chi^2 = \sum \frac{(O - E)^2}{E}$$

Where O = observed, E = expected.

High $\chi^2$ = feature dependent on target.

```python
from sklearn.feature_selection import chi2

# Select non-negative features only
X_non_neg = X - X.min()
chi2_scores, p_values = chi2(X_non_neg, y)

# Select features with p < 0.05
selected_features = X.columns[p_values < 0.05]
```

**Pros & Cons of Filter Methods:**

| Aspect | Pros | Cons |
|--------|------|------|
| Speed | ✓ Fast (no model training) | - |
| Independence | ✓ Model-agnostic | ✗ Ignores model performance |
| Simplicity | ✓ Easy to implement | - |
| Linear | ✗ May miss non-linear patterns | May miss interactions |
| Redundancy | ✗ Doesn't remove correlated features | - |

---

### 2. Wrapper Methods

**Idea:** Use actual model performance to select features.

#### Recursive Feature Elimination (RFE)

**How It Works:**
1. Train model on all features
2. Remove feature with smallest importance
3. Retrain model
4. Repeat until desired number of features

**Advantages:**
- ✓ Considers model-specific performance
- ✓ Often better than filter methods
- ✗ More computationally expensive

```python
from sklearn.feature_selection import RFE

# Select top 10 features
rfe = RFE(estimator=LogisticRegression(), n_features_to_select=10)
rfe.fit(X, y)

# Get selected features
selected = X.columns[rfe.support_].tolist()

# Feature rankings
rankings = pd.Series(rfe.ranking_, index=X.columns)
```

#### Forward Selection

**Greedy approach:**
1. Start with no features
2. Add feature that most improves model
3. Repeat until no improvement

```python
def forward_selection(X, y, model, threshold=0.01):
    """Forward feature selection"""
    selected = []
    remaining = set(X.columns)
    
    while remaining:
        best_score = -float('inf')
        best_feature = None
        
        for feature in remaining:
            features = selected + [feature]
            X_subset = X[features]
            
            # Cross-validation score
            score = cross_val_score(model, X_subset, y, cv=5).mean()
            
            if score > best_score:
                best_score = score
                best_feature = feature
        
        if best_feature is None or best_score < best_score:
            break
        
        selected.append(best_feature)
        remaining.remove(best_feature)
    
    return selected
```

#### Backward Elimination

**Reverse greedy:**
1. Start with all features
2. Remove feature that least hurts model
3. Repeat until no improvement

---

### 3. Embedded Methods

**Idea:** Feature selection built into model training.

#### L1 Regularization (Lasso)

Lasso automatically performs feature selection by shrinking irrelevant weights to zero.

```python
from sklearn.linear_model import Lasso

# L1 regularization
lasso = Lasso(alpha=0.01)
lasso.fit(X, y)

# Features with non-zero coefficients
selected = X.columns[lasso.coef_ != 0].tolist()

# Coefficients show importance
importance = pd.Series(np.abs(lasso.coef_), index=X.columns).sort_values(ascending=False)
```

#### Tree-Based Feature Importance

Decision trees and ensembles provide feature importance.

```python
from sklearn.ensemble import RandomForestClassifier

# Train random forest
rf = RandomForestClassifier()
rf.fit(X, y)

# Get feature importances
importance = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)

# Select top K
top_k = 10
selected = importance.head(top_k).index.tolist()

# Plot
importance.head(20).plot(kind='barh')
```

**Advantages:**
- ✓ Considers model performance
- ✓ Natural feature importance
- ✓ Computationally efficient (built-in)

---

## 🔄 Feature Transformation

**Goal:** Transform raw features to improve model learning.

### 1. Scaling & Normalization

**Problem:** Features with different scales (age: 0-100, income: 0-1,000,000) confuse algorithms.

#### Standardization (Z-score Normalization)

$$X_{scaled} = \frac{X - \mu}{\sigma}$$

Where $\mu$ = mean, $\sigma$ = standard deviation.

Result: Mean = 0, Standard Deviation = 1

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_train)

# Important: Fit on train, apply to test
X_test_scaled = scaler.transform(X_test)
```

**When to Use:**
- ✓ Distance-based algorithms (KNN, SVM, K-means)
- ✓ Gradient descent optimization
- ✓ Algorithms assuming normal distribution

#### Min-Max Normalization

$$X_{scaled} = \frac{X - X_{min}}{X_{max} - X_{min}}$$

Result: Range [0, 1]

```python
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X_train)
```

**When to Use:**
- ✓ Neural networks
- ✓ Algorithms with bounded ranges
- ✗ With outliers (outliers distort scale)

#### Robust Scaling

$$X_{scaled} = \frac{X - \text{median}}{IQR}$$

Uses median and interquartile range; robust to outliers.

```python
from sklearn.preprocessing import RobustScaler

scaler = RobustScaler()
X_scaled = scaler.fit_transform(X_train)
```

**When to Use:**
- ✓ Outliers present
- ✓ Want robust normalization

#### Comparison

| Method | Formula | Range | Outlier Sensitive |
|--------|---------|-------|-------------------|
| Standardization | (x - μ)/σ | (-∞, +∞) | Yes |
| Min-Max | (x - min)/(max - min) | [0, 1] | Yes |
| Robust | (x - median)/IQR | (-∞, +∞) | No |

### 2. Encoding Categorical Features

**Problem:** Models need numeric input; categorical variables are strings.

#### One-Hot Encoding

**For nominal categories** (no order): gender, color, country

```
Original:       One-Hot Encoded:
Gender          Male  Female  Other
Male       →    1     0       0
Female     →    0     1       0
Other      →    0     0       1
```

```python
from sklearn.preprocessing import OneHotEncoder
import pandas as pd

# Method 1: sklearn
encoder = OneHotEncoder(sparse=False)
X_encoded = encoder.fit_transform(X[['gender']])

# Method 2: pandas (easier)
X_encoded = pd.get_dummies(X, columns=['gender'], prefix='gender')
```

**Considerations:**
- Creates K-1 columns for K categories (avoid multicollinearity)
- Sparse encoding for many categories
- Drop first category if using regularized models

#### Label Encoding

**For ordinal categories** (have order): education (HS < Bachelor < Master), review (1-5 stars)

```
Original:       Label Encoded:
Low        →    0
Medium     →    1
High       →    2
```

```python
from sklearn.preprocessing import LabelEncoder

encoder = LabelEncoder()
X_encoded = encoder.fit_transform(X['education'])

# Keep mapping for interpretation
print(encoder.classes_)  # ['High', 'Low', 'Medium']
```

**When to Use:**
- ✓ Tree-based models (automatically understand order)
- ✓ Ordinal categories
- ✗ Linear models (encodes non-existent order)

#### Target Encoding (Mean Encoding)

**Replace category with mean target for that category:**

```
Product → Mean Purchase Amount
A       → $150 (avg for A)
B       → $200 (avg for B)
C       → $175 (avg for C)
```

```python
def target_encode(X, y, column):
    """Replace category with mean target value"""
    mapping = X.groupby(column).apply(lambda x: y[x.index].mean())
    return X[column].map(mapping)

X['product_encoded'] = target_encode(X, y, 'product')
```

**Advantages:**
- ✓ Captures relationship with target
- ✓ Works with many categories
- ✓ No dimension explosion

**Risk:** 
- ✗ Overfitting on training data
- Solution: Cross-validation or smoothing

#### Comparison

| Encoding | Use Case | Categories | Dimension |
|----------|----------|------------|-----------|
| One-Hot | Nominal | Few (2-10) | K-1 columns |
| Label | Ordinal | Any | 1 column |
| Target | Predictive | Many | 1 column |
| Binary | 2 values | 2 | 1 column |

### 3. Feature Scaling Distributions

#### Log Transform

**For right-skewed data** (tail on right):

$$X_{log} = \log(X)$$

Makes right-skewed data more normal.

```python
# Handle zeros by adding constant
X['feature_log'] = np.log1p(X['feature'])  # log(1 + x)
```

**When to Use:**
- ✓ Right-skewed distributions (income, price)
- ✓ Wide range of values

#### Square Root Transform

$$X_{sqrt} = \sqrt{X}$$

Less aggressive than log; for moderate skew.

```python
X['feature_sqrt'] = np.sqrt(X['feature'])
```

#### Box-Cox Transform

**Automatically finds best power transformation:**

$$y(\lambda) = \begin{cases} \frac{X^\lambda - 1}{\lambda} & \text{if } \lambda \neq 0 \\ \ln(X) & \text{if } \lambda = 0 \end{cases}$$

```python
from scipy.stats import boxcox

X['feature'], lambda_param = boxcox(X['feature'] + 1)  # Add 1 for non-positive values
print(f"Optimal lambda: {lambda_param}")
```

---

## ✨ Feature Creation

**Goal:** Create new features from raw data that capture domain knowledge.

### 1. Polynomial Features

**Create higher-order features** to capture non-linear relationships.

$$X_{poly} = [X, X^2, X^3, X_1 \cdot X_2, ...]$$

```python
from sklearn.preprocessing import PolynomialFeatures

# Create polynomial features
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X)

# Shows created features
print(poly.get_feature_names_out(X.columns))
# Output: ['age', 'income', 'age^2', 'income^2', 'age*income']
```

**Trade-offs:**
- ✓ Captures non-linearity
- ✗ Increases dimensionality (exponential with degree)
- ✗ Overfitting risk

**When to Use:**
- ✓ Small number of features
- ✓ Linear model with non-linear data
- ✗ Already high-dimensional

### 2. Interaction Features

**Manually create interactions** when domain knowledge suggests.

$$X_{\text{interaction}} = X_1 \times X_2$$

Example: In real estate, price depends on (square feet) × (price per sq ft):

```python
# Create interaction
X['price_interaction'] = X['sqft'] * X['price_per_sqft']

# Or all pairs (careful with dimensionality)
from itertools import combinations
for col1, col2 in combinations(X.columns, 2):
    X[f'{col1}_x_{col2}'] = X[col1] * X[col2]
```

### 3. Domain-Specific Features

**Use domain knowledge to create features.**

**Example: E-commerce**
- Days since first purchase
- Purchases per month
- Average purchase amount
- Recency × Frequency × Value (RFV)

**Example: Time Series**
- Hour of day, day of week, month
- Lag features (previous value)
- Rolling mean/std
- Trend, seasonality

```python
# Time features
df['hour'] = df['timestamp'].dt.hour
df['day_of_week'] = df['timestamp'].dt.dayofweek
df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)

# Lag features
df['price_lag1'] = df['price'].shift(1)
df['price_lag7'] = df['price'].shift(7)

# Rolling statistics
df['price_rolling_mean'] = df['price'].rolling(window=7).mean()
df['price_rolling_std'] = df['price'].rolling(window=7).std()
```

### 4. Binning / Discretization

**Convert continuous to categorical** when relationship is non-linear or categorical.

```python
# Equal width binning
pd.cut(X['age'], bins=5)  # 5 equal-width bins

# Equal frequency binning (quantiles)
pd.qcut(X['age'], q=5)  # 5 equal-frequency bins

# Custom bins
pd.cut(X['age'], bins=[0, 18, 35, 60, 100], 
       labels=['Child', 'Adult', 'Middle-aged', 'Senior'])
```

**When to Use:**
- ✓ Non-linear relationship (e.g., income effect on purchase changes at thresholds)
- ✓ Tree models work better with continuous features directly
- ✗ Loss of information

---

## 🛠️ Feature Engineering Workflow

### 1. Exploratory Data Analysis (EDA)

Before engineering, understand your data:

```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Basics
print(df.info())
print(df.describe())
print(df.isnull().sum())

# Distributions
df.hist(figsize=(15, 10), bins=50)
plt.show()

# Correlations
sns.heatmap(df.corr(), annot=True)
plt.show()

# Target relationship
for col in df.columns:
    if col != 'target':
        plt.scatter(df[col], df['target'], alpha=0.5)
        plt.xlabel(col)
        plt.ylabel('target')
        plt.show()
```

### 2. Handle Missing Values

```python
# Check missing
print(df.isnull().sum())

# Drop columns with too many missing
df = df.drop(columns=df.columns[df.isnull().sum() > len(df) * 0.5])

# Fill missing values
df['age'].fillna(df['age'].median(), inplace=True)  # Numeric: median
df['category'].fillna(df['category'].mode()[0], inplace=True)  # Categorical: mode

# Advanced: KNN imputation
from sklearn.impute import KNNImputer
imputer = KNNImputer(n_neighbors=5)
df_imputed = imputer.fit_transform(df)
```

### 3. Handle Outliers

```python
# Identify outliers (IQR method)
Q1 = df['age'].quantile(0.25)
Q3 = df['age'].quantile(0.75)
IQR = Q3 - Q1

outliers = df[(df['age'] < Q1 - 1.5*IQR) | (df['age'] > Q3 + 1.5*IQR)]

# Options:
# 1. Remove
df = df[(df['age'] >= Q1 - 1.5*IQR) & (df['age'] <= Q3 + 1.5*IQR)]

# 2. Cap at limits
df['age'] = df['age'].clip(lower=Q1 - 1.5*IQR, upper=Q3 + 1.5*IQR)

# 3. Log transform (reduces impact)
df['age_log'] = np.log1p(df['age'])
```

### 4. Feature Scaling

**Always fit on train, apply to test:**

```python
from sklearn.preprocessing import StandardScaler

# Fit on train
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Apply to test
X_test_scaled = scaler.transform(X_test)

# Common mistake: fit on all data (data leakage!)
# WRONG: scaler.fit_transform(X_full)
# RIGHT: fit on train only
```

### 5. Feature Selection

```python
# Method 1: Correlation
high_corr = X.corr()['target'].abs().sort_values(ascending=False)
selected = high_corr[high_corr > 0.3].index.tolist()

# Method 2: Tree-based importance
from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier()
rf.fit(X_train, y_train)
importance = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
selected = importance[importance > 0.01].index.tolist()

# Method 3: Recursive feature elimination
from sklearn.feature_selection import RFE
rfe = RFE(estimator=LogisticRegression(), n_features_to_select=20)
rfe.fit(X_train, y_train)
selected = X.columns[rfe.support_].tolist()
```

### 6. Validate

```python
from sklearn.model_selection import cross_val_score

# Without feature engineering
score1 = cross_val_score(model, X_train, y_train, cv=5).mean()

# With feature engineering
score2 = cross_val_score(model, X_train_engineered, y_train, cv=5).mean()

# Compare
print(f"Before: {score1:.4f}")
print(f"After: {score2:.4f}")
```

---

## 💡 Interview Questions

### Conceptual Questions

**1. Why is feature engineering important? What's an example?**

*Good Answer:*
"Feature engineering is often more important than algorithm choice because:
- Bad features → bad model regardless of algorithm
- Good features → simple models often work well
- Domain knowledge embedded here
- Can improve performance 10-100x

Example: Predicting house price
- Raw features: [rooms, sqft, year_built, zip_code]
- Engineered features:
  - price_per_sqft = price / sqft
  - age = current_year - year_built
  - neighborhood_avg_price = average price in zip_code
  - has_garage = derived from other features
  
The engineered features capture domain knowledge better than raw features."

**2. What's the difference between feature selection and feature engineering?**

*Good Answer:*
"Feature Selection: Choose subset of existing features
- Removes irrelevant features
- Simpler model, faster training
- Methods: correlation, mutual info, RFE, importance

Feature Engineering: Create new features
- Transform or combine existing features
- Capture domain knowledge
- Examples: log transform, polynomial features, interactions

Both often done together:
1. Start with raw features
2. Engineer new features
3. Select most important ones
4. Train model"

**3. When would you use one-hot encoding vs label encoding vs target encoding?**

*Good Answer:*
"One-Hot Encoding: For nominal categories (no order)
- Use when: gender, color, product category
- Creates K-1 binary columns
- Works with linear models
- Risk: too many categories → curse of dimensionality

Label Encoding: For ordinal categories (have order)
- Use when: education level (HS < Bachelor < Master), ratings
- Creates 1 column with values 0, 1, 2, ...
- Tree models understand ordering naturally
- Linear models misinterpret as meaningful order

Target Encoding: When predictive power matters most
- Use when: many categories, want to use target info
- Replace with mean target value for that category
- Risk: overfitting → use cross-validation or smoothing
- Efficient: handles many categories with 1 column

Example: Product with 100 values
- One-hot: 99 columns
- Label: 1 column (loses order info)
- Target: 1 column + predictive power"

**4. How do you handle missing values?**

*Good Answer:*
"Depends on percentage and mechanism:

1. If <5% missing: Delete rows
   - Simple, effective for small missingness
   
2. If 5-20% missing: Imputation
   - Numeric: median (robust to outliers) or mean
   - Categorical: mode (most frequent)
   - Advanced: KNN imputation or multiple imputation
   
3. If 20%+: Create feature flag
   - missing_indicator = 1 if missing else 0
   - Missing might be informative
   
4. If entire column missing: Delete column

5. Check mechanism (MCAR, MAR, MNAR)
   - If systematic → imputation biased
   
```python
# Simple approach
df['age'].fillna(df['age'].median(), inplace=True)

# Advanced: KNN imputation
from sklearn.impute import KNNImputer
imputer = KNNImputer(n_neighbors=5)
df = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)
```"

**5. How do you detect and handle outliers?**

*Good Answer:*
"Methods:

1. Visual: Plot and look (boxplot, histogram)

2. Statistical: IQR method
   - Q1 = 25th percentile, Q3 = 75th percentile
   - Outliers: outside [Q1 - 1.5×IQR, Q3 + 1.5×IQR]
   
3. Z-score: Values with |z| > 3 are outliers

4. Handling:
   a) Remove: If truly errors/noise
   b) Cap: Limit to min/max bounds
   c) Transform: Log/sqrt reduces outlier impact
   d) Separate model: Model outliers separately
   
```python
Q1, Q3 = df['age'].quantile([0.25, 0.75])
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

# Remove
df = df[(df['age'] >= lower) & (df['age'] <= upper)]

# Or cap
df['age'] = df['age'].clip(lower, upper)
```"

### Implementation Questions

**6. Write code for feature scaling and explain why it matters.**

*Good Answer:*
```python
from sklearn.preprocessing import StandardScaler

# Create scaler
scaler = StandardScaler()

# FIT on training data ONLY
X_train_scaled = scaler.fit_transform(X_train)

# APPLY to test data using training parameters
X_test_scaled = scaler.transform(X_test)

# WHY: Different algorithms affected differently
# Distance-based (KNN, SVM, K-means): 
#   - Features with large values dominate
#   - Scaling ensures equal contribution
#   
# Gradient descent (linear, logistic):
#   - Large feature values → large gradients
#   - Scaling makes optimization faster
#   
# Tree-based (decision trees, RF):
#   - Not affected by scale
#   - But still good practice
#   
# Neural networks:
#   - Scaling helps convergence
#   - Batch norm partially addresses this

# Common mistake: Fit scaler on all data (DATA LEAKAGE!)
# This uses test information during training
```

**7. Create polynomial features and explain the trade-off.**

*Good Answer:*
```python
from sklearn.preprocessing import PolynomialFeatures

# Original: 2 features
X_original = df[['age', 'income']]  # shape: (n_samples, 2)

# Create polynomial features
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X_original)

# Result: [age, income, age², income², age×income]
# shape: (n_samples, 5)

print(poly.get_feature_names_out())

# TRADE-OFFS:
# ✓ Pros:
#   - Captures non-linear relationships
#   - Can improve model accuracy
#   - Simple to implement
#   
# ✗ Cons:
#   - Exponential growth in dimensions (d features → d^p)
#   - High overfitting risk
#   - Multicollinearity (age² correlated with age)
#   - Harder to interpret
#   
# When to use:
# - Small number of original features
# - Linear model with non-linear data
# - Use regularization (Ridge/Lasso) to control
```

**8. Implement feature selection via RFE.**

*Good Answer:*
```python
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

# Initialize RFE
estimator = LogisticRegression(max_iter=1000)
rfe = RFE(estimator=estimator, n_features_to_select=10)

# Fit RFE (removes one feature at a time)
rfe.fit(X_train, y_train)

# Selected features
selected_mask = rfe.support_
selected_features = X_train.columns[selected_mask].tolist()

# Feature rankings (1 = selected, 2,3,... = eliminated order)
rankings = pd.Series(rfe.ranking_, index=X_train.columns)

# Compare with and without RFE
# Without RFE
score_full = cross_val_score(estimator, X_train, y_train, cv=5).mean()

# With RFE
X_train_selected = X_train[selected_features]
score_rfe = cross_val_score(estimator, X_train_selected, y_train, cv=5).mean()

print(f"Full features: {score_full:.4f}")
print(f"RFE selected: {score_rfe:.4f}")
```

---

## ✅ Best Practices

1. **Always Fit on Train, Apply to Test**
   - Prevent data leakage
   - Realistic performance estimate

2. **EDA First**
   - Understand data before engineering
   - Domain knowledge applied here

3. **Domain Knowledge Critical**
   - Feature engineering separates great from good
   - Talk to domain experts

4. **Start Simple**
   - Simple features often work
   - Add complexity only if needed

5. **Validate Impact**
   - Measure improvement via CV
   - Not all features help

6. **Handle Missing and Outliers**
   - Can dramatically affect performance
   - Different approaches for different situations

7. **Avoid Overfitting**
   - More features not always better
   - Use regularization

8. **Document Everything**
   - Keep track of transformations
   - Reproducibility critical in production

9. **Think About Distribution**
   - Skewed data? Try log transform
   - Bounded? Try normalization

10. **Interaction Terms Carefully**
    - Can improve but add dimensionality
    - Domain knowledge should guide

---

## ✨ Key Takeaways

1. **Feature Engineering Often Matters More Than Algorithm**

2. **Three Main Components**: Selection, transformation, creation

3. **Feature Selection**: Reduce dimensionality, remove noise

4. **Scaling**: Critical for distance-based and gradient-based algorithms

5. **Encoding**: Handle categorical variables appropriately

6. **Transformations**: Log, sqrt, box-cox for skewed distributions

7. **Feature Creation**: Polynomial, interactions, domain-specific features

8. **Data Leakage**: Always fit on train, apply to test

9. **Validation**: Measure improvement; not all features help

10. **Domain Knowledge**: Most important ingredient

11. **Workflow**: EDA → handling missing/outliers → engineering → selection → validation

12. **Avoid Common Mistakes**: Over-engineering, data leakage, not validating impact

---

[← Back to Machine Learning](./README.md)
