# Unsupervised Learning

## 📚 Overview

Unsupervised learning is a paradigm where the model learns patterns from unlabeled data without explicit target variables. The algorithm discovers hidden structures, relationships, or patterns in the data.

**Key Characteristic:**
No "correct answers" provided during training. The algorithm must find meaningful patterns on its own.

**Motivation:**
- Labeling data is expensive and time-consuming
- Exploratory data analysis: understand data structure
- Feature learning: discover useful representations
- Dimensionality reduction: compress high-dimensional data
- Anomaly detection: identify unusual patterns

**Different from Supervised Learning:**
- Supervised: $f: X \to Y$ (map inputs to known outputs)
- Unsupervised: Find interesting structure in $X$ directly

## 🎯 Two Main Categories

### 1. Clustering

**Goal:** Group similar data points into clusters without predefined labels.

**Output:** Cluster assignments for each data point.

**Key Questions:**
- How many clusters exist?
- What defines similarity between points?
- How to assign points to clusters?

### 2. Dimensionality Reduction

**Goal:** Reduce number of features while preserving important information.

**Output:** Lower-dimensional representation of data.

**Key Benefits:**
- Visualization (reduce to 2D/3D)
- Computational efficiency
- Remove noise
- Find latent factors

## 🔶 Clustering Algorithms

### 1. K-Means

**Idea:** Partition data into K clusters by iteratively assigning points to nearest centroid and updating centroids.

#### Algorithm

1. **Initialize**: Randomly place K centroids in feature space
2. **Assign**: Assign each point to closest centroid
3. **Update**: Move each centroid to mean of assigned points
4. **Repeat**: Steps 2-3 until convergence

**Mathematically:**

$$\min_{C, \mu} \sum_{k=1}^{K} \sum_{i \in C_k} \|x_i - \mu_k\|^2$$

Where:
- $C_k$ = cluster k (set of point indices)
- $\mu_k$ = centroid of cluster k
- Objective = minimize within-cluster sum of squares (WCSS)

#### Convergence

K-means converges when centroids stop moving (or move less than threshold).

**Important**: K-means guarantees convergence to a **local optimum**, not necessarily global optimum.

#### Choosing K

**Methods:**

**1. Elbow Method:**
- Plot WCSS vs. K
- Look for "elbow" where WCSS decrease slows
- Choose K at elbow

```
WCSS ↑
     |     \
     |      \___
     |          \___
     |              \__
     └──────────────────→ K
     Elbow around K=3
```

**2. Silhouette Score:**
$$Silhouette = \frac{b - a}{\max(a, b)}$$

Where:
- $a$ = average distance to points in same cluster
- $b$ = average distance to points in nearest cluster

Score ranges from -1 to 1:
- 1 = well-clustered
- 0 = on cluster boundary
- -1 = misclassified

Choose K that maximizes average silhouette score.

**3. Gap Statistic:**
Compare WCSS to reference (random data).

#### Pros & Cons

| Aspect | Pros | Cons |
|--------|------|------|
| Simplicity | ✓ Easy to understand and implement | - |
| Speed | ✓ Fast O(nKd) per iteration | - |
| Scalability | ✓ Scales to large datasets | - |
| Interpretability | ✓ Centroids interpretable | - |
| K Selection | ✗ Must specify K upfront | Requires experimentation |
| Initialization | ✗ Sensitive to initial centroids | Local optima problem |
| Shape | ✗ Assumes spherical clusters | Fails on elongated/concave clusters |
| Outliers | ✗ Sensitive to outliers | Outliers distort centroids |

#### Initialization: K-Means++

**Problem:** Random initialization can lead to poor local optima.

**Solution:** K-means++ initialization:
1. Pick first centroid randomly
2. For each subsequent centroid, choose point with probability proportional to distance squared from nearest centroid
3. Run K-means normally

This provides better initial centroids and faster convergence.

#### Example

```python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Train
kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42)
labels = kmeans.fit_predict(X)

# Evaluate
silhouette = silhouette_score(X, labels)
print(f"Silhouette Score: {silhouette:.3f}")

# Predict new data
new_labels = kmeans.predict(X_new)

# Get centroids
centroids = kmeans.cluster_centers_
```

---

### 2. Hierarchical Clustering

**Idea:** Build a tree (dendrogram) of nested clusters by iteratively merging or splitting.

#### Two Approaches

**Agglomerative (Bottom-Up):**
1. Start: Each point is its own cluster
2. Repeat: Merge two closest clusters
3. Stop: Single cluster containing all points

**Divisive (Top-Down):**
1. Start: All points in one cluster
2. Repeat: Split cluster into two
3. Stop: Each point is its own cluster

#### Linkage Criteria

**How to measure distance between clusters?**

**Single Linkage:**
$$d(A, B) = \min_{i \in A, j \in B} \|x_i - x_j\|$$

Minimum distance between any two points. Problem: "chaining effect" (clusters form long chains).

**Complete Linkage:**
$$d(A, B) = \max_{i \in A, j \in B} \|x_i - x_j\|$$

Maximum distance between any two points. More conservative.

**Average Linkage:**
$$d(A, B) = \frac{1}{|A||B|} \sum_{i \in A, j \in B} \|x_i - x_j\|$$

Average of all pairwise distances. Good balance.

**Ward Linkage:**
Minimizes within-cluster variance when merging. Often best for K-means-like problems.

#### Dendrogram

A tree showing merge hierarchy. Height shows distance at which clusters merged.

```
        ┌─────────┐
        │         │
      ┌─┴───┐   ┌─┴───┐
    ┌─┴─┐ ┌─┴─┐ │     │
    x1  x2 x3  x4 x5   x6
```

Cut the dendrogram at different heights to get different numbers of clusters.

#### Pros & Cons

| Aspect | Pros | Cons |
|--------|------|------|
| Clusters | ✓ Don't need to specify K | ✗ Need to cut dendrogram (also requires K selection) |
| Structure | ✓ Hierarchical structure informative | - |
| Stability | ✓ Stable; same result each time | - |
| Flexibility | ✓ Multiple linkage options | - |
| Speed | ✗ O(n² log n) for agglomerative | Slow for large datasets |
| Interpretability | ✓ Dendrogram easy to interpret | - |
| Shape | - Works with any cluster shape | - |

#### When to Use
- ✓ Need to understand hierarchical structure
- ✓ Dendrogram visualization useful
- ✓ Small-medium datasets
- ✗ Large datasets (O(n²) memory and time)
- ✗ Very high-dimensional data

---

### 3. DBSCAN (Density-Based Spatial Clustering of Applications with Noise)

**Idea:** Cluster points based on density; points in high-density regions belong to same cluster.

#### How It Works

**Key Parameters:**
- **eps ($\epsilon$)**: Maximum distance between neighbors
- **min_pts**: Minimum points in neighborhood to form core point

**Algorithm:**
1. For each point, find all neighbors within eps radius
2. If point has ≥ min_pts neighbors, it's a **core point**
3. Core points within eps form same cluster
4. Non-core points near core points are **border points**
5. Isolated points are **noise/outliers**

#### Mathematical Definition

**Core Point:**
$$|\{q : dist(p, q) \leq \epsilon\}| \geq minPts$$

**Density-Reachable:**
Point q is density-reachable from p if there's chain of core points from p to q, each within eps of next.

**Density-Connected:**
Points in same cluster are density-connected through core points.

#### Pros & Cons

| Aspect | Pros | Cons |
|--------|------|------|
| Shape | ✓ Finds arbitrary-shaped clusters | - |
| Outliers | ✓ Identifies outliers/noise points | - |
| K Selection | ✓ Don't need to specify K | - |
| Density | ✓ Well-suited for density variations | - |
| Parameters | ✗ Sensitive to eps and min_pts | Parameter tuning critical |
| Scaling | ✗ Sensitive to feature scaling | Must normalize features |
| High-dim | ✗ Struggles in high dimensions | Distance concentrates |
| Speed | - O(n log n) to O(n²) | - |

#### Parameter Tuning

**eps Selection:**
- Plot K-distance graph (distance to K-th nearest neighbor)
- Look for "elbow" in curve
- Choose eps at elbow

**min_pts Selection:**
- Typically: min_pts = 2 * dimensions
- Or use domain knowledge

#### Example

```python
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

# Normalize features (important for DBSCAN!)
X_scaled = StandardScaler().fit_transform(X)

# Cluster
dbscan = DBSCAN(eps=0.5, min_samples=5)
labels = dbscan.fit_predict(X_scaled)

# -1 indicates noise/outliers
n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise = list(labels).count(-1)
print(f"Clusters: {n_clusters}, Noise points: {n_noise}")
```

---

### 4. Gaussian Mixture Models (GMM)

**Idea:** Model data as mixture of Gaussian distributions; soft assignment (probabilities) rather than hard assignment.

#### Mathematical Model

$$P(x) = \sum_{k=1}^{K} \pi_k \mathcal{N}(x | \mu_k, \Sigma_k)$$

Where:
- $K$ = number of Gaussian components
- $\pi_k$ = mixing coefficient (probability of component k)
- $\mathcal{N}(x | \mu_k, \Sigma_k)$ = Gaussian with mean $\mu_k$, covariance $\Sigma_k$

Constraints: $\sum_{k=1}^{K} \pi_k = 1$

#### Parameters

- **$\mu_k$**: Mean of component k
- **$\Sigma_k$**: Covariance matrix of component k
- **$\pi_k$**: Mixing probability

#### Learning: Expectation-Maximization (EM)

**E-Step (Expectation):**
Compute responsibility (probability of point belonging to each cluster):

$$r_{nk} = \frac{\pi_k \mathcal{N}(x_n | \mu_k, \Sigma_k)}{\sum_{j=1}^{K} \pi_j \mathcal{N}(x_n | \mu_j, \Sigma_j)}$$

**M-Step (Maximization):**
Update parameters based on responsibilities:

$$\mu_k := \frac{\sum_n r_{nk} x_n}{\sum_n r_{nk}}$$

$$\Sigma_k := \frac{\sum_n r_{nk} (x_n - \mu_k)(x_n - \mu_k)^T}{\sum_n r_{nk}}$$

$$\pi_k := \frac{\sum_n r_{nk}}{N}$$

Repeat until convergence.

#### Soft vs Hard Assignment

**K-means (hard):**
Each point belongs to exactly one cluster.

**GMM (soft):**
Each point has probability of belonging to each cluster.

**Example:**
- K-means: Point A is 100% in cluster 1, 0% in others
- GMM: Point A is 70% in cluster 1, 20% in cluster 2, 10% in cluster 3

#### Pros & Cons

| Aspect | Pros | Cons |
|--------|------|------|
| Flexibility | ✓ Soft assignments (probabilities) | - |
| Uncertainty | ✓ Quantifies cluster uncertainty | - |
| Probabilistic | ✓ Principled probabilistic model | - |
| Evaluation | ✓ Likelihood for model selection | - |
| Complexity | ✗ More complex than K-means | More parameters to estimate |
| Convergence | - EM guaranteed to increase likelihood | - |
| K Selection | ✗ Need to specify K | Use BIC/AIC for selection |
| Scalability | - Slower than K-means | - |

#### Example

```python
from sklearn.mixture import GaussianMixture

# Fit GMM
gmm = GaussianMixture(n_components=3, random_state=42)
labels = gmm.fit_predict(X)

# Get responsibilities (soft assignments)
responsibilities = gmm.predict_proba(X)
print(responsibilities.shape)  # (n_samples, n_components)

# Model selection
bic = gmm.bic(X)
aic = gmm.aic(X)
print(f"BIC: {bic:.2f}, AIC: {aic:.2f}")
```

---

## 📉 Dimensionality Reduction

### 1. Principal Component Analysis (PCA)

**Idea:** Find directions (principal components) in feature space that capture maximum variance.

#### Mathematical Foundation

**Objective:**
Find orthogonal directions $w_1, w_2, ..., w_d$ ordered by variance of projections.

**PC1 (First Principal Component):**
$$w_1 = \arg\max_{\|w\|=1} Var(Xw) = \arg\max_{\|w\|=1} w^T \Sigma w$$

Where $\Sigma$ is the covariance matrix.

**Solution:**
$w_1$ is the eigenvector of $\Sigma$ corresponding to largest eigenvalue.

**PC2 (Second Principal Component):**
Orthogonal to $w_1$, corresponds to second-largest eigenvalue.

#### How to Use PCA for Dimensionality Reduction

1. Standardize features (zero mean, unit variance)
2. Compute covariance matrix
3. Find eigenvectors and eigenvalues
4. Sort by eigenvalue (descending)
5. Keep top K eigenvectors
6. Project: $X_{reduced} = X \cdot W_K$ where $W_K$ has K top eigenvectors as columns

#### Explained Variance

**Explained Variance Ratio for PC i:**
$$\frac{\lambda_i}{\sum_{j=1}^{d} \lambda_j}$$

**Cumulative Explained Variance:**
$$\frac{\sum_{i=1}^{k} \lambda_i}{\sum_{j=1}^{d} \lambda_j}$$

Choose K such that cumulative variance ≥ desired threshold (usually 95%).

#### Pros & Cons

| Aspect | Pros | Cons |
|--------|------|------|
| Interpretability | ✓ Components often interpretable | ✗ Linear combinations; hard to understand |
| Simplicity | ✓ Simple, fast, deterministic | - |
| Visualization | ✓ Reduce to 2D/3D for plotting | - |
| Efficiency | ✓ Computational efficiency gains | - |
| Linearity | ✗ Only captures linear relationships | Non-linear structure missed |
| Non-linear data | - Poor on manifold data | - |

#### When to Use
- ✓ Visualization purposes
- ✓ Computational efficiency needed
- ✓ Linear relationships in data
- ✗ Non-linear manifold structure
- ✗ Need to preserve local structure

#### Example

```python
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# Reduce to 2D for visualization
pca = PCA(n_components=2)
X_reduced = pca.fit_transform(X)

# Explained variance
print(f"Explained variance ratio: {pca.explained_variance_ratio_}")
print(f"Cumulative: {pca.explained_variance_ratio_.cumsum()}")

# Plot
plt.scatter(X_reduced[:, 0], X_reduced[:, 1], c=y)
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
plt.show()

# Choose K for desired variance
pca_full = PCA()
pca_full.fit(X)
cumsum = np.cumsum(pca_full.explained_variance_ratio_)
k = np.argmax(cumsum >= 0.95) + 1
print(f"Components for 95% variance: {k}")
```

---

### 2. t-SNE (t-Distributed Stochastic Neighbor Embedding)

**Idea:** Reduce dimensionality while preserving local neighborhood structure; good for visualization.

#### Key Insight

**Why not just PCA for visualization?**

PCA preserves global structure and variance, but may lose local clusters. t-SNE excels at preserving local structure.

#### How It Works

1. **High-dimensional space:**
   - Compute pairwise similarities (Gaussian kernel)
   - P(similar | distance)

2. **Low-dimensional space:**
   - Place points randomly in 2D/3D
   - Use t-distribution for distance-to-similarity mapping
   - Adjust positions to match high-D similarities

3. **Optimization:**
   - Minimize divergence between high-D and low-D distributions
   - Gradient descent

#### Non-parametric & Stochastic

**Non-parametric:**
Can't transform new data; must run algorithm from scratch for new points.

**Stochastic:**
Results vary slightly between runs; use random_state for reproducibility.

#### Parameters

- **perplexity**: Controls balance between local/global structure (typically 5-50)
- **learning_rate**: Step size for optimization
- **n_iter**: Number of iterations

#### Pros & Cons

| Aspect | Pros | Cons |
|--------|------|------|
| Visualization | ✓ Excellent for visualization | - |
| Local structure | ✓ Preserves local neighborhoods | - |
| Non-linear | ✓ Captures non-linear structure | - |
| Interpretability | ✓ Clusters visible | ✗ Distances not meaningful |
| Parametric | ✗ Can't transform new data | Need to rerun on new data |
| Parameters | ✗ Sensitive to perplexity | Tuning needed |
| Scalability | ✗ Slow for large datasets | O(n²) complexity |

#### When to Use
- ✓ Exploratory data analysis
- ✓ Visualization of clusters
- ✓ Understanding data structure
- ✗ Production pipelines
- ✗ Very large datasets
- ✗ Clustering itself (use as preprocessing only)

#### Example

```python
from sklearn.manifold import TSNE

# Visualize
tsne = TSNE(n_components=2, perplexity=30, random_state=42)
X_2d = tsne.fit_transform(X)

# Plot
plt.scatter(X_2d[:, 0], X_2d[:, 1], c=y, cmap='tab10')
plt.title('t-SNE Visualization')
plt.show()
```

**Important:** t-SNE is for visualization only, not for dimensionality reduction in ML pipelines.

---

### 3. UMAP (Uniform Manifold Approximation and Projection)

**Idea:** Similar to t-SNE but faster and better preserves global structure.

#### Advantages over t-SNE

- ✓ Faster (especially for large datasets)
- ✓ Better global structure preservation
- ✓ Parametric (can transform new data, unlike t-SNE)
- ✓ Works for general dimensionality reduction, not just 2D/3D
- ✓ Theoretical foundation (graph theory + topology)

#### Disadvantages

- ✗ More complex; harder to tune
- ✗ Non-deterministic (use random_state)

#### When to Use
- ✓ Large datasets (where t-SNE is slow)
- ✓ Need parametric transformation
- ✓ Higher-dimensional reduction
- ✓ Both visualization and feature learning

#### Example

```python
from umap import UMAP

# Reduce to 2D
umap = UMAP(n_components=2, random_state=42)
X_2d = umap.fit_transform(X)

# Can transform new data (unlike t-SNE)
X_new_2d = umap.transform(X_new)

# Reduce to 50D as preprocessing
umap_50 = UMAP(n_components=50)
X_50 = umap_50.fit_transform(X)
```

---

### 4. Autoencoders

**Idea:** Neural network that learns compressed representation (encoding) and reconstructs original.

#### Architecture

```
Input (784) → Encoder → Bottleneck (2) → Decoder → Output (784)
              [784→256→128]          [128→256→784]
                                 |
                         Latent representation
                         (bottleneck layer)
```

#### How It Works

**Encoder:** $h = f_{encoder}(x)$ (compress to low-dimension)
**Decoder:** $\hat{x} = f_{decoder}(h)$ (reconstruct from compressed)

**Loss Function:**
$$L = \|x - \hat{x}\|^2$$

**Optimization:** Minimize reconstruction error.

#### Training

Treat as supervised learning:
- Input: Original data $x$
- Target: Same data $x$ (unsupervised!)
- Learn to reconstruct

#### Advantages

- ✓ Non-linear (unlike PCA)
- ✓ Can handle high-dimensional data
- ✓ Flexible architecture
- ✓ Parametric (can transform new data)
- ✓ Can add constraints (sparse, variational)

#### Disadvantages

- ✗ Complex (many hyperparameters)
- ✗ Requires more data and computation
- ✗ Can memorize instead of learn compression

#### Variational Autoencoders (VAE)

**Improvement:** Add regularization to latent space to make it smooth and generative.

**Loss:**
$$L = \|x - \hat{x}\|^2 + KL(q(z|x) || p(z))$$

Where KL term regularizes latent distribution toward standard normal.

**Benefit:** Can sample from latent space to generate new data.

#### When to Use
- ✓ Non-linear dimensionality reduction
- ✓ Anomaly detection
- ✓ Generative models (VAE)
- ✓ Feature learning from unlabeled data
- ✗ Need interpretability
- ✗ Small datasets

---

## 📊 Algorithm Comparison

| Algorithm | Type | K Specify | Speed | Clusters | Outliers |
|-----------|------|-----------|-------|----------|----------|
| K-Means | Clustering | ✓ Manual | ⚡⚡⚡ | Spherical | Sensitive |
| Hierarchical | Clustering | ✗ Via cut | ⚡ | Any shape | Okay |
| DBSCAN | Clustering | ✗ Automatic | ⚡⚡ | Any shape | ✓ Identifies |
| GMM | Clustering | ✓ Manual | ⚡⚡ | Gaussian | Okay |
| PCA | Dim. Red. | ✓ Manual | ⚡⚡⚡ | Linear | - |
| t-SNE | Visualization | ✓ Manual | 🐢 | Local structure | - |
| UMAP | Dim. Red. | ✓ Manual | ⚡⚡ | Non-linear | - |
| Autoencoder | Dim. Red. | ✓ Manual | 🐢 | Non-linear | - |

---

## 💡 Interview Questions

### Conceptual Questions

**1. Explain the difference between supervised and unsupervised learning.**

*Good Answer:*
"Supervised learning learns from labeled data (features + target), while unsupervised learning learns patterns from unlabeled data only.

Supervised: Find function $f(x) \to y$ that maps inputs to known outputs.
Unsupervised: Discover structure in data directly.

Examples:
- Supervised: Image classification (labeled images), house price prediction (labeled prices)
- Unsupervised: Customer segmentation (no labels), image clustering (group similar images)

Unsupervised is harder because no ground truth to validate against, but unlabeled data is abundant."

**2. How do you choose between K-means and DBSCAN?**

*Good Answer:*
"Use K-means when:
- You know approximate number of clusters (or can estimate K)
- Clusters are roughly spherical
- Speed is important
- You have moderate dataset size

Use DBSCAN when:
- Don't know how many clusters exist
- Clusters have arbitrary shapes
- You want outlier detection
- Density varies across clusters

Key difference: K-means requires specifying K upfront; DBSCAN finds clusters automatically but requires parameter tuning (eps, min_pts)."

**3. What is the curse of dimensionality and how does it affect unsupervised learning?**

*Good Answer:*
"Curse of dimensionality: In high-dimensional spaces, distances become unintuitive and data becomes sparse.

Effects on unsupervised learning:
1. Distance metrics become less meaningful (all distances converge to similar values)
2. Clustering becomes harder (curse affects K-means, DBSCAN, hierarchical)
3. Computational complexity explodes
4. Need exponentially more data to maintain density

Solutions:
- Feature selection (remove irrelevant features)
- Dimensionality reduction (PCA, UMAP, autoencoders)
- Specialized algorithms for high-dimensional data
- Proper feature scaling/normalization"

**4. Explain how PCA works and why we use it.**

*Good Answer:*
"PCA finds principal components—orthogonal directions in feature space that capture maximum variance.

Algorithm:
1. Standardize features
2. Compute covariance matrix
3. Find eigenvectors/eigenvalues
4. Keep top K eigenvectors (largest eigenvalues)
5. Project data onto these K directions

Why use it:
- Visualization: Reduce to 2D/3D for plotting
- Efficiency: Reduce computation in downstream tasks
- Noise reduction: Keep only important variance
- Interpretability: Find meaningful latent factors

Limitation: Only captures linear relationships. Non-linear methods (t-SNE, UMAP, autoencoders) needed for complex manifolds."

**5. What's the difference between K-means and Gaussian Mixture Models?**

*Good Answer:*
"Both partition data into K clusters but differently:

K-Means:
- Hard assignment: Each point belongs to exactly one cluster
- Distance-based: Points assigned to closest centroid
- Non-probabilistic
- Faster; assumes spherical clusters

GMM:
- Soft assignment: Each point has probability for each cluster
- Probabilistic: Explicitly models cluster distributions
- Likelihood-based optimization (EM algorithm)
- More flexible; can model elongated clusters

Choose K-means for: Speed, interpretability, hard assignments.
Choose GMM for: Soft assignments, uncertainty quantification, likelihood-based model selection (BIC/AIC)."

### Implementation Questions

**6. Implement K-means from scratch.**

*Good Answer (Python):*
```python
import numpy as np

class KMeans:
    def __init__(self, n_clusters=3, max_iter=100, random_state=None):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.random_state = random_state
        
    def fit(self, X):
        np.random.seed(self.random_state)
        
        # Initialize centroids
        idx = np.random.choice(X.shape[0], self.n_clusters, replace=False)
        self.centroids = X[idx].copy()
        
        for iteration in range(self.max_iter):
            # Assign points to nearest centroid
            distances = np.sqrt(((X - self.centroids[:, np.newaxis])**2).sum(axis=2))
            labels = np.argmin(distances, axis=0)
            
            # Update centroids
            new_centroids = np.array([X[labels==k].mean(axis=0) 
                                      for k in range(self.n_clusters)])
            
            # Check convergence
            if np.allclose(self.centroids, new_centroids):
                break
                
            self.centroids = new_centroids
        
        self.labels_ = labels
        return self
    
    def predict(self, X):
        distances = np.sqrt(((X - self.centroids[:, np.newaxis])**2).sum(axis=2))
        return np.argmin(distances, axis=0)
```

**7. How would you select optimal K for K-means?**

*Good Answer:*
"Use one or combination of these methods:

1. Elbow Method:
```python
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

wcss = []
K_range = range(1, 10)
for k in K_range:
    kmeans = KMeans(n_clusters=k)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)  # WCSS

plt.plot(K_range, wcss)
plt.xlabel('K')
plt.ylabel('WCSS')
plt.show()  # Look for elbow
```

2. Silhouette Score:
```python
from sklearn.metrics import silhouette_score

scores = []
for k in range(2, 10):
    kmeans = KMeans(n_clusters=k)
    labels = kmeans.fit_predict(X)
    score = silhouette_score(X, labels)
    scores.append(score)

optimal_k = scores.index(max(scores)) + 2
```

3. Gap Statistic:
Compare WCSS to random data reference."

**8. Explain the difference between t-SNE and PCA for visualization.**

*Good Answer:*
"Both reduce dimensionality for visualization but differently:

PCA:
- Linear transformation
- Preserves global structure and variance
- Fast; deterministic
- Good for overall data distribution
- Distances meaningful

t-SNE:
- Non-linear (preserves local structure)
- Preserves neighborhood relationships
- Slower; non-deterministic
- Excellent for cluster visualization
- Distances NOT meaningful (only local structure)

Use PCA for: Understanding overall variance, quick exploration
Use t-SNE for: Understanding clusters, detailed exploration

Important: t-SNE is for visualization only, not preprocessing for ML models (since it's non-parametric)."

---

## ✅ Key Takeaways

1. **Unsupervised Learning**: Find patterns in unlabeled data without target variables

2. **Clustering**: Group similar points; methods vary by shape assumptions and parameters

3. **K-Means**: Simple, fast, popular; requires specifying K; sensitive to initialization (use K-means++)

4. **DBSCAN**: Finds arbitrary shapes; identifies outliers; requires tuning eps and min_pts

5. **Hierarchical**: Builds tree of nested clusters; interpretable dendrogram; slow for large data

6. **GMM**: Probabilistic model; soft assignments; EM algorithm for optimization

7. **PCA**: Linear dimensionality reduction; preserves variance; good for visualization and efficiency

8. **t-SNE**: Non-linear; preserves local structure; excellent for visualization but non-parametric

9. **UMAP**: Like t-SNE but faster; parametric; good for both visualization and preprocessing

10. **Autoencoders**: Neural networks for non-linear dimensionality reduction; powerful but complex

11. **Curse of Dimensionality**: High dimensions make distances unintuitive; address with dimensionality reduction

12. **No Ground Truth**: Unsupervised learning harder to evaluate; use domain knowledge and multiple metrics

---

[← Back to Machine Learning](./README.md)
