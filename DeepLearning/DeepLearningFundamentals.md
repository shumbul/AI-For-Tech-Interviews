# Deep Learning Fundamentals

## 📚 Overview

Deep learning is a subset of machine learning that uses multi-layered neural networks (deep neural networks) to learn representations of data at different levels of abstraction. Unlike shallow machine learning methods, deep learning can automatically discover the representations needed for detection or classification from raw input.

**Key Characteristics:**
- Multiple layers of non-linear transformations
- Learns hierarchical representations
- Requires significant computational resources
- Benefits from large amounts of data
- Enables end-to-end learning

**Why "Deep"?**
- Traditional neural networks have 1-2 hidden layers (shallow)
- Deep networks have many layers (10-1000+)
- Each layer learns increasingly abstract features

## 🧠 Neural Networks Basics

### 1. Artificial Neuron (Perceptron)

**Structure:**
```
        w1
    x1 ──┐
        w2 │    ┌──────────┐     ┌──────────┐
    x2 ────┼──→ │ Σ + b    │ ──→ │ σ (x)    │ ──→ y
        w3 │    └──────────┘     └──────────┘
    x3 ──┐
    b (bias)
```

**Mathematical Formulation:**
$$z = \sum_{i=1}^{n} w_i x_i + b = w^T x + b$$
$$a = \sigma(z)$$

Where:
- $w$: Weights
- $b$: Bias
- $\sigma$: Activation function
- $a$: Activation (output)

### 2. Multi-Layer Perceptron (MLP)

**Architecture:**
- **Input Layer**: Receives raw features
- **Hidden Layers**: Learn intermediate representations
- **Output Layer**: Produces final predictions

**Universal Approximation Theorem:**
- A neural network with one hidden layer can approximate any continuous function
- Multiple layers improve efficiency and expressiveness

**Example Architecture:**
```
Input Layer    Hidden Layer 1    Hidden Layer 2    Output Layer
     x1 ──────────┐                                    ┐
     x2 ────────→ h1 ──────────┐                      y1 (class 1)
     x3 ────────┐              h3 ─────────────→ 
     x4         h2 ────────────┘                  y2 (class 2)
                                                   └
```

### 3. Forward Pass (Inference)

**Layer Computation:**
For each layer $l$:
$$Z^{[l]} = W^{[l]}A^{[l-1]} + b^{[l]}$$
$$A^{[l]} = \sigma(Z^{[l]})$$

Where:
- $Z^{[l]}$: Pre-activation (logits)
- $A^{[l]}$: Post-activation (output)
- $W^{[l]}$: Weight matrix
- $b^{[l]}$: Bias vector

**Example (3-layer network):**
$$Z^{[1]} = W^{[1]}X + b^{[1]}$$
$$A^{[1]} = \sigma_1(Z^{[1]})$$
$$Z^{[2]} = W^{[2]}A^{[1]} + b^{[2]}$$
$$A^{[2]} = \sigma_2(Z^{[2]})$$
$$Z^{[3]} = W^{[3]}A^{[2]} + b^{[3]}$$
$$A^{[3]} = \sigma_3(Z^{[3]})$$

## 🔄 Backpropagation

### Core Concept

Backpropagation is the algorithm for computing gradients of the loss with respect to all parameters in the network. It uses the **chain rule** of calculus to efficiently propagate errors backward through layers.

**Why Backpropagation?**
- Efficient gradient computation: $O(n)$ instead of $O(n^2)$
- Enables training of deep networks
- Foundation of modern deep learning

### Chain Rule Review

**Single Variable:**
$$\frac{dy}{dx} = \frac{dy}{du} \cdot \frac{du}{dx}$$

**Multiple Variables:**
$$\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y} \cdot \frac{\partial y}{\partial x}$$

**Composition:**
$$\frac{\partial L}{\partial w} = \frac{\partial L}{\partial a} \cdot \frac{\partial a}{\partial z} \cdot \frac{\partial z}{\partial w}$$

### Backpropagation Algorithm

**Step 1: Compute Loss Gradient**
$$\frac{\partial L}{\partial A^{[L]}} = \frac{\partial}{\partial A^{[L]}} \text{Loss}(A^{[L]}, Y)$$

**Step 2: Backward Through Each Layer**
For layer $l$ from $L$ to $1$:

$$\frac{\partial L}{\partial Z^{[l]}} = \frac{\partial L}{\partial A^{[l]}} \cdot \sigma'(Z^{[l]})$$

$$\frac{\partial L}{\partial W^{[l]}} = \frac{\partial L}{\partial Z^{[l]}} \cdot (A^{[l-1]})^T$$

$$\frac{\partial L}{\partial b^{[l]}} = \sum_{i} \frac{\partial L}{\partial Z^{[l]}_i}$$

$$\frac{\partial L}{\partial A^{[l-1]}} = (W^{[l]})^T \cdot \frac{\partial L}{\partial Z^{[l]}}$$

**Step 3: Update Parameters**
$$W^{[l]} := W^{[l]} - \alpha \frac{\partial L}{\partial W^{[l]}}$$

$$b^{[l]} := b^{[l]} - \alpha \frac{\partial L}{\partial b^{[l]}}$$

### Computational Graph

Represents operations as directed acyclic graph (DAG):

```
        x ──┐
            │ (matrix mult)
        w ──┤───→ z ──┐
            │        │ (activation)
            b ──────│───→ a ──┐
                              │ (loss)
                          y ──┤───→ L
```

**Forward Pass (blue):** Compute activations
**Backward Pass (red):** Compute gradients

## 🎯 Activation Functions

### Purpose
- Introduce non-linearity into the network
- Enable learning of complex patterns
- Without activation, deep networks become linear transformations

**Why Non-linearity?**
- Composition of linear functions is still linear
- Cannot learn non-linear patterns without activation functions

### Common Activation Functions

#### 1. Sigmoid (Logistic)
$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

**Derivative:**
$$\sigma'(z) = \sigma(z)(1 - \sigma(z))$$

**Range:** $(0, 1)$

**Properties:**
- ✓ Smooth gradient
- ✓ Historical importance
- ✗ Vanishing gradient problem
- ✗ Not zero-centered output
- ✗ Computationally expensive (exponential)

**Usage:**
- Binary classification output layer
- Limited use in hidden layers (vanishing gradient)

#### 2. Tanh (Hyperbolic Tangent)
$$\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}} = \frac{2}{1 + e^{-2z}} - 1$$

**Derivative:**
$$\tanh'(z) = 1 - \tanh^2(z)$$

**Range:** $(-1, 1)$

**Properties:**
- ✓ Zero-centered output (better convergence)
- ✓ Stronger gradients than sigmoid
- ✗ Still suffers from vanishing gradients
- ✓ Better than sigmoid for hidden layers

**Usage:**
- RNNs and LSTMs
- Hidden layers when sigmoid problematic

#### 3. ReLU (Rectified Linear Unit)
$$\text{ReLU}(z) = \max(0, z)$$

**Derivative:**
$$\text{ReLU}'(z) = \begin{cases} 1 & \text{if } z > 0 \\ 0 & \text{if } z \leq 0 \end{cases}$$

**Range:** $[0, \infty)$

**Properties:**
- ✓ Computationally efficient
- ✓ Solves vanishing gradient (for positive activations)
- ✓ Sparse activation (some neurons inactive)
- ✗ Dead ReLU problem (neurons with $z < 0$ never activate)
- ✗ Not differentiable at $z = 0$ (in practice, use subgradient)

**Dead ReLU Problem:**
- Neurons output 0 for all inputs
- Gradients become 0
- Parameters never update
- Solution: Use learning rate scheduling, batch normalization

**Usage:**
- Most common in hidden layers
- Industry standard for CNNs and MLPs

#### 4. Leaky ReLU
$$\text{LeakyReLU}(z) = \begin{cases} z & \text{if } z > 0 \\ \alpha z & \text{if } z \leq 0 \end{cases}$$

Typical $\alpha = 0.01$

**Derivative:**
$$\text{LeakyReLU}'(z) = \begin{cases} 1 & \text{if } z > 0 \\ \alpha & \text{if } z \leq 0 \end{cases}$$

**Properties:**
- ✓ Prevents dead ReLU
- ✓ Allows gradient flow for negative values
- ✓ Slightly better than ReLU empirically
- ✗ Not much improvement in practice

**Usage:**
- GANs (helps training stability)
- When dead ReLU is concern

#### 5. ELU (Exponential Linear Unit)
$$\text{ELU}(z) = \begin{cases} z & \text{if } z > 0 \\ \alpha(e^z - 1) & \text{if } z \leq 0 \end{cases}$$

**Derivative:**
$$\text{ELU}'(z) = \begin{cases} 1 & \text{if } z > 0 \\ \alpha e^z & \text{if } z \leq 0 \end{cases}$$

**Properties:**
- ✓ Smoother negative region
- ✓ Closer to zero mean
- ✗ Computationally expensive (exponential)

**Usage:**
- When computational cost acceptable
- Deep networks where zero-mean important

#### 6. GELU (Gaussian Error Linear Unit)
$$\text{GELU}(z) = z \cdot \Phi(z)$$

Where $\Phi(z)$ is the cumulative distribution function of Gaussian.

**Approximation:**
$$\text{GELU}(z) \approx 0.5z\left(1 + \tanh\left(\sqrt{\frac{2}{\pi}}(z + 0.044715z^3)\right)\right)$$

**Properties:**
- ✓ Smooth and non-monotonic
- ✓ Used in transformers (BERT, GPT)
- ✗ Slightly more computationally expensive

**Usage:**
- Transformers and modern architectures
- State-of-the-art NLP models

#### 7. Softmax (Output Layer)
$$\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

**Properties:**
- ✓ Produces probability distribution
- ✓ Outputs sum to 1
- ✓ Standard for multi-class classification

**Usage:**
- Multi-class classification output layer
- Attention mechanisms (normalizing weights)

### Activation Function Comparison

| Function | Range | Speed | Gradient | Usage |
|----------|-------|-------|----------|-------|
| Sigmoid | (0,1) | Slow | Vanishing | Output layer (binary) |
| Tanh | (-1,1) | Slow | Weak | RNNs, limited |
| ReLU | [0,∞) | Fast | Strong | **Most common** |
| Leaky ReLU | (-∞,∞) | Fast | Strong | GANs |
| ELU | (-α,∞) | Slow | Strong | Deep networks |
| GELU | (-∞,∞) | Moderate | Strong | Transformers |
| Softmax | (0,1) | Moderate | - | Multi-class output |

## 📊 Loss Functions

### Classification

#### Cross-Entropy Loss
**Binary Classification:**
$$L = -[y\log(p) + (1-y)\log(1-p)]$$

**Multi-class Classification:**
$$L = -\sum_{i=1}^{C} y_i \log(p_i)$$

**Properties:**
- ✓ Standard for classification
- ✓ Penalizes confident wrong predictions
- ✓ Scales with probability

**When to use:**
- Classification with softmax output

#### Focal Loss
$$L = -\alpha_t(1 - p_t)^\gamma \log(p_t)$$

Where:
- $p_t$: Probability of correct class
- $\gamma$: Focusing parameter (typically 2)
- $\alpha_t$: Weighting factor

**Purpose:**
- Addresses class imbalance
- Down-weights easy examples
- Focuses on hard examples

**When to use:**
- Imbalanced classification
- Hard example mining

### Regression

#### Mean Squared Error (MSE)
$$\text{MSE} = \frac{1}{n}\sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$

**Properties:**
- ✓ Simple and differentiable
- ✗ Penalizes outliers heavily
- ✗ Large errors dominate

**When to use:**
- Standard regression
- When outliers are important

#### Mean Absolute Error (MAE)
$$\text{MAE} = \frac{1}{n}\sum_{i=1}^{n} |y_i - \hat{y}_i|$$

**Properties:**
- ✓ Robust to outliers
- ✓ Same scale as predictions
- ✗ Not differentiable at 0
- ✗ Harder optimization

**When to use:**
- Outlier-prone data
- When interpretability important

#### Huber Loss
$$L = \begin{cases} \frac{1}{2}(y - \hat{y})^2 & \text{if } |y - \hat{y}| \leq \delta \\ \delta(|y - \hat{y}| - \frac{\delta}{2}) & \text{otherwise} \end{cases}$$

**Properties:**
- ✓ Combines MSE and MAE
- ✓ Robust and smooth
- ✓ Differentiable everywhere

**When to use:**
- When robustness and smoothness both important
- Hybrid approach

## 🎓 Training Neural Networks

### 1. Initialization

**Why Initialization Matters:**
- Bad initialization → poor convergence
- Symmetric initialization → neurons learn identical patterns
- Scales affect gradient flow

#### Xavier/Glorot Initialization
$$W \sim U\left[-\sqrt{\frac{6}{n_{in} + n_{out}}}, \sqrt{\frac{6}{n_{in} + n_{out}}}\right]$$

**Purpose:**
- Maintain variance of activations across layers
- Works well with sigmoid/tanh

#### He Initialization
$$W \sim N\left(0, \sqrt{\frac{2}{n_{in}}}\right)$$

**Purpose:**
- Account for ReLU's effect on variance
- Standard for ReLU networks
- More aggressive than Xavier

**When to use:**
- ReLU and variants
- Modern networks

#### Orthogonal Initialization
- Initialize weight matrices as orthogonal
- Preserves gradient magnitude
- Used in RNNs

### 2. Batch Size Effect

**Small Batch Size:**
- ✓ Noisy gradients (regularization effect)
- ✓ Less memory
- ✗ Slower convergence
- ✗ Noisier optimization

**Large Batch Size:**
- ✓ Stable gradient estimates
- ✓ Better GPU utilization
- ✗ May converge to sharp minima (poor generalization)
- ✗ Requires higher learning rates

**Recommended:**
- 32-256 for standard tasks
- Larger for stable gradient estimates
- Consider memory constraints

### 3. Learning Rate

**Learning Rate Too Small:**
- ✗ Very slow convergence
- ✓ More stable
- ✓ Better final solution possible

**Learning Rate Too Large:**
- ✓ Fast initial progress
- ✗ May diverge
- ✗ Overshoots optima

**Typical Range:**
- 0.001 - 0.1 for Adam
- 0.01 - 1.0 for SGD

**Learning Rate Scheduling:**
- Start high, decay over time
- Warmup for stability
- Cosine annealing for better convergence

### 4. Number of Epochs

**Overfitting Risk:**
- Early stopping when validation loss increases
- Monitor train vs validation loss gap

**Training Dynamics:**
- Train loss decreases (model learning)
- Validation loss decreases (generalization)
- Divergence → overfitting

## 💡 Common Training Issues and Solutions

### Vanishing Gradient Problem
**Symptom:** Early layers learn very slowly

**Cause:**
- Chain rule multiplies small gradients
- Sigmoid/tanh derivative ≤ 0.25
- Example: $\sigma'(0) = 0.25$

**Solution:**
1. Use ReLU instead of sigmoid/tanh
2. Batch normalization
3. Skip connections (ResNets)
4. Layer normalization
5. Gradient clipping

### Exploding Gradient Problem
**Symptom:** Loss becomes NaN or diverges

**Cause:**
- Large gradients accumulate
- Large weight initializations
- Deep networks

**Solution:**
1. Gradient clipping
$$\text{clip}(g, v) = \frac{g \cdot v}{||g|| + \epsilon}$$
2. Weight normalization
3. Spectral normalization
4. Careful initialization

### Dying ReLU
**Symptom:** Neurons output 0 for all inputs

**Cause:**
- Negative pre-activations
- Large negative bias
- High learning rate

**Solution:**
1. Use Leaky ReLU
2. Batch normalization
3. Lower learning rate
4. Proper initialization

## 📈 Generalization and Overfitting

### Bias-Variance Tradeoff

**High Bias (Underfitting):**
- Model too simple
- Poor training accuracy
- Poor test accuracy
- Solution: Increase model capacity

**High Variance (Overfitting):**
- Model too complex
- Good training accuracy
- Poor test accuracy
- Solution: Regularization, more data

### Indicators

**Underfitting:**
- Both train and test loss high
- Large train-test gap

**Overfitting:**
- Low train loss, high test loss
- Large train-test gap
- Gap widens with training

**Good Fit:**
- Both train and test loss low
- Small gap (similar losses)

## 🎓 Interview Questions

1. **Explain backpropagation and the chain rule**
   - Chain rule: Multiply local gradients to get gradient w.r.t. input
   - Backpropagation efficiently computes gradients for all parameters
   - Enables gradient descent optimization

2. **What is the vanishing gradient problem?**
   - Gradients become extremely small in deep networks
   - Sigmoid/tanh derivatives ≤ 0.25
   - Early layers learn very slowly
   - Solutions: ReLU, batch norm, skip connections

3. **Compare different activation functions**
   - Sigmoid: Historical, not recommended for hidden layers
   - ReLU: Fast, most common, dead ReLU problem
   - Tanh: Better than sigmoid, still vanishing gradient
   - GELU: Modern, used in transformers
   - Leaky ReLU: Prevents dead ReLU

4. **Why is initialization important?**
   - Bad initialization → poor convergence
   - Must break symmetry (different weights)
   - Must maintain activation variance
   - Xavier for sigmoid/tanh, He for ReLU

5. **What is the difference between batch size and learning rate?**
   - Batch size: How many samples per gradient update
   - Learning rate: Step size for parameter updates
   - Both affect convergence and generalization

6. **How do you detect and fix overfitting?**
   - Monitor train vs validation loss
   - If gap widens: overfitting
   - Solutions: Regularization (L2, dropout), more data, early stopping

7. **Explain the universal approximation theorem**
   - Any continuous function can be approximated by one-hidden-layer MLP
   - Multiple layers improve efficiency
   - Explains why deep learning works

8. **What is the relationship between network depth and expressiveness?**
   - Deeper networks learn hierarchical features
   - Each layer builds on previous representations
   - Exponentially more expressive with depth (vs. width)
   - But harder to train (vanishing gradient)

9. **How does batch normalization help training?**
   - Normalizes inputs to each layer
   - Reduces internal covariate shift
   - Allows higher learning rates
   - Acts as regularization

10. **Compare SGD and Adam optimizer**
    - SGD: Simple, requires careful learning rate tuning
    - Adam: Adaptive learning rates, works well empirically
    - Adam faster convergence, SGD sometimes better generalization

## 🔗 Key Papers

1. **Backpropagation** (1986): Learning representations by back-propagating errors
2. **ReLU** (2011): Deep Sparse Rectifier Neural Networks
3. **Xavier Initialization** (2010): Understanding the difficulty of training deep feedforward networks
4. **He Initialization** (2015): Delving Deep into Rectifiers
5. **Batch Normalization** (2015): Batch Normalization: Accelerating Deep Network Training
6. **Layer Normalization** (2016): Layer Normalization
7. **GELU** (2016): Gaussian Error Linear Units

## 📚 Study Resources

- **3Blue1Brown Neural Network Playlist**: Visual explanation of backpropagation
- **Andrew Ng Deep Learning Specialization**: Comprehensive course
- **Fast.ai Courses**: Practical deep learning
- **CS231N (Stanford)**: CNN-focused deep learning course
- **Goodfellow et al. Deep Learning Book**: Comprehensive textbook

## ✅ Key Takeaways

1. **Neural networks** learn by adjusting weights based on prediction errors
2. **Backpropagation** efficiently computes gradients using the chain rule
3. **Activation functions** introduce non-linearity, enabling complex pattern learning
4. **ReLU** is the most common activation function
5. **Vanishing gradients** limit training of very deep networks
6. **Initialization** matters: Xavier for sigmoid/tanh, He for ReLU
7. **Batch normalization** stabilizes training and allows faster learning
8. **Overfitting** occurs when model complexity exceeds data complexity
9. **Regularization** (L2, dropout, early stopping) helps generalization
10. **Learning rate** and **batch size** are critical hyperparameters
11. **Gradient descent** converges to local minima in non-convex optimization
12. **Deep learning** succeeds due to hierarchy of learned representations

---
[← Back to Deep Learning](./README.md)
