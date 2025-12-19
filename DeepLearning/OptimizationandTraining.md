# Optimization and Training

## 📚 Overview

Optimization and training are crucial aspects of deep learning that determine whether a model converges effectively, generalizes well, and achieves good performance. This covers optimizers, learning rate scheduling, batch normalization, and best practices for training deep neural networks.

**Key Topics:**
- Gradient descent variants
- Adaptive optimizers (Adam, RMSprop, etc.)
- Learning rate scheduling
- Batch normalization
- Training strategies and best practices

## 🎯 Gradient Descent Variants

### 1. Batch Gradient Descent (BGD)

**Update Rule:**
$$\theta := \theta - \alpha \nabla_\theta J(\theta)$$

Where:
- $\theta$: Parameters
- $\alpha$: Learning rate
- $\nabla_\theta J(\theta)$: Gradient over entire dataset

**Process:**
1. Compute gradient on entire training set
2. Update parameters once per epoch
3. Use for next iteration

**Advantages:**
- ✓ Stable gradient estimates
- ✓ Converges smoothly
- ✓ Guaranteed convergence (convex)

**Disadvantages:**
- ✗ Very slow (updates only once per epoch)
- ✗ Huge memory requirement (entire dataset)
- ✗ Can get stuck in local minima

**When to use:**
- Very small datasets
- When stability is critical

### 2. Stochastic Gradient Descent (SGD)

**Update Rule:**
$$\theta := \theta - \alpha \nabla_\theta J(\theta; x^{(i)}, y^{(i)})$$

Updates on single sample per iteration

**Process:**
1. Sample one example $(x^{(i)}, y^{(i)})$
2. Compute gradient
3. Update parameters
4. Repeat for each sample

**Advantages:**
- ✓ Very fast updates
- ✓ Low memory requirement
- ✓ Can escape local minima (noise helps)
- ✓ Can process data online

**Disadvantages:**
- ✗ Very noisy gradients
- ✗ Oscillates around optimum
- ✗ Converges slower in terms of epochs
- ✗ Requires careful learning rate tuning

**When to use:**
- Large datasets
- Online learning settings
- When memory is limited

### 3. Mini-Batch Gradient Descent

**Update Rule:**
$$\theta := \theta - \alpha \nabla_\theta J(\theta; B)$$

Where $B$ is a batch of samples (typically 32-256)

**Process:**
1. Sample mini-batch of $m$ samples
2. Compute average gradient on batch
3. Update parameters
4. Repeat for each batch

**Advantages:**
- ✓ Good balance between speed and stability
- ✓ GPU-friendly (parallel computation)
- ✓ Reasonable memory usage
- ✓ Faster convergence than BGD

**Disadvantages:**
- ✗ Still requires learning rate tuning
- ✗ May not converge smoothly

**Recommended:**
- Standard in practice
- Batch sizes: 32, 64, 128, 256

**Batch Size Effects:**
- Small batch: Noisier gradients (regularization), lower memory
- Large batch: Stabler gradients, sharper minima, poor generalization

## 🚀 Optimization Algorithms

### 1. Momentum

**Intuition:** Accumulate velocity in direction of negative gradient

**Update Rule:**
$$v := \gamma v + \nabla_\theta J(\theta)$$
$$\theta := \theta - \alpha v$$

Where $\gamma$ is momentum coefficient (typically 0.9)

**Interpretation:**
- $v$: Velocity (accumulated gradient)
- Momentum term: Jump further in consistent direction
- Oscillations damped through averaging

**Effect:**
- Accelerates convergence in relevant directions
- Dampens oscillations in perpendicular directions
- Helps escape shallow local minima

**Advantages:**
- ✓ Faster convergence
- ✓ Better escape from local minima
- ✓ Smoother updates

**Disadvantages:**
- ✗ One additional hyperparameter
- ✗ May overshoot optima

### 2. Nesterov Accelerated Gradient (NAG)

**Update Rule:**
$$v := \gamma v + \nabla_\theta J(\theta - \alpha \gamma v)$$
$$\theta := \theta - \alpha v$$

Key difference: Evaluate gradient at lookahead point

**Advantages:**
- ✓ Looks ahead before gradient calculation
- ✓ Better convergence than standard momentum
- ✓ More responsive to gradient changes

**Effect:**
- More informed momentum decisions
- Slightly better performance than standard momentum

### 3. AdaGrad (Adaptive Gradient)

**Motivation:** Different parameters should have different learning rates

**Update Rule:**
$$g_t := g_{t-1} + (\nabla_\theta J(\theta))^2$$
$$\theta := \theta - \frac{\alpha}{\sqrt{g_t} + \epsilon} \odot \nabla_\theta J(\theta)$$

Where $\odot$ is element-wise multiplication

**Characteristics:**
- Accumulates sum of squared gradients
- Learning rate decreases for parameters with large gradients
- Adaptive per-parameter learning rates

**Advantages:**
- ✓ No manual learning rate tuning per parameter
- ✓ Good for sparse data
- ✓ Works well for NLP (sparse embeddings)

**Disadvantages:**
- ✗ Learning rate always decreases (monotonic)
- ✗ May stop learning prematurely
- ✗ Usually worse than Adam in practice

### 4. RMSprop (Root Mean Square Propagation)

**Update Rule:**
$$v := \gamma v + (1-\gamma)(\nabla_\theta J(\theta))^2$$
$$\theta := \theta - \frac{\alpha}{\sqrt{v} + \epsilon} \odot \nabla_\theta J(\theta)$$

Divides by exponential moving average of squared gradients

**Characteristics:**
- Adaptive learning rate per parameter
- Uses exponential moving average (not cumulative)
- Learning rate doesn't monotonically decrease

**Advantages:**
- ✓ Fixes AdaGrad's issue of learning rate collapse
- ✓ Adaptive learning rates
- ✓ Works well in practice

**Disadvantages:**
- ✗ Another hyperparameter ($\gamma$)
- ✗ Less popular than Adam

**Typical $\gamma$:** 0.9 or 0.99

### 5. Adam (Adaptive Moment Estimation)

**Update Rule:**
$$m_t := \beta_1 m_{t-1} + (1-\beta_1)\nabla_\theta J(\theta)$$
$$v_t := \beta_2 v_{t-1} + (1-\beta_2)(\nabla_\theta J(\theta))^2$$

**Bias Correction:**
$$\hat{m}_t := \frac{m_t}{1-\beta_1^t}$$
$$\hat{v}_t := \frac{v_t}{1-\beta_2^t}$$

**Parameter Update:**
$$\theta := \theta - \frac{\alpha}{\sqrt{\hat{v}_t} + \epsilon} \odot \hat{m}_t$$

Where:
- $m_t$: First moment (mean) of gradient
- $v_t$: Second moment (variance) of gradient
- $\beta_1, \beta_2$: Decay rates (typically 0.9, 0.999)
- $\epsilon$: Small constant (typically 1e-8)

**Characteristics:**
- Combines momentum (first moment) and RMSprop (second moment)
- Bias correction for early iterations
- Per-parameter adaptive learning rates

**Advantages:**
- ✓ Works well in practice across many tasks
- ✓ Minimal hyperparameter tuning
- ✓ Converges faster than SGD
- ✓ Most popular optimizer

**Disadvantages:**
- ✗ May generalize worse than SGD (sharper minima)
- ✗ Requires bias correction
- ✗ More memory than SGD

**Default values:**
$$\alpha = 0.001, \beta_1 = 0.9, \beta_2 = 0.999, \epsilon = 10^{-8}$$

### 6. Other Variants

**AdamW (Adam Weight Decay):**
- Decouples weight decay from gradient update
- Better for regularization
- Recommended for modern training

**RAdam (Rectified Adam):**
- Addresses warm-up phase of Adam
- Better convergence in early epochs
- Combines advantages of Adam and SGD

**LAMB (Layer-wise Adaptive Moments):**
- Scales learning rate per layer
- Better for large-batch training
- Used in BERT pre-training

**LARS (Layer-wise Adaptive Rate Scaling):**
- Trust ratio per layer
- Enables large batch training

## 📊 Optimizer Comparison

| Optimizer | Speed | Memory | Stability | Tuning | Best For |
|-----------|-------|--------|-----------|--------|----------|
| SGD | Slow | Low | Moderate | High | Final refinement |
| Momentum | Medium | Low | Good | Medium | General use |
| AdaGrad | Medium | Medium | Good | Low | Sparse data |
| RMSprop | Fast | Medium | Good | Medium | RNNs |
| Adam | Fast | Medium | Excellent | Low | **Default choice** |
| AdamW | Fast | Medium | Excellent | Low | Modern (recommended) |
| RAdam | Fast | Medium | Excellent | Low | Warm-up phase |

## 📉 Learning Rate Scheduling

### Why Learning Rate Scheduling?

**Problem:** Fixed learning rate suboptimal throughout training

**Solution:** Adjust learning rate based on epoch or metrics

**Benefits:**
- ✓ Faster initial convergence (high learning rate)
- ✓ Better final solution (low learning rate)
- ✓ Prevents oscillations

### Common Schedules

#### 1. Step Decay

**Reduce learning rate at fixed intervals:**
$$\alpha_t = \alpha_0 \cdot \gamma^{\lfloor t / s \rfloor}$$

Where $s$ is the step size (e.g., every 10 epochs)

**Example:**
```
α = 0.1  for epochs 0-9
α = 0.01 for epochs 10-19
α = 0.001 for epochs 20-29
```

**Advantages:**
- ✓ Simple to implement
- ✓ Works well empirically
- ✓ Easy to understand

**Disadvantages:**
- ✗ Discrete jumps
- ✗ Hyperparameters ($\gamma$, $s$)

#### 2. Exponential Decay

**Smooth exponential reduction:**
$$\alpha_t = \alpha_0 e^{-kt}$$

Where $k$ controls decay rate

**Characteristics:**
- Continuous smooth decay
- Exponential form matches learning dynamics

#### 3. Polynomial Decay

**Polynomial function:**
$$\alpha_t = \alpha_0 \left(1 - \frac{t}{T}\right)^p$$

Where $p$ is polynomial power (typically 1-2)

**Linear decay** ($p=1$):
$$\alpha_t = \alpha_0 \left(1 - \frac{t}{T}\right)$$

**Advantages:**
- ✓ Flexible control via power
- ✓ Reaches zero at $t=T$
- ✓ Smooth interpolation

#### 4. Cosine Annealing

**Cosine function shape:**
$$\alpha_t = \alpha_{\min} + \frac{1}{2}(\alpha_0 - \alpha_{\min})\left(1 + \cos\left(\pi \frac{t}{T}\right)\right)$$

**Characteristics:**
- Smooth initial decay
- Slower final decay
- Reaches $\alpha_{\min}$ at $t=T$

**Advantages:**
- ✓ Popular in modern deep learning
- ✓ Works well empirically
- ✓ Used in ResNet, BERT training

**Typical parameters:**
- Initial rate: 0.1
- Minimum rate: 0 or 0.001
- Period: Total epochs

#### 5. Warm-up

**Start with low learning rate, increase to peak:**
$$\alpha_t = \alpha_0 \cdot \frac{t}{t_{\text{warm}}}, \quad t < t_{\text{warm}}$$

Then apply schedule (e.g., cosine annealing)

**Purpose:**
- Stabilize initial training
- Allow model to adjust before large updates
- Especially important for Transformers

**Typical warm-up:** 10% of total training

#### 6. ReduceLROnPlateau

**Reduce learning rate when validation loss plateaus:**
- Monitor validation metric
- Reduce learning rate if no improvement
- Factor: typically 0.5 or 0.1

**Pseudo-code:**
```
if validation_loss < best_loss:
    best_loss = validation_loss
    patience = 0
else:
    patience += 1
    if patience > threshold:
        learning_rate *= factor
        patience = 0
```

**Advantages:**
- ✓ Adaptive to actual training progress
- ✓ No epoch-based tuning needed
- ✓ Good for hyperparameter search

## 🔄 Batch Normalization

### Core Concept

Normalize layer inputs to zero mean and unit variance to stabilize training.

**Normalization Formula:**
$$\hat{x} = \frac{x - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}$$

Where:
- $\mu_B$: Batch mean
- $\sigma_B^2$: Batch variance
- $\epsilon$: Small constant (1e-5)

**Learnable Parameters:**
$$y = \gamma \hat{x} + \beta$$

- $\gamma$: Scale (learnable)
- $\beta$: Shift (learnable)

### Why It Works

1. **Reduces Internal Covariate Shift:**
   - Distribution of layer inputs changes during training
   - Makes optimization landscape smoother

2. **Allows Higher Learning Rates:**
   - More stable gradients
   - Can use 5-10x higher learning rates

3. **Regularization Effect:**
   - Adds noise via batch statistics
   - Acts as regularizer
   - Can reduce dropout need

4. **Gradient Flow:**
   - Normalizes gradients
   - Helps with backpropagation

### Training vs Inference

**Training:**
- Use batch statistics ($\mu_B$, $\sigma_B^2$)
- Gradients flow through normalization

**Inference:**
- Use running statistics (exponential moving average)
- Fixed $\mu$ and $\sigma$
- No gradients needed

**Implementation:**
```python
# Training
batch_mean = mean(batch)
batch_var = var(batch)
x_norm = (x - batch_mean) / sqrt(batch_var + eps)

# Inference
running_mean = (1 - momentum) * running_mean + momentum * batch_mean
running_var = (1 - momentum) * running_var + momentum * batch_var
x_norm = (x - running_mean) / sqrt(running_var + eps)
```

### Variants

#### Layer Normalization

**Normalize across features (not batch):**
$$\mu = \frac{1}{d}\sum_{i=1}^{d} x_i$$
$$\sigma^2 = \frac{1}{d}\sum_{i=1}^{d} (x_i - \mu)^2$$

**Advantages:**
- ✓ No batch dependence (same train/inference)
- ✓ Works with small batches
- ✓ Better for RNNs and Transformers

**Disadvantages:**
- ✗ Slightly slower
- ✗ Less effective for CNNs

#### Group Normalization

**Normalize groups of channels:**
- Intermediate between batch and layer norm
- Good when batch size small
- Used in ResNet with small batches

#### Instance Normalization

**Normalize each instance separately:**
- Used in style transfer
- Removes instance-specific information

### Benefits Summary

- ✓ 5-10x faster learning
- ✓ Less sensitive to initialization
- ✓ Regularization effect (dropout reduction)
- ✓ Better generalization
- ✓ Smoother loss landscape

## 🎓 Training Best Practices

### 1. Initialization Strategy

**For ReLU networks (He Initialization):**
$$W \sim N\left(0, \sqrt{\frac{2}{n_{\text{in}}}}\right)$$

**For sigmoid/tanh (Xavier Initialization):**
$$W \sim U\left[-\sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}}, \sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}}\right]$$

**Biases:** Initialize to 0 (usually safe)

### 2. Data Normalization

**Zero-mean and unit-variance:**
$$x_{\text{norm}} = \frac{x - \mu}{\sigma}$$

Compute $\mu$ and $\sigma$ on training set only!

**For images:**
- Typically normalize to [-1, 1] or [0, 1]
- Use ImageNet statistics if pre-trained

### 3. Loss Function Selection

**Classification:**
- Cross-entropy with softmax output
- Focal loss for imbalanced data

**Regression:**
- MSE for normal distributions
- MAE for outlier-prone data
- Huber loss for hybrid approach

### 4. Hyperparameter Selection

**Learning Rate:**
- Start with 0.001-0.1
- Use learning rate scheduler
- Reduce if loss oscillates

**Batch Size:**
- Start with 32-128
- Larger for stable gradients
- Limited by GPU memory

**Number of Epochs:**
- Use early stopping based on validation
- Monitor train/validation loss gap

**Regularization:**
- L2 weight decay: 1e-4 to 1e-5
- Dropout: 0.5 for fully connected, 0.1-0.3 for CNN
- Increase if overfitting

### 5. Training Dynamics Monitoring

**Key Metrics:**
1. **Training Loss:** Should decrease monotonically
2. **Validation Loss:** Should decrease then plateau
3. **Train/Val Gap:** Indicator of overfitting
4. **Learning Rate:** Track schedule progress
5. **Gradient Norm:** Should be stable, not vanishing/exploding

**Warning Signs:**
- Loss NaN: Learning rate too high, exploding gradients
- Loss not decreasing: Learning rate too low, bad initialization
- Training loss decreasing, validation increasing: Overfitting
- Volatile loss: Batch size too small or learning rate too high

### 6. Gradient Checking

**Verify backpropagation implementation:**
$$\frac{\partial L}{\partial \theta} \approx \frac{L(\theta + h) - L(\theta - h)}{2h}$$

Where $h$ is small (e.g., 1e-5)

**Process:**
1. Compute analytical gradient via backprop
2. Compute numerical gradient via finite differences
3. Check relative error: $\frac{|\text{analytical} - \text{numerical}|}{|\text{analytical}| + |\text{numerical}|}$
4. Should be < 1e-7 for correctness

### 7. Fine-tuning Pre-trained Models

**Steps:**
1. Load pre-trained weights
2. Freeze early layers (or all)
3. Replace classification head
4. Train with small learning rate (0.0001-0.0001)
5. Gradually unfreeze layers if needed

**Learning Rates:**
- Early layers: Very low (1e-5 to 1e-4)
- Last layers: Higher (1e-3 to 1e-4)
- Use layer-wise learning rate decay

## 🎓 Interview Questions

1. **Compare SGD, Momentum, and Adam**
   - SGD: Simple, may generalize better, requires tuning
   - Momentum: Accelerates convergence, smoother
   - Adam: Adaptive rates, fast, default choice

2. **Why does Adam have bias correction?**
   - First and second moments initialized at zero
   - Early iterations have downward bias
   - Correction: Divide by $(1-\beta^t)$
   - Becomes negligible after warm-up

3. **When would you use SGD over Adam?**
   - Final fine-tuning (sharper minima)
   - When generalization critical
   - When computational cost matters
   - Custom optimization needs

4. **Explain learning rate scheduling**
   - Start high for fast initial progress
   - Decrease over time for fine-tuning
   - Common: Step decay, cosine annealing
   - Prevents oscillations at optimum

5. **What is batch normalization and why does it help?**
   - Normalizes layer inputs to zero mean, unit variance
   - Reduces internal covariate shift
   - Allows 5-10x higher learning rates
   - Acts as regularization

6. **Difference between batch norm and layer norm**
   - Batch norm: Normalizes across batch dimension
   - Layer norm: Normalizes across feature dimension
   - Layer norm better for RNNs/Transformers
   - Batch norm better for CNNs

7. **How do you detect exploding/vanishing gradients?**
   - Monitor gradient norms during training
   - Loss becomes NaN: Exploding gradient
   - Loss plateaus early: Vanishing gradient
   - Plot gradient histogram

8. **What is warm-up in learning rate scheduling?**
   - Start with low learning rate, increase linearly
   - Stabilizes initial training phase
   - Especially important for Transformers
   - Typical: 10% of total training steps

9. **How do you handle overfitting?**
   - Add regularization (L2, dropout)
   - Use more data or augmentation
   - Reduce model capacity
   - Early stopping on validation
   - Batch normalization

10. **What is ReduceLROnPlateau?**
    - Monitor validation metric
    - Reduce learning rate if no improvement
    - Adaptive to actual training progress
    - Useful when progress stalls

## 🔗 Key Papers

1. **SGD with Momentum** (1964): Momentum-based optimization in optimization
2. **Nesterov Acceleration** (1983): A faster gradient method
3. **AdaGrad** (2011): Adaptive Subgradient Methods
4. **RMSprop** (2012): Geoffrey Hinton's lecture notes
5. **Adam** (2014): Adam: A Method for Stochastic Optimization
6. **Batch Normalization** (2015): Batch Normalization: Accelerating Deep Network Training
7. **Layer Normalization** (2016): Layer Normalization
8. **AdamW** (2019): Decoupled Weight Decay Regularization
9. **LARS** (2017): Large Batch Optimization for Deep Learning
10. **Warmup** (2016): BERT uses warmup scheduler

## 📚 Study Resources

### Optimizer Implementations
- PyTorch: torch.optim (SGD, Adam, AdamW, etc.)
- TensorFlow: tf.keras.optimizers
- Fast.ai: Optimizers with learning rate scheduling

### Learning Rate Finding
- FastAI Learning Rate Finder
- Plots loss vs learning rate to find range

### Monitoring
- TensorBoard: Track losses, learning rates, gradients
- Weights & Biases: Experiment tracking
- Neptune: MLOps tracking

## ✅ Key Takeaways

1. **Mini-batch SGD** is standard; balances speed and stability
2. **Momentum** accelerates convergence by accumulating gradient direction
3. **Adam** is default choice; adaptive per-parameter learning rates
4. **Learning rate scheduling** crucial; start high, decrease over time
5. **Batch normalization** enables 5-10x faster learning
6. **Warm-up** stabilizes early training, especially for Transformers
7. **Different optimizers** suit different scenarios (SGD for fine-tune, Adam for initial)
8. **Layer norm** better than batch norm for RNNs and Transformers
9. **Gradient monitoring** helps diagnose training issues
10. **Early stopping** prevents overfitting by monitoring validation
11. **Fine-tuning** requires different learning rates per layer
12. Modern practice: AdamW + cosine annealing + warm-up + batch norm

---

[← Back to Deep Learning](./README.md)
