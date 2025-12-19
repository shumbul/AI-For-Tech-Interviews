# Regularization Techniques

## 📚 Overview

Regularization techniques prevent overfitting by constraining model complexity, adding noise, or modifying training procedures. They're essential for building deep learning models that generalize well to unseen data.

**Why Regularization Matters:**
- Deep networks have enormous capacity (millions of parameters)
- Can memorize training data perfectly
- Poor performance on test data without regularization
- Critical for good generalization

**Types of Regularization:**
1. **Parameter-based**: L1, L2, weight decay
2. **Architectural**: Dropout, batch normalization
3. **Data-based**: Augmentation, mixup
4. **Training-based**: Early stopping, learning rate scheduling
5. **Ensemble-based**: Dropout as implicit ensemble

## 📐 L1 and L2 Regularization

### L2 Regularization (Weight Decay)

**Cost Function:**
$$J(\theta) = \frac{1}{m}\sum_{i=1}^{m} L(y^{(i)}, \hat{y}^{(i)}) + \frac{\lambda}{2m}\|w\|_2^2$$

Where:
- $\lambda$: Regularization strength
- $\|w\|_2^2 = \sum_j w_j^2$: L2 norm squared

**Gradient Update:**
$$\frac{\partial J}{\partial w} = \frac{\partial L}{\partial w} + \frac{\lambda}{m}w$$

**Parameter Update:**
$$w := w - \alpha\left(\frac{\partial L}{\partial w} + \frac{\lambda}{m}w\right)$$

Can be rewritten as:
$$w := w\left(1 - \frac{\alpha\lambda}{m}\right) - \alpha\frac{\partial L}{\partial w}$$

The factor $(1 - \frac{\alpha\lambda}{m})$ is **weight decay**

**Effect:**
- Small weights preferred (coefficients shrunk toward zero)
- Large weights penalized quadratically
- Smooth solution (distributed weights)

**Advantages:**
- ✓ Reduces overfitting
- ✓ Encourages small weights
- ✓ Smooth decision boundaries
- ✓ Works well in practice

**Disadvantages:**
- ✗ Biases also regularized (often undesirable)
- ✗ Hyperparameter tuning needed
- ✗ May hurt model capacity

### L1 Regularization

**Cost Function:**
$$J(\theta) = \frac{1}{m}\sum_{i=1}^{m} L(y^{(i)}, \hat{y}^{(i)}) + \frac{\lambda}{m}\|w\|_1$$

Where $\|w\|_1 = \sum_j |w_j|$: L1 norm

**Gradient:**
$$\frac{\partial J}{\partial w} = \frac{\partial L}{\partial w} + \frac{\lambda}{m}\text{sign}(w)$$

**Effect:**
- Penalty proportional to absolute value
- Encourages **sparse solutions** (many weights become exactly zero)
- Feature selection: Some features eliminated entirely

**Why Sparse?**
- Gradient near zero is constant (doesn't shrink gradually)
- Hits zero with probability, stays zero
- L2 gradient continuous (gradual shrinking)

**Advantages:**
- ✓ Feature selection (zero weights)
- ✓ Interpretable models
- ✓ Reduces model size

**Disadvantages:**
- ✗ Non-differentiable at zero (subdifferential)
- ✗ Harder to optimize
- ✗ May remove useful features

### L1 vs L2 Regularization

| Aspect | L1 | L2 |
|--------|----|----|
| **Penalty** | $\lambda\|w\|$ | $\lambda w^2$ |
| **Sparsity** | Yes (many zeros) | No (small weights) |
| **Feature Selection** | Yes | No |
| **Robustness** | Outliers sensitive | Less sensitive |
| **Geometry** | Diamond constraint | Circular constraint |
| **Usage** | High-dimensional/sparse | General default |

### Elastic Net (L1 + L2)

**Cost Function:**
$$J(\theta) = L + \frac{\lambda_1}{m}\|w\|_1 + \frac{\lambda_2}{m}\|w\|_2^2$$

**Benefits:**
- ✓ Combines sparsity of L1 and stability of L2
- ✓ Better than pure L1 or L2 in some cases
- ✓ Stable when features correlated

## 🚪 Dropout

### Core Concept

During training, randomly drop (set to zero) a fraction of neurons with probability $p$, then scale activations.

**Why It Works:**
- Prevents co-adaptation of neurons
- Different subnetworks used each batch
- Implicit ensemble at test time

### Training Phase

**Dropout Process:**
1. Forward pass: Randomly zero out fraction $p$ of neurons
2. Backward pass: Gradient only flows through active neurons
3. Learning: Shared across many subnetworks

**Mathematical Formulation:**
$$\tilde{h} = m \odot h$$

Where:
- $h$: Activations
- $m$: Binary mask (0 or 1 with probability $p$)
- Element-wise multiplication

**Scaling (Inverted Dropout):**
$$\tilde{h} = \frac{m \odot h}{1-p}$$

Divide by $(1-p)$ so expected value preserved

**Effect:** Expected value same with or without dropout

### Inference Phase

**No Dropout:**
- Use full network
- Scaling already applied during training (inverted dropout)
- No stochastic component

**Alternative (less common):**
- Don't apply dropout
- Scale activations by $(1-p)$ at test time

### Mathematical Intuition

**Thinned Network (Expected Value):**
- Expected dropped units: $p \cdot n$
- Expected active units: $(1-p) \cdot n$
- Divide by $(1-p)$ to preserve scale

**Implicit Ensemble:**
- For $n$ neurons, $2^n$ possible subnetworks
- Average prediction over all subnetworks at test time
- Voting effect reduces overfitting

### Dropout Variants

#### Spatial Dropout (Variational Dropout)
- Drop entire feature maps (not individual neurons)
- Preserves spatial structure
- Better for CNNs

#### Recurrent Dropout
- Same dropout mask across timesteps
- Important for RNNs (else destroys sequence memory)
- Drop at same positions across time

#### Concrete Dropout
- Learn dropout rates during training
- Probabilistic approach
- Automatically tune regularization

#### DropConnect
- Drop connections (weights) not neurons
- Similar effect, different mechanism

### Dropout Hyperparameters

**Typical Dropout Rates:**
- Fully connected layers: 0.5
- Input layer: 0.1-0.2
- CNN: 0.1-0.3
- Between conv and FC: 0.3-0.5

**Tuning:**
- Start with 0.5
- Increase if overfitting
- Decrease if underfitting
- Usually 0.1-0.5 range

### Advantages and Disadvantages

**Advantages:**
- ✓ Simple to implement
- ✓ Effective regularizer
- ✓ Implicit ensemble
- ✓ Works well empirically

**Disadvantages:**
- ✗ Increases training time (more stochasticity)
- ✗ Not well understood theoretically
- ✗ Hyperparameter to tune
- ✗ Different training/test behavior

## ⏱️ Early Stopping

### Concept

Stop training when validation performance stops improving to prevent overfitting.

**Basic Algorithm:**
1. Monitor validation loss/metric
2. Save best model weights
3. If no improvement for $k$ epochs, stop
4. Use best saved weights

**Pseudo-code:**
```
best_loss = inf
patience = 0

for epoch in range(max_epochs):
    train(model)
    val_loss = validate(model)
    
    if val_loss < best_loss:
        best_loss = val_loss
        save_weights(model)
        patience = 0
    else:
        patience += 1
        if patience >= patience_threshold:
            break

load_weights(best_model)
```

### Why It Works

**Training vs Validation:**
- Training loss always decreases (learning progress)
- Validation loss decreases then increases (overfitting)
- Stop when gap starts widening

**Theoretical Connection:**
- Relates to implicit regularization
- Limits effective model capacity
- Prevents overtraining

### Hyperparameters

**Patience (epochs with no improvement):**
- Too small: Stops too early
- Too large: Allows too much overfitting
- Typical: 5-20 epochs

**Monitoring Metric:**
- Classification: Validation accuracy or loss
- Regression: Validation MSE or MAE
- Choose metric aligned with final goal

**Best Practice:**
- Monitor validation metric
- Save weights at lowest validation loss
- Don't use training loss

### Advantages and Disadvantages

**Advantages:**
- ✓ Simple and effective
- ✓ No hyperparameters (or one patience parameter)
- ✓ Prevents overfitting naturally
- ✓ Standard practice in modern deep learning

**Disadvantages:**
- ✗ Requires validation set
- ✗ Adds computational cost (validation loop)
- ✗ Best model found on validation set (may overfit to it)

## 🎨 Data Augmentation

### Basic Concept

Artificially expand training data by applying transformations that preserve labels.

**Types:**
1. **Geometric**: Rotation, flip, crop, shear
2. **Photometric**: Brightness, contrast, color changes
3. **Noise**: Gaussian noise, dropout, cutout
4. **Advanced**: Mixup, CutMix, RandAugment

### Image Augmentations

#### Geometric Transformations

**Horizontal Flip:**
- Effective for most objects
- Doesn't change label

**Rotation:**
- Small angles (±15-30°)
- Helps with orientation invariance
- Too large rotation may change label

**Crop:**
- Random crop of image
- Augments spatial position
- Smaller crops increase difficulty

**Zoom (Scale):**
- Random scaling
- Helps with scale invariance

**Shear:**
- Slant transformation
- Changes perspective
- Useful for scene understanding

**Affine Transformations:**
- General combinations above
- More control but more parameters

#### Photometric Transformations

**Brightness:**
- Multiply pixel values by factor
- Range: [0.7, 1.3]
- Helps with lighting variation

**Contrast:**
- Adjust dynamic range
- Stretches or compresses intensity

**Saturation:**
- Adjust color intensity
- Affects colorfulness

**Hue:**
- Color shift
- Changes actual color
- Less common (changes label)

**Grayscale:**
- Convert to grayscale
- Removes color information

#### Advanced Augmentations

**Cutout:**
- Randomly mask rectangular patches
- Binary mask (zero out regions)
- Encourages robustness to occlusion

**Mixup:**
- Linear interpolation of two samples
$$x' = \lambda x_i + (1-\lambda) x_j$$
$$y' = \lambda y_i + (1-\lambda) y_j$$

Where $\lambda \sim \text{Beta}(\alpha, \alpha)$, typically $\alpha=1$

**Advantages:**
- ✓ Simple and effective
- ✓ Encourages linear interpolation
- ✓ Better generalization

**CutMix:**
- Mix patches from two images
- Similar to Mixup but spatial
- Combines geometrically

**RandAugment:**
- Randomly apply augmentations
- Single magnitude parameter
- More aggressive augmentation

**AutoAugment:**
- Learn optimal augmentation policy
- Search over augmentation operations
- Task-specific policies

### Effects on Training

**Reduces Overfitting:**
- Effective regularization
- More diverse training data
- Prevents memorization

**Improves Generalization:**
- Model sees more variations
- Better robustness
- Smoother decision boundaries

**Increases Training Time:**
- Augmentation computation
- Usually negligible with modern libraries

### Best Practices

**Always augment:**
- Training: Yes (aggressive)
- Validation: No or mild
- Test: No (evaluate on real distribution)

**Common Magnitudes:**
- Rotation: ±15-30°
- Brightness: ±20%
- Zoom: 0.8-1.2
- Mixup alpha: 1.0

## ⚖️ Batch Normalization

(Covered in Optimization and Training, but also a regularizer)

**Regularization Effects:**
1. Reduces internal covariate shift
2. Adds noise via batch statistics
3. Acts like L2 regularization
4. Can reduce dropout need

**Relationship:**
- Batch norm + small dropout: Often enough
- Can reduce L2 regularization when using batch norm

## 🔊 Other Regularization Techniques

### Noise Injection

#### Gaussian Noise
- Add $\mathcal{N}(0, \sigma^2)$ to inputs or activations
- Corrupts information slightly
- Encourages robustness

**Formula:**
$$\tilde{x} = x + \epsilon, \quad \epsilon \sim \mathcal{N}(0, \sigma^2)$$

**Effect:**
- Similar to data augmentation
- Implicit regularizer

#### Label Smoothing
- Replace one-hot labels with soft labels
$$y_{\text{smooth}} = (1-\epsilon)y + \frac{\epsilon}{K}$$

Where:
- $\epsilon$: Smoothing factor (0.1)
- $K$: Number of classes

**Benefits:**
- ✓ Prevents overconfidence
- ✓ Better calibration
- ✓ Improved generalization
- ✓ Especially for imbalanced data

### Stochastic Depth (DropPath)

**Concept:** Randomly drop entire residual blocks during training

$$y = x + \text{DropPath}(F(x), p)$$

Where $p$ is drop probability

**Effect:**
- Removes paths during training
- Effective regularizer for ResNets
- Better than dropout alone

**Benefits:**
- ✓ Reduces redundancy
- ✓ Forces different paths to learn
- ✓ Faster training

### Weight Standardization

Normalize weights during computation:
$$\hat{w} = \frac{w - \mu_w}{\sqrt{\sigma_w^2 + \epsilon}}$$

**Benefits:**
- More stable training
- Better generalization

### Spectral Normalization

Normalize weight matrix by spectral radius:
$$w := \frac{w}{\sigma(w)}$$

Where $\sigma(w)$ is largest singular value

**Purpose:**
- Lipschitz constraint
- Stabilizes training (especially GANs)
- Regularization effect

## 📊 Regularization Strength Selection

### Validation Curve Analysis

**Plot validation loss vs regularization strength:**
- Too low: Overfitting (high test error)
- Optimal: Lowest validation error
- Too high: Underfitting (high both train and test)

### Cross-Validation

- Split data into folds
- Try multiple regularization strengths
- Choose based on average validation performance

### Practical Approach

1. Start with moderate regularization
2. Check train/validation gap
3. If overfitting: Increase regularization
4. If underfitting: Decrease regularization

## 🎓 Interview Questions

1. **Explain L1 and L2 regularization and their differences**
   - L1: Sparsity, feature selection, absolute value penalty
   - L2: Weight decay, smooth shrinkage, squared penalty
   - L1 good for feature selection, L2 for general regularization

2. **How does dropout prevent overfitting?**
   - Co-adaptation: Neurons rely on specific partners
   - Dropout: Break co-adaptation by random removal
   - Implicit ensemble: Average many thinned networks

3. **What is inverted dropout and why use it?**
   - Scale by $\frac{1}{1-p}$ during training
   - Preserves expected value
   - No scaling needed at test time
   - Simplifies inference

4. **Compare dropout, L2 regularization, and batch normalization**
   - Dropout: Stochastic, implicit ensemble
   - L2: Constraint-based, simple
   - Batch norm: Data normalization, secondary regularization
   - Often use combination of all three

5. **When should you use early stopping?**
   - Monitor validation loss/metric
   - Stop when plateau or increase
   - Prevents overfitting without hyperparameter
   - Standard practice with validation set

6. **Explain data augmentation and its types**
   - Expand training data with transformations
   - Geometric: rotation, flip, crop
   - Photometric: brightness, contrast
   - Advanced: Mixup, CutMix, RandAugment
   - Different for each domain

7. **What is Mixup and how does it regularize?**
   - Interpolate two samples: $\lambda x_i + (1-\lambda)x_j$
   - Linear combination in data space
   - Encourages smooth decision boundaries
   - Better generalization

8. **How does batch normalization act as regularizer?**
   - Adds noise through batch statistics
   - Different batches see different normalization
   - Implicit regularization effect
   - Can reduce dropout need

9. **Compare overfitting indicators**
   - Training loss decreasing, validation increasing: Overfitting
   - Both increasing: Underfitting
   - Both decreasing similarly: Good fit
   - Train much lower than validation: Overfitting

10. **How do you choose regularization strength?**
    - Validation curve: Plot vs regularization
    - Cross-validation: Average over folds
    - Early stopping with validation set
    - Monitor train/validation gap

## 🔗 Key Papers

1. **Dropout** (2012): Improving neural networks by preventing co-adaptation
2. **Batch Normalization** (2015): Batch Normalization: Accelerating Deep Network Training
3. **L1/L2** (1990s): Ridge and Lasso regression foundations
4. **Early Stopping** (1998): Regularization and underfitting
5. **Mixup** (2017): mixup: Beyond Empirical Risk Minimization
6. **Cutout** (2017): Improved Regularization of CNNs with Cutout
7. **CutMix** (2019): CutMix: Regularization Strategy to Train Strong Classifiers
8. **Label Smoothing** (2016): Rethinking the Inception Architecture for Computer Vision
9. **Stochastic Depth** (2016): Deep Networks with Stochastic Depth
10. **RandAugment** (2019): RandAugment: Practical automated data augmentation
11. **AutoAugment** (2018): AutoAugment: Learning Augmentation Strategies from Data
12. **Spectral Normalization** (2018): Spectral Normalization for GAN

## 📚 Study Resources

### Libraries
- **Albumentations**: Image augmentation library
- **PyTorch Transforms**: torchvision.transforms
- **TensorFlow ImageDataGenerator**: tf.keras.preprocessing.image
- **imgaug**: Image augmentation library

### Implementations
- PyTorch: torch.nn.Dropout, torch.nn.modules.normalization
- TensorFlow: tf.keras.layers.Dropout, tf.keras.layers.BatchNormalization
- Dropout variants in timm and huggingface

### Best Practices
- Always validate on separate set for early stopping
- Use augmentation on training only
- Start with simple regularization, add if needed
- Monitor train/validation gap

## ✅ Key Takeaways

1. **L2 Regularization** (weight decay) most common; penalizes large weights
2. **L1 Regularization** creates sparsity; useful for feature selection
3. **Dropout** effective and simple; prevents co-adaptation
4. **Early Stopping** standard practice; requires validation set
5. **Data Augmentation** essential for good generalization
6. **Batch Normalization** provides regularization benefit
7. **Mixup** encourages smooth decision boundaries
8. **Label Smoothing** prevents overconfidence
9. **Often combine multiple techniques** (dropout + L2 + augmentation)
10. **Regularization strength** chosen via validation curves
11. **Different domains** need different augmentation strategies
12. **Modern trend**: Mixup + RandAugment + Cutout for CNNs

---

[← Back to Deep Learning](./README.md)
