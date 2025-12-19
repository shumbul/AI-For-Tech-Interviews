# Advanced Architectures

## 📚 Overview

Advanced architectures represent significant innovations in deep learning that address fundamental challenges like vanishing gradients, information flow, and computational efficiency. These architectures have become the foundation for modern state-of-the-art models.

**Key Architectures:**
- ResNet (Residual Networks) - Skip connections
- DenseNet (Densely Connected Networks) - Dense connections
- Inception Networks - Multi-scale processing
- Squeeze-and-Excitation Networks - Channel attention
- Attention Mechanisms - Self-attention, cross-attention

## 🔄 ResNet (Residual Networks)

### The Problem ResNet Solved

**Training Very Deep Networks:**
- Deeper networks should perform better (more capacity)
- In practice: Degradation problem (not overfitting)
- Training error increases with depth
- Vanishing gradient: Gradients shrink exponentially

**Why Degradation Occurs:**
- Very deep networks hard to optimize
- Gradients vanish during backpropagation
- Early layers learn very slowly
- Network essentially becomes shallower

### Residual Blocks (Skip Connections)

**Core Idea:** Instead of learning $H(x)$, learn residual $F(x) = H(x) - x$

**Residual Block:**
$$y = F(x) + x$$

Where:
- $F(x)$: Residual mapping (2-3 conv layers)
- $x$: Identity mapping (skip connection)
- Addition combines them

**Effect:**
- If $F(x) \approx 0$, block approximates identity
- Easier to learn small perturbations
- Gradients can flow directly through identity

### Gradient Flow

**Standard Block:**
$$\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y} \cdot \frac{\partial y}{\partial x} = \frac{\partial L}{\partial y} \cdot \frac{\partial F}{\partial x}$$

If $\frac{\partial F}{\partial x}$ is small, gradient vanishes

**Residual Block:**
$$\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y} \cdot \left(\frac{\partial F}{\partial x} + 1\right)$$

The "+1" term ensures gradient propagates even if $\frac{\partial F}{\partial x} \approx 0$

**Result:** Can train networks 10-100x deeper!

### Residual Block Design

**Basic Residual Block:**
```
Input x
  ↓
Conv 3×3
BatchNorm
ReLU
Conv 3×3
BatchNorm
  ↓
Add with skip: + x
  ↓
ReLU
Output y
```

**Bottleneck Residual Block:**
```
Input x
  ↓
Conv 1×1 (reduce channels)
BatchNorm
ReLU
Conv 3×3
BatchNorm
ReLU
Conv 1×1 (expand channels)
BatchNorm
  ↓
Add with skip: + x
  ↓
ReLU
Output y
```

**Why Bottleneck?**
- 1×1 conv: Reduces channels (cheaper)
- 3×3 conv: Main operation (moderate cost)
- 1×1 conv: Expands channels back
- Efficient: Fewer parameters than 3×3→3×3→3×3

### Dimensions Mismatch

**Problem:** When dimensions don't match (spatial or channel), can't add directly

**Solutions:**

**1. Linear Projection:**
$$y = F(x) + W_s x$$

Where $W_s$ is 1×1 conv matching dimensions

**2. Padding:**
- Zero-pad extra channels
- Used when channels increase
- Simple, no extra parameters

**3. Stride Adjustment:**
- When spatial dimensions reduce (stride 2)
- Use stride 2 in skip connection
- Usually with 1×1 conv

### ResNet Architecture

**ResNet-50 Structure:**
```
Input (224×224 image)
  ↓
Conv 7×7, stride 2
BatchNorm
ReLU
MaxPool 3×3, stride 2
  ↓
Layer1: [Bottleneck] × 3 (64 channels, no stride)
  ↓
Layer2: [Bottleneck] × 4 (128 channels, stride 2)
  ↓
Layer3: [Bottleneck] × 6 (256 channels, stride 2)
  ↓
Layer4: [Bottleneck] × 3 (512 channels, stride 2)
  ↓
AvgPool 7×7
FC (1000 classes)
```

**Variants:**
- ResNet-18: 18 layers, small
- ResNet-34: 34 layers, medium
- ResNet-50: 50 layers (bottleneck blocks)
- ResNet-101: 101 layers
- ResNet-152: 152 layers

### Why It Works

**1. Easier Optimization:**
- Easier to learn residual than absolute
- Smaller values easier to optimize
- Gradients more stable

**2. Better Gradient Flow:**
- Skip connections provide direct path
- Alleviates vanishing gradient
- Enables very deep networks

**3. Feature Reuse:**
- Early layers' features propagated directly
- Multiple layers benefit from same features
- More efficient feature usage

### Variants and Extensions

**Pre-activation ResNet:**
- Move BatchNorm and ReLU before convolution
- Better gradient flow
- Slightly improved performance

**Wide ResNet:**
- Wider (more channels) instead of deeper
- Sometimes better than deep ResNet
- More efficient

**Bottleneck Variants:**
- Different channel ratios (1×1 expand by 4)
- More efficient parameter usage

## 🌉 DenseNet (Densely Connected Networks)

### Motivation

**Problem with ResNet:**
- Skip connections add inputs: $x + F(x)$
- Information may not propagate to later layers
- Some gradient may be "lost"

**Solution:** Concatenate all previous features

$$x_l = [x_0, x_1, ..., x_{l-1}]$$

Where $[·]$ is concatenation

### Dense Block

**Key Idea:** Each layer connects to all previous layers

**Architecture:**
```
Input: x₀
  ↓
Layer 1: Conv → BN → ReLU
Output: y₁
Concatenate: [x₀, y₁]
  ↓
Layer 2: Conv → BN → ReLU
Output: y₂
Concatenate: [x₀, y₁, y₂]
  ↓
Layer 3: Conv → BN → ReLU
Output: y₃
Concatenate: [x₀, y₁, y₂, y₃]
...
```

**Advantages:**
- ✓ Every layer receives gradients from all later layers
- ✓ Strong gradient flow
- ✓ Features from early layers preserved
- ✓ Implicit deep supervision

### Growth Rate

**Each layer adds $k$ channels:**
- Input to layer $l$: $k_0 + l \cdot k$ channels
- $k$ is "growth rate" (typically 12-32)

**Example (growth rate=32, 4 layers):**
- Input: 64 channels
- After layer 1: 64+32=96 channels
- After layer 2: 96+32=128 channels
- After layer 3: 128+32=160 channels
- After layer 4: 160+32=192 channels

**Trade-off:**
- Small $k$: Fewer parameters
- Large $k$: More expressive

### Bottleneck Layer

**Reduce computation:**
1×1 conv reduces channels before 3×3 conv

$$y_l = H_l([x_0, x_1, ..., x_{l-1}])$$

Where $H_l$ is: BN → ReLU → 1×1 Conv → BN → ReLU → 3×3 Conv

### Transition Layers

**Between dense blocks:** Reduce spatial dimensions

**Transition Block:**
1. 1×1 convolution (compress features)
2. Average pooling 2×2 (reduce spatial size)

**Effect:**
- Reduces computational cost
- Prepares for next dense block

### DenseNet Architecture

**DenseNet-121:**
```
Input (224×224)
  ↓
Conv 7×7, stride 2
BatchNorm
ReLU
MaxPool 3×3, stride 2
  ↓
Dense Block 1: 6 layers (k=32)
Transition: 1×1 Conv + AvgPool 2×2
  ↓
Dense Block 2: 12 layers (k=32)
Transition: 1×1 Conv + AvgPool 2×2
  ↓
Dense Block 3: 24 layers (k=32)
Transition: 1×1 Conv + AvgPool 2×2
  ↓
Dense Block 4: 16 layers (k=32)
  ↓
AvgPool 7×7
FC (1000 classes)
```

**Variants:**
- DenseNet-121, 169, 201, 264

### Advantages

- ✓ Fewer parameters than ResNet (growth rate efficient)
- ✓ Better gradient flow
- ✓ Feature reuse (all previous features)
- ✓ Regularization effect
- ✓ Competitive or better accuracy

### Disadvantages

- ✗ More memory (concatenation stores all features)
- ✗ More complex implementation
- ✗ Slightly slower inference

## 🎯 Inception Network (GoogLeNet)

### Multi-Scale Processing

**Motivation:** Objects exist at different scales

**Solution:** Process at multiple scales in parallel

### Inception Module

**Core Design:**
```
Input
  ├→ 1×1 Conv
  ├→ 1×1 Conv → 3×3 Conv
  ├→ 1×1 Conv → 5×5 Conv
  ├→ MaxPool → 1×1 Conv
  └→ Concatenate
     ↓
     Output
```

**Sizes:**
- 1×1: Local features
- 3×3: Medium-scale features
- 5×5: Larger features
- MaxPool: Spatial structure

**All in parallel:** Combine multiple scales simultaneously

### Bottleneck (1×1 Conv)

**Reduce dimensionality:**
- Before expensive large kernels (3×3, 5×5)
- Computational efficiency
- Parameter reduction

**Example:**
- Input: 256 channels
- 1×1 bottleneck: 64 channels (4x reduction)
- 3×3 conv: 128 channels output
- Much cheaper than direct 3×3 on 256

### Inception Variants

**Inception v1 (GoogLeNet):**
- Basic inception modules
- Auxiliary classifiers (for gradient flow)
- Parameter efficient

**Inception v2/v3:**
- Factorized convolutions (3×3 → 3×1 + 1×3)
- Improved training procedures
- Better accuracy

**Inception v4, Inception-ResNet:**
- Combines Inception + Residual
- Better performance
- More complex

## 🔍 Squeeze-and-Excitation Networks (SENet)

### Channel Attention

**Motivation:** Channels have different importance

**Solution:** Learn channel importance weights

### SE Block

**Two Operations:**

**1. Squeeze (Global Average Pooling):**
$$z_c = \frac{1}{H \times W}\sum_{i=1}^{H}\sum_{j=1}^{W} x_{c}(i,j)$$

Reduce spatial dimensions → channel descriptor

**2. Excitation (FC Layers):**
$$s_c = \sigma(W_2 \delta(W_1 z))$$

Where:
- $W_1$: Reduce channels (bottleneck)
- $\delta$: ReLU activation
- $W_2$: Expand back to original channels
- $\sigma$: Sigmoid (weights 0-1)

**Rescale:**
$$\tilde{x}_c = s_c \cdot x_c$$

Multiply channel by attention weight

### Effect

- ✓ Important channels amplified
- ✓ Less important channels suppressed
- ✓ Minimal parameter overhead
- ✓ Improves performance

### Integration

**Into ResNet:**
```
Residual Block
  ↓
Conv Layers
  ↓
SE Block (squeeze-excitation)
  ↓
Add with skip
  ↓
Output
```

**Results:**
- ResNet-50 + SE: Improves accuracy
- Minimal computational overhead
- Easy to add to existing architectures

## 💡 Attention Mechanisms

### Self-Attention (Scaled Dot-Product Attention)

**Core Concept:** Each position can attend to all positions

**Query, Key, Value:**
- **Query (Q)**: What are we looking for?
- **Key (K)**: What information is available?
- **Value (V)**: What information to use?

All from same input: $Q = W_Q X$, $K = W_K X$, $V = W_V X$

**Attention Scores:**
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

**Step-by-step:**
1. Compute similarity: $QK^T$ (which queries match which keys)
2. Scale: Divide by $\sqrt{d_k}$ (stabilize variance)
3. Softmax: Get weights (0-1, sum to 1)
4. Weight values: Sum weighted values

**Why scaling?** 
- Dot products can be large
- Large values → soft attention becomes near-zero
- Scaling by $\sqrt{d_k}$ keeps variance stable

### Multi-Head Attention

**Motivation:** Single attention may be limiting

**Solution:** Multiple attention operations in parallel

$$\text{MultiHead}(Q,K,V) = \text{Concat}(\text{head}_1, ..., \text{head}_h)W^O$$

Where:
$$\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$$

**Benefits:**
- ✓ Different heads attend to different aspects
- ✓ Parallel computation
- ✓ Better representation learning

### Cross-Attention

**Query from different source than Key/Value:**
$$\text{Attention}(Q_1, K_2, V_2)$$

**Use Cases:**
- Seq2seq: Query from decoder, Key/Value from encoder
- Vision-Language: Image queries, text keys/values
- Joint understanding of multiple modalities

### Self-Attention Advantages

- ✓ Global context (every position sees all)
- ✓ Parallel computation (unlike RNNs)
- ✓ Can capture long-range dependencies
- ✓ Interpretable (attention weights)

### Self-Attention Disadvantages

- ✗ Quadratic complexity: $O(N^2)$ where $N$ is sequence length
- ✗ Memory intensive
- ✗ Requires positional encoding
- ✗ No inductive bias (unlike CNNs)

### Positional Encoding

**Problem:** Self-attention doesn't inherently understand position

**Solution:** Add positional information

**Sinusoidal Encoding:**
$$PE(pos, 2i) = \sin(pos/10000^{2i/d})$$
$$PE(pos, 2i+1) = \cos(pos/10000^{2i/d})$$

**Properties:**
- ✓ Fixed pattern (no learning)
- ✓ Generalizes to unseen lengths
- ✓ Relative position information
- ✓ Low frequency for absolute positions

**Learnable Positional Embeddings:**
- Learn per-position vectors
- Simple but may not generalize

## 🏗️ Transformer Architecture

### Overview

Combines multi-head self-attention with feed-forward layers

**Key Components:**
1. **Embedding Layer**: Token embeddings
2. **Positional Encoding**: Position information
3. **Encoder Stack**: Multi-layer transformers
4. **Decoder Stack** (optional): For generation

### Transformer Block

```
Input x
  ↓
LayerNorm
  ↓
Multi-Head Self-Attention
  ↓
Residual Add: + x
  ↓
LayerNorm
  ↓
Feed-Forward Network (2 linear + ReLU)
  ↓
Residual Add: + previous
  ↓
Output
```

**Residual Connections:** Between attention and FFN

**Layer Normalization:** Before operations (pre-norm) or after (post-norm)

### Feed-Forward Network

**Two-layer MLP:**
$$\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$$

**Expansion Factor:**
- Hidden dimension: $4d$ (where $d$ is model dimension)
- Expansion then reduction
- Adds non-linearity and capacity

### Key Innovations

1. **Parallel Processing:** All positions processed simultaneously
2. **Efficient:** Better scaling than RNNs
3. **Gradient Flow:** Residual connections + layer norm
4. **Attention:** Interpretable (see what model attends to)

## 📊 Architecture Comparison

| Architecture | Year | Key Innovation | Best For | Depth |
|-------------|------|-----------------|----------|-------|
| AlexNet | 2012 | Deep CNN | Image classification | 8 |
| VGG | 2014 | Small kernels | Simple, effective | 16-19 |
| ResNet | 2015 | Skip connections | Very deep networks | 50-152 |
| Inception | 2014 | Multi-scale | Multi-scale features | 22 |
| DenseNet | 2016 | Dense connections | Efficient, fewer params | 121-264 |
| SENet | 2017 | Channel attention | Attention to channels | 50+ |
| Transformer | 2017 | Self-attention | Sequential/vision | 12+ |

## 🎓 Interview Questions

1. **Explain residual connections and why they help deep networks**
   - Learn residual $F(x)$ instead of $H(x)$
   - Skip connection provides direct gradient path
   - Prevents vanishing gradient
   - Enables training of very deep networks (100+ layers)

2. **What is the difference between ResNet and DenseNet?**
   - ResNet: Adds skip connections ($y = F(x) + x$)
   - DenseNet: Concatenates features ($[x_0, x_1, ..., x_l]$)
   - DenseNet: Fewer parameters, more memory
   - DenseNet: Better feature reuse

3. **Explain multi-head attention**
   - Multiple attention operations in parallel
   - Each head has own queries, keys, values
   - Different heads learn different aspects
   - Outputs concatenated and projected

4. **Why scale attention scores by $\sqrt{d_k}$?**
   - Dot products grow large as dimension increases
   - Large scores → softmax nearly zero
   - Scaling stabilizes gradient flow
   - Prevents attention from collapsing

5. **Compare CNNs and Transformers for images**
   - CNNs: Local receptive fields, inductive bias
   - Transformers: Global attention, no locality bias
   - CNNs: More efficient for small images
   - Transformers: Better for large-scale, scaling

6. **What are dense blocks in DenseNet?**
   - Multiple layers concatenating all previous features
   - Growth rate controls new channels per layer
   - Strong gradient flow (all layers receive gradients)
   - Efficient feature reuse

7. **How does Inception module improve efficiency?**
   - 1×1 convolutions reduce dimensionality
   - Multiple scales processed in parallel
   - Captures multi-scale features
   - Parameter efficient (bottleneck design)

8. **Explain squeeze-and-excitation blocks**
   - Channel attention mechanism
   - Squeeze: Global average pooling
   - Excitation: Learn channel importance weights
   - Amplify important channels, suppress others

9. **What is positional encoding in Transformers?**
   - Adds position information to embeddings
   - Sinusoidal or learnable
   - Without it, Transformer doesn't know order
   - Allows relative position understanding

10. **Why are residual connections important for deep learning?**
    - Enable gradient flow in very deep networks
    - Easier to learn small perturbations
    - Allow training of 100+ layer networks
    - Regularization effect (prefer identity)

## 🔗 Key Papers

1. **ResNet** (2015): Deep Residual Learning for Image Recognition
2. **DenseNet** (2016): Densely Connected Convolutional Networks
3. **Inception** (2014): Going Deeper with Convolutions (GoogLeNet)
4. **Inception v2/v3** (2016): Rethinking the Inception Architecture
5. **SENet** (2017): Squeeze-and-Excitation Networks
6. **Transformer** (2017): Attention is All You Need
7. **Vision Transformer** (2020): An Image is Worth 16x16 Words
8. **EfficientNet** (2019): EfficientNet: Rethinking Model Scaling
9. **MobileNet** (2017): MobileNets: Efficient CNNs for Mobile Vision Applications
10. **Wide ResNet** (2016): Wide Residual Networks
11. **Pyramid Networks** (2016): Feature Pyramid Networks for Object Detection
12. **Bottle Attention** (2021): Attention Bottlenecks for Multimodal Fusion

## 📚 Study Resources

### CNN Architectures
- torchvision.models: Pre-trained ResNet, DenseNet, Inception, etc.
- Papers with Code: Model implementations and benchmarks
- CS231N (Stanford): CNN architectures course

### Transformers
- Hugging Face Transformers: Pre-trained transformer models
- PyTorch Transformer: torch.nn.Transformer
- Annotated Transformer: Detailed transformer explanation

### Visualization
- TensorBoard: Visualize architectures
- Netron: Open source neural network visualizer
- Papers' official implementations

## ✅ Key Takeaways

1. **ResNet** revolutionized deep learning with skip connections
2. **Skip connections** provide direct gradient paths
3. **DenseNet** improves on ResNet with dense connections
4. **Inception** processes at multiple scales simultaneously
5. **Multi-scale processing** captures features at different resolutions
6. **SENet** adds channel attention with minimal overhead
7. **Self-attention** enables global context in transformers
8. **Multi-head attention** learns multiple aspects simultaneously
9. **Positional encoding** provides position information to transformers
10. **Residual connections + Layer norm** enable very deep networks
11. **Modern trend**: Combining architectures (e.g., Inception-ResNet)
12. **Transfer learning**: Pre-trained models from these architectures effective

---

[← Back to Deep Learning](./README.md)
