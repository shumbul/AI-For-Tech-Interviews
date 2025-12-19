# CNN Architectures

## Overview

Convolutional Neural Network (CNN) architectures have evolved significantly since the introduction of LeNet in the 1990s. Each major architecture brought innovations in design principles, layer types, and training techniques that improved performance on challenging tasks like ImageNet classification. Understanding the evolution of these architectures reveals how computational efficiency, model depth, and clever design choices drive progress in computer vision.

## Table of Contents
1. [CNN Architecture Evolution](#cnn-architecture-evolution)
2. [LeNet](#lenet)
3. [AlexNet](#alexnet)
4. [VGG Networks](#vgg-networks)
5. [GoogLeNet/Inception](#googlenetinception)
6. [ResNet](#resnet)
7. [DenseNet](#densenet)
8. [MobileNet](#mobilenet)
9. [EfficientNet](#efficientnet)
10. [Architecture Comparison](#architecture-comparison)
11. [Design Principles](#design-principles)
12. [Training Techniques](#training-techniques)
13. [Practice Problems](#practice-problems)

---

## CNN Architecture Evolution

### Timeline of Major Architectures

```
1998: LeNet-5 (Yann LeCun)
      ├─ First successful CNN
      └─ Demonstrated on MNIST, postal codes

2012: AlexNet (Krizhevsky et al.)
      ├─ Won ImageNet competition
      ├─ Large-scale training on GPUs
      └─ Sparked deep learning revolution

2014: VGG (Simonyan & Zisserman)
      ├─ Simple, uniform architecture
      ├─ Showed depth is key
      └─ Very influential baseline

2014: GoogLeNet/Inception (Szegedy et al.)
      ├─ Multi-scale feature extraction
      ├─ Inception modules
      └─ More efficient than VGG

2015: ResNet (He et al.)
      ├─ Skip connections
      ├─ Enabled training very deep networks
      └─ Major breakthrough

2016: DenseNet (Huang et al.)
      ├─ Dense connections between layers
      ├─ Feature reuse
      └─ Better gradient flow

2017: MobileNet (Howard et al.)
      ├─ Efficient for mobile
      ├─ Depthwise separable convolutions
      └─ Reduced parameters and computation

2019: EfficientNet (Tan & Le)
      ├─ Systematic scaling
      ├─ Compound scaling
      └─ State-of-the-art efficiency

2020: Vision Transformer (Dosovitskiy et al.)
      ├─ Transformer for vision
      ├─ Patch-based processing
      └─ Competitive with CNNs
```

### Performance Evolution

```
ImageNet Top-1 Accuracy:
Year    Architecture    Accuracy
2012    AlexNet         63.3%
2013    ZFNet           64.4%
2014    VGG-16          71.3%
2014    GoogLeNet       74.8%
2015    ResNet-152      77.6%
2016    DenseNet-201    77.6%
2017    SENet           82.7% (with additional data)
2019    EfficientNet    84.4%
2021    Vision Transformer 88%+ (with extra data)
```

---

## LeNet

### Historical Context

**Year**: 1998
**Authors**: Yann LeCun et al.
**Task**: Handwritten digit recognition (MNIST)
**Impact**: Pioneered CNNs for practical use

### Architecture

```
Input: 32×32 grayscale image
    ↓
C1: Convolutional Layer
    - 6 filters, 5×5 kernel
    - Output: 28×28×6
    ↓
S2: Average Pooling
    - 2×2 pool, stride 2
    - Output: 14×14×6
    ↓
C3: Convolutional Layer
    - 16 filters, 5×5 kernel
    - Output: 10×10×16
    ↓
S4: Average Pooling
    - 2×2 pool, stride 2
    - Output: 5×5×16
    ↓
C5: Convolutional Layer
    - 120 filters, 5×5 kernel
    - Output: 1×1×120
    ↓
F6: Fully Connected Layer
    - 84 units
    ↓
Output: 10 units (digit 0-9)
    ↓
RBF/Softmax: Classification
```

### Key Characteristics

1. **Simplicity**: Straightforward architecture with clear layers
2. **Small Model**: ~60K parameters
3. **Efficient**: Could run on CPUs of the era
4. **Effective**: 99.2% accuracy on MNIST
5. **Handcrafted Design**: No automated architecture search

### Limitations

- Limited to small images (32×32)
- Small number of filters
- No ReLU activation (used tanh)
- Shallow architecture
- Limited to simple datasets

### Code Structure (PyTorch)

```python
class LeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 5)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16*5*5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)
    
    def forward(self, x):
        x = F.avg_pool2d(F.tanh(self.conv1(x)), 2)
        x = F.avg_pool2d(F.tanh(self.conv2(x)), 2)
        x = x.view(-1, 16*5*5)
        x = F.tanh(self.fc1(x))
        x = F.tanh(self.fc2(x))
        return self.fc3(x)
```

---

## AlexNet

### Historical Context

**Year**: 2012
**Authors**: Krizhevsky, Sutskever, Hinton
**Task**: ImageNet LSVRC classification
**Impact**: Won ImageNet competition, sparked deep learning revolution

### Key Innovations

1. **ReLU Activation**: First large-scale use of ReLU instead of sigmoid/tanh
   - Faster training
   - Less vanishing gradient problem
   - Better non-linearity

2. **GPU Training**: Utilized NVIDIA GPUs for parallel computation
   - 2 GPUs needed for memory
   - Much faster training than CPU

3. **Large Dataset**: Trained on large ImageNet dataset
   - 1.2 million images, 1000 classes
   - First truly large-scale deep learning

4. **Data Augmentation**: Critical for preventing overfitting
   - Random crops
   - Horizontal flips
   - Color jittering

5. **Dropout**: Regularization technique
   - Randomly drops neurons during training
   - Reduces co-adaptation
   - 0.5 dropout rate in dense layers

### Architecture

```
Input: 227×227×3 RGB image
    ↓
Conv1: 96 filters, 11×11, stride 4
    - ReLU activation
    - Output: 55×55×96
    ↓
MaxPool1: 3×3, stride 2
    - Output: 27×27×96
    ↓
Conv2: 256 filters, 5×5, padding 2
    - ReLU activation
    - Output: 27×27×256
    ↓
MaxPool2: 3×3, stride 2
    - Output: 13×13×256
    ↓
Conv3: 384 filters, 3×3, padding 1
    - ReLU activation
    - Output: 13×13×384
    ↓
Conv4: 384 filters, 3×3, padding 1
    - ReLU activation
    - Output: 13×13×384
    ↓
Conv5: 256 filters, 3×3, padding 1
    - ReLU activation
    - Output: 13×13×256
    ↓
MaxPool3: 3×3, stride 2
    - Output: 6×6×256
    ↓
FC1: 4096 units
    - ReLU activation
    - Dropout 0.5
    ↓
FC2: 4096 units
    - ReLU activation
    - Dropout 0.5
    ↓
FC3: 1000 units (ImageNet classes)
    ↓
Softmax: Classification
```

### Key Statistics

```
Parameters: ~60 million
Computation: ~1.2 billion multiply-adds
Training time: ~6 days on 2 GPUs
ImageNet Top-1 Accuracy: 63.3%
ImageNet Top-5 Accuracy: 85.2%
```

### Impact

- Demonstrated power of deep learning
- Showed importance of ReLU
- Proved value of large datasets
- Established CNN as dominant paradigm
- Sparked AI and deep learning renaissance

---

## VGG Networks

### Historical Context

**Year**: 2014
**Authors**: Simonyan & Zisserman (University of Oxford)
**Task**: ImageNet LSVRC classification
**Impact**: Showed importance of depth, widely used baseline

### Design Philosophy

**Key Principle**: Use small 3×3 filters with deep stacking

```
Why 3×3 filters?
- Minimal receptive field
- Fewer parameters than larger kernels
- Can be stacked for larger effective receptive field

Two 3×3 Conv = Equivalent to one 5×5 Conv
- 2×(3²) = 18 parameters (per channel pair)
- vs 1×(5²) = 25 parameters
- But 2 ReLU non-linearities vs 1

Three 3×3 Conv = Equivalent to one 7×7 Conv
- More parameters, but more non-linearities
```

### VGG-16 Architecture

```
Input: 224×224×3
    ↓
Block 1:
    Conv 64, 3×3, pad=1
    Conv 64, 3×3, pad=1
    MaxPool 2×2, stride=2
    → Output: 112×112×64
    ↓
Block 2:
    Conv 128, 3×3, pad=1
    Conv 128, 3×3, pad=1
    MaxPool 2×2, stride=2
    → Output: 56×56×128
    ↓
Block 3:
    Conv 256, 3×3, pad=1
    Conv 256, 3×3, pad=1
    Conv 256, 3×3, pad=1
    MaxPool 2×2, stride=2
    → Output: 28×28×256
    ↓
Block 4:
    Conv 512, 3×3, pad=1
    Conv 512, 3×3, pad=1
    Conv 512, 3×3, pad=1
    MaxPool 2×2, stride=2
    → Output: 14×14×512
    ↓
Block 5:
    Conv 512, 3×3, pad=1
    Conv 512, 3×3, pad=1
    Conv 512, 3×3, pad=1
    MaxPool 2×2, stride=2
    → Output: 7×7×512
    ↓
FC1: 4096 units, ReLU, Dropout
FC2: 4096 units, ReLU, Dropout
FC3: 1000 units (ImageNet classes)
```

### VGG Variants

| Model | Depth | Parameters | Top-1 Accuracy |
|-------|-------|-----------|-----------------|
| VGG-11 | 8 | 132M | 69.0% |
| VGG-13 | 10 | 133M | 69.9% |
| VGG-16 | 13 | 138M | 71.3% |
| VGG-19 | 16 | 144M | 72.4% |

### Key Characteristics

1. **Simplicity**: Uniform blocks, easy to understand
2. **Depth**: 16-19 layers (deep for 2014)
3. **Small Kernels**: All 3×3 convolutions
4. **Systematic**: Methodical increase in filters and depth
5. **Interpretable**: Can trace feature evolution

### Advantages

- Easy to implement and understand
- Good starting point for transfer learning
- Clear demonstration of depth importance
- Reproducible results

### Disadvantages

- **Large Model**: 138-144M parameters
- **High Computation**: 15-19B multiply-adds
- **Memory Intensive**: Requires significant GPU memory
- **Slow Training**: Takes weeks on single GPU
- **Limited Efficiency**: Not practical for mobile/edge

---

## GoogLeNet/Inception

### Historical Context

**Year**: 2014 (same as VGG, but different approach)
**Authors**: Szegedy et al. (Google)
**Task**: ImageNet LSVRC classification
**Impact**: Introduced multi-scale feature extraction

### Key Innovation: Inception Module

**Problem with VGG**: 
- Deeper = more parameters and computation
- All convolutions same size
- May miss multi-scale features

**Solution**: Inception Module
```
Use multiple parallel branches with different kernel sizes
Concatenate results to capture multi-scale features

Input
  ├─→ 1×1 Conv (64 channels) ─────┐
  ├─→ 1×1 Conv (96) → 3×3 Conv (128) ┤
  ├─→ 1×1 Conv (16) → 5×5 Conv (32) ├─→ Concat → Output
  └─→ MaxPool 3×3 → 1×1 Conv (32) ──┘

Benefits:
- Extracts features at multiple scales
- More efficient than using large kernels
- Reduces parameters
- Better feature representation
```

### Inception Module Detail

```
1×1 Convolution Benefits:
- Dimensionality reduction (bottleneck)
- Combines features from all channels
- Parameter efficient
- Creates non-linearity with lower cost

Standard Inception Module:
Input channels: C

Branch 1: 1×1 Conv → 64 channels
Branch 2: 1×1 Conv (96) → 3×3 Conv → 128 channels
Branch 3: 1×1 Conv (16) → 5×5 Conv → 32 channels
Branch 4: MaxPool → 1×1 Conv → 32 channels

Output: Concat(64, 128, 32, 32) = 256 channels
```

### GoogLeNet Architecture

```
Input: 224×224×3
    ↓
Conv 7×7, stride 2 → 112×112×64
MaxPool 3×3, stride 2 → 56×56×64
    ↓
Conv 3×3 → 56×56×192
MaxPool 3×3, stride 2 → 28×28×192
    ↓
Inception (3a) → 28×28×256
Inception (3b) → 28×28×480
MaxPool 3×3, stride 2 → 14×14×480
    ↓
Inception (4a) → 14×14×512
Inception (4b) → 14×14×512
Inception (4c) → 14×14×512
Inception (4d) → 14×14×528
Inception (4e) → 14×14×832
MaxPool 3×3, stride 2 → 7×7×832
    ↓
Inception (5a) → 7×7×832
Inception (5b) → 7×7×1024
    ↓
Global Average Pool → 1×1×1024
    ↓
Dropout (0.4)
    ↓
FC 1000 → Softmax
```

### Auxiliary Classifiers

```
During training, intermediate classifiers used
to combat vanishing gradient

At Inception (4a) and (4b):
- Global average pooling
- 1×1 Conv (128)
- FC (1024), ReLU
- Dropout
- FC (1000), Softmax

Loss = Main loss + 0.3 × Auxiliary1 + 0.3 × Auxiliary2

At test time: only use main classifier
Benefits training convergence
```

### Key Statistics

```
Parameters: ~5 million
Computation: ~1.5 billion multiply-adds
ImageNet Top-1 Accuracy: 74.8%
Computational Efficiency: Better than VGG
```

### Advantages

- Multi-scale feature extraction
- Computationally efficient
- Smaller number of parameters than VGG
- Demonstrated effectiveness of Inception modules

### Evolution of Inception

**Inception v2/v3** (2015):
- Batch normalization
- Factorized convolutions
- Improved training

**Inception v4** (2016):
- Larger Inception modules
- Better residual connections
- Higher accuracy

---

## ResNet

### Historical Context

**Year**: 2015
**Authors**: He et al. (Microsoft Research)
**Task**: ImageNet LSVRC classification
**Impact**: Major breakthrough, enabled very deep networks

### The Problem: Degradation

```
Training deep networks is hard
Increasing depth beyond ~20-30 layers:
- Training error increases (not just test error)
- Problem not due to overfitting
- Called "degradation problem"

Hypothesis: 
Very deep networks hard to optimize
Optimization algorithms struggle to find good solutions
```

### The Solution: Skip Connections (Residual Connections)

**Key Idea**: Instead of learning H(x), learn residual F(x)

```
Regular block:     y = Conv(Conv(x))
Residual block:    y = x + Conv(Conv(x))

If F(x) ≈ 0 (i.e., residual is small):
y = x (identity is preserved)

This makes it easier to optimize:
- Gradient flows directly through skip connection
- Can learn small perturbations
- Enables very deep networks
```

**Residual Block Structure**:
```
Input x
    ↓
Conv 3×3
    ↓
BatchNorm
    ↓
ReLU
    ↓
Conv 3×3
    ↓
BatchNorm
    ↓ (Add skip connection from input)
Add
    ↓
ReLU
    ↓
Output y = ReLU(x + F(x))
```

### Bottleneck Block (for efficiency)

```
Input x (channels: C)
    ↓
1×1 Conv (C → C/4) [reduce dimensions]
    ↓
BatchNorm
    ↓
ReLU
    ↓
3×3 Conv (C/4 → C/4) [main computation]
    ↓
BatchNorm
    ↓
ReLU
    ↓
1×1 Conv (C/4 → C) [expand dimensions]
    ↓
BatchNorm
    ↓
Add skip connection
    ↓
ReLU
    ↓
Output
```

### ResNet Architectures

| Model | Layers | Parameters | FLOPs | Top-1 Accuracy |
|-------|--------|-----------|-------|-----------------|
| ResNet-18 | 18 | 11.7M | 1.8B | 69.8% |
| ResNet-34 | 34 | 21.8M | 3.6B | 73.3% |
| ResNet-50 | 50 | 25.6M | 4.1B | 76.1% |
| ResNet-101 | 101 | 44.5M | 7.8B | 77.4% |
| ResNet-152 | 152 | 60.2M | 11.3B | 77.6% |

### ResNet-50 Architecture

```
Input: 224×224×3
    ↓
Conv 7×7, stride 2 → 112×112×64
MaxPool 3×3, stride 2 → 56×56×64
    ↓
Layer1 (3 bottleneck blocks):
    Stride 1, channels 256
    → 56×56×256
    ↓
Layer2 (4 bottleneck blocks):
    Stride 2 (first block), channels 512
    → 28×28×512
    ↓
Layer3 (6 bottleneck blocks):
    Stride 2 (first block), channels 1024
    → 14×14×1024
    ↓
Layer4 (3 bottleneck blocks):
    Stride 2 (first block), channels 2048
    → 7×7×2048
    ↓
Global Average Pool → 1×2048
    ↓
FC 1000 → Softmax
```

### Key Innovations

1. **Skip Connections**: Enable training very deep networks
2. **Batch Normalization**: Stabilizes training
3. **Bottleneck Blocks**: Efficient design
4. **Identity Shortcuts**: Simple yet effective
5. **Projection Shortcuts**: For dimensional changes

### Why ResNet Works

```
1. Better Gradient Flow:
   ∂L/∂x = ∂L/∂y × ∂y/∂x = ∂L/∂y × (1 + ∂F/∂x)
   
   Gradient has identity component (1) even if ∂F/∂x small
   Avoids vanishing gradients

2. Feature Reuse:
   Skip connection reuses features from earlier layers
   Efficient feature representation

3. Implicit Ensemble:
   Can view as ensemble of different depth paths
   Different paths contribute to prediction

4. Easier Optimization:
   Learning residual (deviation from identity) easier
   than learning absolute transformation
```

### Impact

- Demonstrated power of skip connections
- Enabled very deep networks (152+ layers)
- Won ImageNet 2015
- Became standard architecture for many tasks
- Inspired numerous follow-up architectures

---

## DenseNet

### Historical Context

**Year**: 2016
**Authors**: Huang et al.
**Task**: ImageNet LSVRC classification
**Impact**: Improved feature reuse and gradient flow

### Key Innovation: Dense Connections

**ResNet**: x_{l} = H_l(x_{l-1}) + x_{l-1}
(Add output to input)

**DenseNet**: x_l = H_l([x_0, x_1, ..., x_{l-1}])
(Concatenate all previous outputs)

```
Dense Block:
Input x₀
  ↓
Conv Block → y₁
  ↓
Concat [x₀, y₁] → [layer 0, layer 1 output]
  ↓
Conv Block → y₂
  ↓
Concat [x₀, y₁, y₂] → [layer 0, 1, 2 outputs]
  ↓
Conv Block → y₃
  ↓
Concat [x₀, y₁, y₂, y₃]
  ↓
...

Output: Concatenation of all previous layers
```

### DenseNet Block Structure

```
Dense Block:
- Multiple densely connected layers
- Each layer receives all previous layers as input
- Each layer produces growth rate (k) new features

Example with k=12:
Layer 1: Input (C channels) → Output (C+12 channels)
Layer 2: Input (C+12) → Output (C+24 channels)
Layer 3: Input (C+24) → Output (C+36 channels)
Layer 4: Input (C+36) → Output (C+48 channels)
```

### Bottleneck Layer

```
For efficiency, use bottleneck before convolution:

Input
  ↓
BatchNorm
  ↓
ReLU
  ↓
1×1 Conv (→ 4k channels)
  ↓
BatchNorm
  ↓
ReLU
  ↓
3×3 Conv (→ k channels)
  ↓
Output: k channels added to concatenation
```

### DenseNet-121 Architecture

```
Input: 224×224×3
    ↓
Conv 7×7, stride 2 → 112×112×64
MaxPool 3×3, stride 2 → 56×56×64
    ↓
Dense Block 1 (6 layers, k=32)
    → 56×56×256
    ↓
Transition Layer (bottleneck):
    - BatchNorm, ReLU, Conv 1×1
    - Average Pool 2×2
    → 28×28×128
    ↓
Dense Block 2 (12 layers, k=32)
    → 28×28×512
    ↓
Transition Layer
    → 14×14×256
    ↓
Dense Block 3 (24 layers, k=32)
    → 14×14×1024
    ↓
Transition Layer
    → 7×7×512
    ↓
Dense Block 4 (16 layers, k=32)
    → 7×7×1024
    ↓
Global Average Pool
    ↓
FC 1000 → Softmax
```

### DenseNet Variants

| Model | Layers | Parameters | Top-1 Accuracy |
|-------|--------|-----------|-----------------|
| DenseNet-121 | 121 | 7.9M | 74.4% |
| DenseNet-169 | 169 | 14.1M | 75.5% |
| DenseNet-201 | 201 | 20.0M | 76.9% |
| DenseNet-264 | 264 | 33.3M | 77.2% |

### Advantages

1. **Feature Reuse**: Each layer uses all previous outputs
2. **Fewer Parameters**: Compared to alternatives
3. **Better Gradient Flow**: Direct paths from early to late layers
4. **Regularization Effect**: Dense connections act as regularizer
5. **Computational Efficiency**: Bottleneck reduces computation

---

## MobileNet

### Historical Context

**Year**: 2017
**Authors**: Howard et al. (Google)
**Task**: Efficient models for mobile and edge devices
**Impact**: Enabled deep learning on resource-constrained devices

### Key Innovation: Depthwise Separable Convolution

**Standard Convolution**:
```
Input: H × W × C_in
Kernel: K × K × C_in × C_out
Output: H' × W' × C_out

Parameters: K² × C_in × C_out
Computation: K² × C_in × C_out × H' × W'
```

**Depthwise Separable Convolution**:
Decompose into two steps:

1. **Depthwise Convolution**:
   ```
   Input: H × W × C_in
   Kernel: K × K × 1 (per input channel)
   Output: H' × W' × C_in
   
   Parameters: K² × C_in
   Computation: K² × C_in × H' × W'
   ```

2. **Pointwise Convolution (1×1)**:
   ```
   Input: H' × W' × C_in
   Kernel: 1 × 1 × C_in × C_out
   Output: H' × W' × C_out
   
   Parameters: C_in × C_out
   Computation: C_in × C_out × H' × W'
   ```

**Total**:
```
Standard Conv: K² × C_in × C_out
Depthwise Sep: K² × C_in + C_in × C_out = C_in(K² + C_out)

Reduction Ratio: (K² × C_in × C_out) / (C_in(K² + C_out))
For K=3, typical: 8-9x reduction
```

### MobileNet Block Structure

```
Input x
    ↓
Depthwise Conv 3×3
    ↓
BatchNorm
    ↓
ReLU
    ↓
Pointwise Conv 1×1 (+ stride)
    ↓
BatchNorm
    ↓
ReLU
    ↓
Output
```

### Width and Resolution Multipliers

For additional efficiency control:

**Width Multiplier (α)**: Reduces number of channels
```
C' = αC (typically α ∈ {0.25, 0.5, 0.75, 1.0})
Reduces parameters and computation by α²
```

**Resolution Multiplier (ρ)**: Reduces input resolution
```
Input: ρ × Input size (typically ρ ∈ {0.25, 0.5, 0.75, 1.0})
Reduces computation by ρ²
```

### MobileNet-V1 Architecture

```
Input: 224×224×3
    ↓
Conv 3×3, stride 2 → 112×112×32
    ↓
Depthwise Sep (stride 1) → 112×112×64
Depthwise Sep (stride 2) → 56×56×128
Depthwise Sep (stride 1) → 56×56×128
    ↓
Depthwise Sep (stride 2) → 28×28×256
Depthwise Sep (stride 1) → 28×28×256
    ↓
Depthwise Sep (stride 2) → 14×14×512
5× Depthwise Sep (stride 1) → 14×14×512
    ↓
Depthwise Sep (stride 2) → 7×7×1024
Depthwise Sep (stride 1) → 7×7×1024
    ↓
Global Average Pool
    ↓
FC 1000 → Softmax
```

### Performance

| Model | Parameters | FLOPs | Top-1 Accuracy |
|-------|-----------|-------|-----------------|
| MobileNet (α=0.25) | 0.45M | 14M | 50.8% |
| MobileNet (α=0.5) | 1.3M | 149M | 63.3% |
| MobileNet (α=0.75) | 2.6M | 325M | 68.8% |
| MobileNet (α=1.0) | 4.2M | 569M | 70.6% |

### Key Innovations

1. **Depthwise Separable Conv**: 8-9x parameter reduction
2. **Width Multiplier**: Trade accuracy for efficiency
3. **Resolution Multiplier**: Input resolution control
4. **Global Average Pooling**: Replaces FC layers

### MobileNet-V2

```
Major improvement over V1:

1. Inverted Residuals:
   - Expand channels (1×1)
   - Depthwise 3×3
   - Project back down
   
   Opposite of ResNet bottleneck
   Better for mobile

2. Linear Activation:
   - ReLU6 in separable convs
   - Linear in last layer
   - Preserves information better

3. Better Accuracy-Efficiency Trade-off
```

---

## EfficientNet

### Historical Context

**Year**: 2019
**Authors**: Tan & Le (Google)
**Task**: Efficient scaling of neural networks
**Impact**: Systematic approach to architecture and training

### Key Innovation: Compound Scaling

**Problem**: How to scale network for better accuracy?
- Increase depth? Width? Resolution?
- How much each?
- Independent scaling suboptimal

**Solution**: Scale depth, width, resolution together
$$\text{Depth: } d = \alpha^φ$$
$$\text{Width: } w = \beta^φ$$
$$\text{Resolution: } r = \gamma^φ$$

Where φ is compound coefficient, α, β, γ are constants from grid search.

Constraints:
$$\alpha \cdot \beta^2 \cdot \gamma^2 \approx 2$$

Ensures similar total computation.

### EfficientNet Block

**Mobile Inverted Bottleneck (MBConv)**:
```
Input x (C channels)
    ↓
1×1 Conv (expand to C×t, t=expansion ratio)
    ↓
BatchNorm
    ↓
Swish (SiLU) activation
    ↓
Depthwise 3×3 Conv
    ↓
Squeeze-and-Excitation Block:
    - Global Average Pool
    - FC (reduce)
    - Swish
    - FC (expand)
    - Sigmoid
    
    Learns to weight channels
    ↓
BatchNorm
    ↓
Swish activation
    ↓
1×1 Conv (project back to C channels)
    ↓
BatchNorm
    ↓
Skip connection (if input/output same shape)
    ↓
Output
```

### EfficientNet-B0 to B7

Base model scaled using compound coefficient:

| Model | Depth | Width | Resolution | Params | FLOPs | Top-1 Acc |
|-------|-------|-------|-----------|--------|-------|-----------|
| B0 | 1.0 | 1.0 | 224 | 5.3M | 0.39B | 77.1% |
| B1 | 1.1 | 1.0 | 240 | 7.8M | 0.71B | 79.8% |
| B2 | 1.2 | 1.1 | 260 | 9.1M | 1.0B | 80.6% |
| B3 | 1.4 | 1.2 | 300 | 12M | 1.9B | 82.2% |
| B4 | 1.8 | 1.4 | 380 | 19M | 4.2B | 83.4% |
| B5 | 2.2 | 1.6 | 456 | 30M | 9.9B | 84.3% |
| B6 | 2.6 | 1.8 | 528 | 43M | 19B | 84.7% |
| B7 | 3.1 | 2.0 | 600 | 66M | 37B | 84.9% |

### Squeeze-and-Excitation (SE) Block

Learns to weight channel importance:

```
Input: H × W × C
    ↓
Global Average Pool → 1 × 1 × C
    ↓
FC (→ C/r) + ReLU
    ↓
FC (→ C) + Sigmoid
    ↓
Multiply with input (channel-wise scaling)
    ↓
Output: H × W × C

Effect: Important channels weighted more
```

### Key Innovations

1. **Compound Scaling**: Systematic network scaling
2. **Mobile Inverted Bottleneck**: Efficient block design
3. **Squeeze-and-Excitation**: Channel attention
4. **Swish Activation**: Better than ReLU
5. **Training Techniques**: Better data augmentation

### Advantages

- High accuracy with fewer parameters
- Efficient inference
- Good transfer learning performance
- Scales systematically to different sizes

---

## Architecture Comparison

### Parameter Efficiency

```
Parameters vs. Accuracy (ImageNet Top-1):

AlexNet:         60M params, 63.3% accuracy
VGG-16:         138M params, 71.3% accuracy
ResNet-50:       25.6M params, 76.1% accuracy
DenseNet-121:    7.9M params, 74.4% accuracy
MobileNet:       4.2M params, 70.6% accuracy
EfficientNet-B0: 5.3M params, 77.1% accuracy
```

### Computational Efficiency

```
FLOPs comparison (for 224×224 input):

AlexNet:         1.2B FLOPs
VGG-16:         15.3B FLOPs
GoogLeNet:       1.5B FLOPs
ResNet-50:       4.1B FLOPs
MobileNet:       0.57B FLOPs
EfficientNet-B0: 0.39B FLOPs
```

### Inference Speed

```
On modern GPU (relative to ResNet-50):

ResNet-50:       1.0x (baseline)
VGG-16:          2.8x slower (more compute)
DenseNet-121:    1.3x slower
MobileNet-V1:    0.3x (3.3x faster)
MobileNet-V2:    0.35x (2.8x faster)
EfficientNet-B0: 0.4x (2.5x faster)
```

### Feature Transferability

For transfer learning on small datasets:

```
Architecture      ImageNet Acc    CIFAR-100 Acc (Fine-tuned)
ResNet-50         76.1%           95.8%
VGG-16            71.3%           94.2%
DenseNet-121      74.4%           96.1%
MobileNet         70.6%           92.5%
EfficientNet-B0   77.1%           96.3%

ResNet and EfficientNet best for transfer learning
```

---

## Design Principles

### Principles from Architecture Evolution

1. **Depth Matters**
   - More layers = better feature hierarchies
   - But optimization challenges (ResNet solved)
   - Diminishing returns beyond certain depth

2. **Efficiency is Critical**
   - Parameters don't scale linearly with performance
   - Smart design > brute force
   - Separable convolutions effective

3. **Multi-Scale Processing**
   - Different feature sizes important
   - Inception modules successful
   - Hierarchical approach works

4. **Skip Connections are Powerful**
   - Enable very deep networks
   - Better gradient flow
   - Became standard component

5. **Bottlenecks Reduce Computation**
   - 1×1 convolutions powerful
   - Reduce, process, expand
   - Key to efficiency

6. **Normalization Matters**
   - Batch normalization enabled deeper networks
   - Stabilizes training
   - Allows higher learning rates

7. **Attention Mechanisms Help**
   - Channel attention (SE blocks)
   - Spatial attention
   - Learn to weight important features

### Architecture Design Rules

**For High Accuracy**:
- Use ResNet-50 or deeper variants
- Consider EfficientNet
- Pre-train on ImageNet

**For Efficiency**:
- Use MobileNet variants
- Consider EfficientNet-B0/B1
- Depthwise separable convolutions

**For Transfer Learning**:
- ResNet-50: Good balance
- EfficientNet: Better efficiency
- DenseNet: Fewer parameters

**For Mobile Devices**:
- MobileNet-V2/V3
- EfficientNet-Lite
- Quantization needed

---

## Training Techniques

### Data Augmentation

Important for all architectures:

```
1. Random Cropping
   - Extract random 224×224 from larger image
   - Reduces overfitting
   
2. Horizontal Flipping
   - Flip images left-right with 50% probability
   - Doubles effective dataset size
   
3. Color Jittering
   - Random brightness/contrast/saturation changes
   - Improves robustness
   
4. Mixup / CutMix
   - Blend multiple images
   - CutMix: Cut and paste regions
   
5. RandAugment
   - Randomly select augmentations
   - Controlled magnitude
```

### Regularization

```
1. Dropout
   - AlexNet and VGG used it
   - Less common with batch norm

2. L2 Weight Decay
   - Penalizes large weights
   - Common in all architectures
   - λ typically 1e-4 to 1e-3

3. Batch Normalization
   - Normalizes activations
   - Acts as regularizer
   - Enables higher learning rates

4. Label Smoothing
   - Don't use hard 0/1 labels
   - Use 0.1 and 0.9 instead
   - Better generalization
```

### Optimization

```
Learning Rate:
- Start with 0.1, decay by 10x
- Or use cosine annealing
- Warmup first 5-10 epochs

Optimizer:
- SGD with momentum (0.9) most common
- Adam also used but more hyperparameters
- Gradient clipping for stability

Batch Size:
- Larger batches (256-512) needed for large models
- Smaller batches (32-64) for memory-constrained
- Adjust learning rate with batch size
```

---

## Practice Problems

### Problem 1: Architecture Analysis

```
Given architecture layer-by-layer:
1. Calculate output size at each layer
2. Calculate total parameters
3. Calculate FLOPs
4. Identify bottlenecks
5. Suggest optimizations

Example:
Input: 224×224×3
Conv 64, 7×7, stride 2
... (remaining layers)

Calculate parameters for each layer
Identify which layers dominate computation
```

### Problem 2: Residual Connections

```
1. Explain why skip connections help
2. Implement residual block
3. Compare forward pass with/without skip
4. Visualize gradient flow
5. Modify to make it deeper
```

### Problem 3: Architecture Comparison

```
Compare 3 architectures on:
1. Parameter efficiency
2. Computational efficiency (FLOPs)
3. Inference speed
4. Transfer learning performance
5. Memory usage

Which best for your use case?
- Mobile inference
- High accuracy needed
- Limited GPU memory
- Real-time processing
```

### Problem 4: Compound Scaling

```
Implement EfficientNet scaling:
1. Start with base model (B0)
2. Define depth/width/resolution scalers
3. Scale to B1, B2, B3
4. Plot accuracy vs. parameters
5. Plot accuracy vs. FLOPs
```

### Problem 5: Training from Scratch

```
Implement training pipeline:
1. Load ImageNet data
2. Build model (ResNet-50)
3. Set up data augmentation
4. Train with proper learning rate schedule
5. Monitor validation accuracy
6. Save checkpoints
7. Analyze training curves
```

### Problem 6: Transfer Learning

```
Fine-tune pre-trained model:
1. Load EfficientNet-B0 pre-trained on ImageNet
2. Replace final layer for new task
3. Freeze early layers, fine-tune later
4. Compare with training from scratch
5. Analyze what features were learned
```

---

## Key Takeaways

1. **History Matters**: Understanding evolution shows design principles
2. **Depth Enables Performance**: But requires careful optimization
3. **Efficiency is Achievable**: Smart design > brute force
4. **Automation Emerging**: NAS finding better architectures
5. **No Single Best**: Choice depends on constraints

---

## References and Further Reading

- LeCun et al. 1998: "LeNet-5" original paper
- Krizhevsky et al. 2012: "AlexNet - ImageNet Classification"
- Simonyan & Zisserman 2014: "VGG - Very Deep Networks"
- Szegedy et al. 2014: "GoogLeNet - Going Deeper"
- He et al. 2015: "ResNet - Deep Residual Learning"
- Huang et al. 2016: "DenseNet - Densely Connected Networks"
- Howard et al. 2017: "MobileNet - Efficient CNNs for Mobile"
- Tan & Le 2019: "EfficientNet - Compound Scaling"
- Papers with Code (architecture implementations)
- PyTorch Vision models documentation

---

[← Back to Computer Vision](./README.md) | [Previous: Fundamentals](./ComputerVisionFundamentals.md) | [Next: Object Detection →](./ObjectDetection.md)
