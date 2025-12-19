# Neural Network Architectures

## 📚 Overview

Neural network architectures are specialized designs of layers and connections tailored for different types of data and tasks. Each architecture exploits specific properties of the problem domain:

- **CNNs**: Spatial locality in images
- **RNNs**: Sequential dependencies in sequences
- **LSTMs/GRUs**: Long-term dependencies in sequences
- **Transformers**: Parallel processing with attention mechanisms

Understanding when and why to use each architecture is crucial for building effective deep learning solutions.

## 🖼️ CNNs (Convolutional Neural Networks)

### Core Concept

CNNs exploit the **locality and stationarity** properties of images:
- Adjacent pixels are more correlated than distant ones
- Same features (edges, textures) appear at different locations
- Using convolution reduces parameters compared to fully connected layers

### Fundamental Building Blocks

#### 1. Convolution Operation

**Mathematical Definition:**
$$(I * K)[i,j] = \sum_{u=-a}^{a} \sum_{v=-b}^{b} I[i+u, j+v] \cdot K[u,v]$$

Where:
- $I$: Input image
- $K$: Kernel (filter)
- $*$: Convolution operator

**Properties:**
- Linear operation combining input pixels with learnable weights
- Output is a feature map
- Multiple filters learn different features

**Example (3×3 kernel on image):**
```
Input:           Kernel:          Output (1 value):
1 2 3            0.5  0  -0.5      1*0.5 + 2*0 + 3*(-0.5) +
4 5 6    *       0   1.0   0    =  4*0 + 5*1.0 + 6*0 +
7 8 9           -0.5  0   0.5      7*(-0.5) + 8*0 + 9*0.5
                                   = 5.0 - 1.5 - 3.5 = 0
```

#### 2. Stride and Padding

**Stride:**
- Step size when sliding the kernel
- Large stride → smaller output, fewer parameters
- Formula: $\text{Output Size} = \lfloor \frac{W - F + 2P}{S} \rfloor + 1$

Where:
- $W$: Input size
- $F$: Filter size
- $P$: Padding
- $S$: Stride

**Padding:**
- Zero-padding adds border pixels
- **Same padding**: Output same size as input (useful for stacking layers)
- **Valid padding**: No padding (reduces size)

#### 3. Pooling

**Max Pooling:**
- Takes maximum value in window
- Reduces spatial dimensions
- Provides translation invariance
- Example: 2×2 max pooling on 4×4 image → 2×2 output

**Average Pooling:**
- Takes average of window values
- Smoother downsampling
- Less commonly used than max pooling

**Properties:**
- No learnable parameters
- Reduces computation for subsequent layers
- Helps with overfitting (spatial dropout effect)

#### 4. Batch Normalization in CNNs

**Effect:**
- Normalizes activations across batch
- Allows higher learning rates
- Reduces internal covariate shift
- Acts as regularization

**Formula:**
$$\hat{x} = \frac{x - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}$$
$$y = \gamma \hat{x} + \beta$$

### CNN Architecture Progression

#### LeNet-5 (1998)
**Structure:**
- Input: 32×32 grayscale images
- Conv → AvgPool → Conv → AvgPool → FC → FC → Output
- 60K parameters

**Innovations:**
- First successful CNN for digit recognition
- Demonstrated effectiveness of hierarchical feature learning
- Used in postal service for check reading

#### AlexNet (2012)
**Structure:**
- Conv (96 filters) → MaxPool → Conv (256) → MaxPool → Conv (384) → Conv (384) → Conv (256) → MaxPool → FC (4096) → FC (4096) → FC (1000)
- 60 million parameters
- ImageNet winner

**Key Innovations:**
- Used ReLU instead of tanh (much faster training)
- GPU training (CUDA)
- Dropout for regularization
- Data augmentation
- Large-scale training on ImageNet

**Impact:**
- Sparked deep learning revolution
- Proved deep networks effective with proper techniques

#### VGG (2014)
**Key Insight:** Use small (3×3) convolutions stacked instead of large kernels

**Architecture:**
- All convolutions: 3×3 with stride 1
- All pooling: 2×2 with stride 2
- VGG-16 or VGG-19 versions

**Advantages:**
- Simpler architecture
- Fewer parameters than expected (due to 3×3 kernels)
- Very effective
- Easy to understand and implement

**Disadvantages:**
- Large number of parameters (138M for VGG-16)
- Slow inference
- More memory required

**Formula (receptive field):**
- Stack of three 3×3 convolutions = 7×7 receptive field
- More non-linearity than single 7×7 layer

#### ResNet (2015)
**Innovation:** Residual connections (skip connections)

**Key Problem Solved:**
- Very deep networks suffer from degradation (not overfitting, but optimization difficulty)
- ResNet enabled training of 152+ layer networks

**Residual Block:**
$$y = F(x) + x$$

Where:
- $F(x)$: Conv layers
- $x$: Input (identity mapping)
- Addition of residual connection

**Benefits:**
- Easier optimization (identity path provides gradient flow)
- Enables very deep networks
- Better generalization

**ResNet Variants:**
- ResNet-50: 50 layers, competitive with hand-crafted features
- ResNet-101, ResNet-152: Deeper variants
- ResNet-200: Even deeper explorations

**Architecture:**
```
Input
  ↓
Conv 7×7, stride 2
  ↓
MaxPool
  ↓
[ResidualBlocks] × 3 (64 filters)
  ↓
[ResidualBlocks] × 4 (128 filters)
  ↓
[ResidualBlocks] × 6 (256 filters)
  ↓
[ResidualBlocks] × 3 (512 filters)
  ↓
AvgPool
  ↓
FC (1000 classes)
```

#### DenseNet (2016)
**Innovation:** Dense connections where each layer connects to all previous layers

**Connection Pattern:**
$$x_l = H_l([x_0, x_1, ..., x_{l-1}])$$

Where $[·]$ denotes concatenation

**Advantages:**
- Fewer parameters than ResNet
- Better gradient flow
- Better feature propagation
- Good regularization effect

**Characteristics:**
- Growth rate: Controls feature dimensions
- Dense blocks: Contain multiple layers
- Transition blocks: Reduce spatial dimensions

#### EfficientNet (2019)
**Key Insight:** Compound scaling of width, depth, and resolution

**Scaling Formula:**
- Depth: $d = \alpha^\phi$
- Width: $w = \beta^\phi$
- Resolution: $r = \gamma^\phi$
- Constraint: $\alpha \cdot \beta^2 \cdot \gamma^2 \approx 2$

**Benefits:**
- Efficient model scaling
- Better accuracy-efficiency tradeoff
- EfficientNet-B0 to B7 variants

### CNN Feature Map Visualization

**Lower Layers:**
- Learn simple features (edges, corners, textures)
- Low-level patterns

**Middle Layers:**
- Combine simple features
- Learn parts (eyes, noses)
- Medium-level patterns

**Higher Layers:**
- Combine parts into objects
- High-level semantic features
- Dog, cat, car, etc.

## 🔄 RNNs (Recurrent Neural Networks)

### Core Concept

RNNs process **sequential data** by maintaining a hidden state that gets updated at each timestep:

$$h_t = \tanh(W_h h_{t-1} + W_x x_t + b)$$
$$y_t = W_y h_t + b_y$$

Where:
- $h_t$: Hidden state at time $t$
- $x_t$: Input at time $t$
- $y_t$: Output at time $t$
- $W_h, W_x, W_y$: Weight matrices

### RNN Characteristics

**Advantages:**
- ✓ Handles variable-length sequences
- ✓ Maintains context through hidden state
- ✓ Parameter sharing across time
- ✓ Good for many NLP tasks

**Disadvantages:**
- ✗ Vanishing/exploding gradient problem
- ✗ Hard to learn long-term dependencies
- ✗ Sequential processing (slow on GPUs)
- ✗ Short effective memory span

### Backpropagation Through Time (BPTT)

**Process:**
1. Unfold network for $T$ timesteps
2. Compute gradients from output to input
3. Update weights

**Gradient Formula:**
$$\frac{\partial h_t}{\partial h_{t-1}} = W_h^T \text{diag}(1 - h_{t-1}^2)$$

**Problem:**
- Chain of multiplications from $t=T$ to $t=1$
- If $|\frac{\partial h_t}{\partial h_{t-1}}| < 1$: Vanishing gradient
- If $|\frac{\partial h_t}{\partial h_{t-1}}| > 1$: Exploding gradient

### Vanishing Gradient in RNNs

**Why it happens:**
- Tanh derivative ≤ 0.25
- Chain rule multiplies small values repeatedly
- Gradient shrinks exponentially with timesteps

**Example:**
$$\frac{\partial L}{\partial W} = \sum_t \frac{\partial L}{\partial y_t} \frac{\partial y_t}{\partial h_t} \prod_{i=t}^{T} \frac{\partial h_i}{\partial h_{i-1}}$$

If each term ≈ 0.9, product of 50 terms ≈ $0.9^{50}$ ≈ 0.005

**Solutions:**
- LSTMs (Long Short-Term Memory)
- GRUs (Gated Recurrent Units)
- Gradient clipping
- Better initialization

## 🔐 LSTMs (Long Short-Term Memory)

### Motivation

LSTM solves RNN's vanishing gradient problem through **memory cells** and **gates** that control information flow.

### Architecture

**Key Components:**

1. **Cell State ($C_t$)**
   - Long-term memory
   - Travels through network with minimal modifications
   - Allows gradient flow across many timesteps

2. **Hidden State ($h_t$)**
   - Short-term memory
   - Output of LSTM cell

3. **Three Gates (sigmoid outputs ∈ [0,1])**

#### Forget Gate
$$f_t = \sigma(W_f [h_{t-1}, x_t] + b_f)$$

- Controls what information to discard from cell state
- $f_t = 0$: Forget all
- $f_t = 1$: Keep all

#### Input Gate
$$i_t = \sigma(W_i [h_{t-1}, x_t] + b_i)$$

- Controls what new information to add
- Combined with candidate values

**Candidate Cell State:**
$$\tilde{C}_t = \tanh(W_C [h_{t-1}, x_t] + b_C)$$

#### Output Gate
$$o_t = \sigma(W_o [h_{t-1}, x_t] + b_o)$$

- Controls what information to output

### LSTM Equations

**Cell State Update:**
$$C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$$

**Hidden State (Output):**
$$h_t = o_t \odot \tanh(C_t)$$

Where $\odot$ is element-wise multiplication

### LSTM Advantages

- ✓ Solves vanishing gradient (cell state provides highway)
- ✓ Learns long-term dependencies
- ✓ Gates learn when to remember/forget
- ✓ Widely used and proven effective

### LSTM Disadvantages

- ✗ More complex (3 gates + cell state)
- ✗ More parameters than simple RNN
- ✗ Slower training than alternatives
- ✗ Still struggles with very long sequences (100+ steps)

### Peephole LSTMs

**Variant:** Gates also see cell state

$$f_t = \sigma(W_f [h_{t-1}, x_t, C_{t-1}] + b_f)$$

Provides additional information for gate decisions

## 🚀 GRUs (Gated Recurrent Units)

### Concept

GRU simplifies LSTM with **two gates** instead of three, while maintaining effectiveness.

### Architecture

**Reset Gate:**
$$r_t = \sigma(W_r [h_{t-1}, x_t] + b_r)$$

- Controls how much past history to use
- Multiplicative with previous hidden state

**Update Gate:**
$$z_t = \sigma(W_z [h_{t-1}, x_t] + b_z)$$

- Controls how much to update hidden state
- Similar to input and forget gates combined

**Candidate Hidden State:**
$$\tilde{h}_t = \tanh(W [r_t \odot h_{t-1}, x_t] + b)$$

### GRU Update

$$h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t$$

**Interpretation:**
- When $z_t \approx 0$: Keep previous hidden state
- When $z_t \approx 1$: Use new candidate state
- Smooth interpolation between old and new

### GRU vs LSTM

| Aspect | LSTM | GRU |
|--------|------|-----|
| **Gates** | 3 (forget, input, output) | 2 (reset, update) |
| **Parameters** | More (~3x RNN) | Fewer (~2x RNN) |
| **Training Speed** | Slower | Faster |
| **Performance** | Excellent | Comparable |
| **Memory** | Cell state + hidden | Hidden only |
| **Complexity** | Higher | Lower |

**When to use:**
- LSTM: When computational resources available, maximum expressiveness needed
- GRU: When speed important, limited data, simpler model preferred

## 🏗️ Bidirectional RNNs

### Concept

Use information from both past and future sequences by processing in both directions.

**Architecture:**
```
Forward RNN:  → → → →
Input:        x x x x
Backward RNN: ← ← ← ←

Output: [forward_output, backward_output]
```

### Concatenation

$$h_t = [h_t^{(f)}; h_t^{(b)}]$$

Concatenate forward and backward hidden states

### Advantages

- ✓ Uses context from entire sequence
- ✓ Better performance on most NLP tasks
- ✓ Essential for tagging tasks (NER, POS)

### Disadvantages

- ✗ Cannot be used for real-time generation
- ✗ Double memory and computation
- ✗ Requires full sequence at inference

### Applications

- Machine translation encoder
- Named entity recognition
- Sentiment analysis
- Part-of-speech tagging

## 📚 Encoder-Decoder (Seq2Seq)

### Architecture

**Two components:**
1. **Encoder RNN**: Processes input sequence, produces context vector
2. **Decoder RNN**: Takes context vector, generates output sequence

```
Input: [x₁, x₂, x₃]
         ↓  ↓  ↓
Encoder: RNN RNN RNN → Context Vector (h₃)
                           ↓
                      Decoder: RNN → [y₁, y₂, y₃]
```

### Training vs Inference

**Training (Teacher Forcing):**
- Decoder input at time $t$ is ground truth at time $t-1$
- Faster training, more stable

**Inference:**
- Decoder input is previous prediction
- Autoregressive generation

### Attention Mechanism

**Problem:** Context vector bottleneck (all information in single vector)

**Solution:** Attend to all encoder states

**Attention Weights:**
$$\alpha_{t,i} = \frac{\exp(e_{t,i})}{\sum_j \exp(e_{t,j})}$$

**Score Function:**
$$e_{t,i} = \text{score}(s_{t-1}, h_i)$$

Common scores: Dot product, additive (Bahdanau), multiplicative (Luong)

**Context Vector:**
$$c_t = \sum_i \alpha_{t,i} h_i$$

### Impact

- ✓ Solves information bottleneck
- ✓ Better performance on long sequences
- ✓ Enables interpretability (attention weights)
- ✓ Foundation for transformers

## 🌟 Hierarchical RNNs

### Concept

Stack multiple RNN layers vertically to learn hierarchical representations.

**Architecture:**
```
Layer 3:  RNN → RNN → RNN
            ↑    ↑    ↑
Layer 2:  RNN → RNN → RNN
            ↑    ↑    ↑
Layer 1:  RNN → RNN → RNN
            ↑    ↑    ↑
Input:     x₁   x₂   x₃
```

### Characteristics

- Lower layers: Learn local patterns
- Higher layers: Learn abstract concepts
- Each layer processes output of previous layer

### Techniques for Multi-Layer RNNs

**Dropout Between Layers:**
- Apply dropout to layer inputs (not recurrent connections)
- Prevents co-adaptation

**Residual Connections:**
- Skip connections between layers
- Helps gradient flow
- Especially useful for deep stacks

## 📊 Comparison: RNN Architectures

| Architecture | Parameters | Training Speed | Performance | Long-Term | Use Case |
|-------------|-----------|----------------|-------------|-----------|----------|
| Vanilla RNN | Low | Fast | Poor | Weak | Baseline |
| LSTM | High | Slow | Excellent | Good | Standard choice |
| GRU | Medium | Medium | Excellent | Good | Speed priority |
| Bidirectional | 2x LSTM | Slower | Better | Better | Sequence labeling |
| With Attention | Higher | Slower | Much Better | Much Better | seq2seq |

## 🎓 Interview Questions

1. **What is the vanishing gradient problem in RNNs and how do LSTMs solve it?**
   - Gradients shrink exponentially through timesteps
   - LSTMs use cell state as highway for gradients
   - Gates control information flow without multiplicative interactions

2. **Compare LSTM and GRU**
   - LSTM: 3 gates (forget, input, output), cell state, more parameters
   - GRU: 2 gates (reset, update), simpler, faster
   - GRU comparable performance with fewer parameters

3. **Explain attention mechanism in seq2seq models**
   - Computes weighted sum of encoder states
   - Weights indicate relevance of each state
   - Solves information bottleneck of fixed context vector

4. **Why use bidirectional RNNs?**
   - Access to both past and future context
   - Better for tasks not requiring real-time generation
   - Standard for tagging and classification

5. **What is teacher forcing?**
   - During training, decoder receives ground truth previous token
   - Faster convergence, more stable training
   - Exposure bias: train distribution differs from inference

6. **How do you handle variable length sequences in RNNs?**
   - Padding and masking
   - Pack padded sequences (PyTorch)
   - Separate processing by length buckets
   - Truncate to max length

7. **What is gradient clipping and when is it needed?**
   - Clip gradient norm to maximum value
   - Prevents exploding gradients
   - Helps with RNNs and LSTMs
   - Common threshold: 5.0 or 10.0

8. **Compare RNNs and CNNs**
   - RNNs: Sequential, good for order-dependent data
   - CNNs: Parallel, good for spatial data
   - RNNs have recurrence, CNNs have convolution
   - Different inductive biases

9. **What is peephole LSTM?**
   - Gates can see cell state values
   - Provides additional information
   - Better gate decisions
   - Slightly improved performance

10. **How does backpropagation through time work?**
    - Unfold RNN for all timesteps
    - Create computational graph
    - Apply backpropagation like feedforward network
    - Can be truncated (TBPTT) for memory efficiency

## 🔗 Key Papers

1. **RNN Foundations** (1997): Long Short-Term Memory
2. **GRU** (2014): Learning Phrase Representations using RNN Encoder–Decoder
3. **Seq2Seq** (2014): Sequence to Sequence Learning with Neural Networks
4. **Attention** (2015): Neural Machine Translation by Jointly Learning to Align and Translate
5. **CNN** (1998): Gradient-Based Learning Applied to Document Recognition
6. **AlexNet** (2012): ImageNet Classification with Deep Convolutional Neural Networks
7. **VGG** (2014): Very Deep Convolutional Networks for Large-Scale Image Recognition
8. **ResNet** (2015): Deep Residual Learning for Image Recognition
9. **DenseNet** (2016): Densely Connected Convolutional Networks
10. **EfficientNet** (2019): EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks
11. **Bidirectional LSTM** (2005): Framewise Phoneme Classification with Bidirectional LSTM

## 📚 Study Resources

### CNN Resources
- CS231N (Stanford): Convolutional Neural Networks for Visual Recognition
- PyTorch Vision: torchvision models
- TensorFlow Hub: Pre-trained CNN models

### RNN Resources
- CS224N (Stanford): Natural Language Processing with Deep Learning
- Fast.ai: Practical deep learning with RNNs
- Papers with Code: LSTM/GRU implementations

### Implementations
- PyTorch: torch.nn.LSTM, torch.nn.GRU, torch.nn.Conv2d
- TensorFlow/Keras: LSTM, GRU, Conv2D layers
- Pre-trained models: torchvision, huggingface transformers

## ✅ Key Takeaways

1. **CNNs** exploit spatial locality in images through convolution and pooling
2. **RNNs** process sequences by maintaining hidden state across timesteps
3. **Vanishing gradient** problem limits vanilla RNN depth and memory
4. **LSTMs** solve vanishing gradient through cell state and gates
5. **GRUs** simplify LSTMs with fewer gates while maintaining performance
6. **Bidirectional RNNs** use both past and future context for better understanding
7. **Attention mechanism** allows models to focus on relevant parts of input
8. **Seq2seq with attention** is powerful for machine translation and generation
9. **Feature hierarchy** in CNNs learns from simple edges to complex objects
10. **ResNet skip connections** enable training of very deep networks
11. **Modern architectures** (Transformers) often outperform RNNs but both remain important
12. Architecture choice depends on data characteristics (spatial vs sequential)

---

[← Back to Deep Learning](./README.md)
