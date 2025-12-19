# Vision Transformers

## 📚 Overview

Vision Transformers (ViTs) apply the transformer architecture from NLP to computer vision tasks. Instead of using convolutional layers, they treat images as sequences of patches and apply multi-head self-attention mechanisms. This paradigm shift has challenged the dominance of CNNs and achieved state-of-the-art results on many vision benchmarks.

**Key Insight:** Images can be tokenized into patches and processed sequentially using transformers, similar to how text is tokenized into words.

**Impact:**
- Eliminated inductive bias of local connectivity in convolutions
- Scaled better with large datasets
- Unified architecture across vision tasks
- Enabled multi-modal learning (vision + language)

## 🎯 Fundamental Concepts

### 1. From CNNs to Transformers
- **CNNs**: Local receptive fields, hierarchical feature maps
- **Transformers**: Global attention, patch-level tokens
- **Trade-off**: Transformers need more data but scale better

### 2. Patch Embedding
- Divide image into non-overlapping patches
- Linearly project each patch to embedding dimension
- Add positional encodings for spatial information
- Sequence length = (Image Height × Image Width) / Patch Area

**Example:**
- Image: $H \times W \times C$
- Patch size: $P \times P$
- Number of patches: $N = \frac{HW}{P^2}$
- Patch embedding dimension: $D$
- Total patches: $N + 1$ (including class token)

### 3. Self-Attention Mechanism
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

Where:
- $Q$ (Query), $K$ (Key), $V$ (Value): Linear projections of input
- $d_k$: Dimension of keys
- Allows each patch to attend to all other patches

### 4. Multi-Head Attention
- Multiple attention operations in parallel
- Each head focuses on different aspects
- Outputs concatenated and projected
$$\text{MultiHead}(Q,K,V) = \text{Concat}(\text{head}_1, ..., \text{head}_h)W^O$$

### 5. Positional Encoding
- Absolute position embeddings (learnable or fixed)
- Applied to patch embeddings
- Enables model to understand spatial relationships

## 🏗️ ViT (Vision Transformer)

### Architecture Overview
ViT is the foundational work showing that pure transformer architectures can match or exceed CNNs on image classification.

**Architecture Components:**
1. **Image to Patches**: Tokenization using linear projection
2. **Embedding Layer**: Add class token and positional embeddings
3. **Transformer Encoder**: Stack of transformer blocks
4. **Classification Head**: MLP for final predictions

### Patch Tokenization

**Step 1: Reshape Image**
- Input: Image of size $(H, W, 3)$
- Reshape to patches: $(N, P^2 \times 3)$ where $N = \frac{HW}{P^2}$

**Step 2: Linear Projection**
- Project patches to embedding dimension $D$
- Weight matrix: $(P^2 \times 3) \times D$
- Creates $N$ tokens of dimension $D$

### Class Token and Positional Embeddings

**Class Token:**
- Learnable vector prepended to patch embeddings
- Similar to [CLS] token in BERT
- Output representation used for classification

**Positional Embeddings:**
- Learnable 1D position embeddings
- Shape: $(N+1) \times D$ where $N$ is number of patches
- Added to patch embeddings element-wise

### Transformer Encoder

**Standard Transformer Block:**
```
Input: x (tokens)
├─ LayerNorm
├─ MultiHeadAttention
├─ Residual Connection
├─ LayerNorm
├─ MLP (FFN)
├─ Residual Connection
Output: Updated tokens
```

**MLP Block:**
$$\text{MLP}(x) = \text{GELU}(xW_1 + b_1)W_2 + b_2$$

**Key Parameters:**
- Depth $L$: Number of transformer blocks
- Heads $h$: Number of attention heads
- Width $D$: Hidden dimension
- FFN dimension: Usually $4D$

### Training Considerations

**Hybrid CNN-Transformer:**
- Replace linear patch embedding with CNN features
- Enables smaller patch sizes
- Better for limited data

**Data Augmentation:**
- RandAugment, Mixup, CutMix
- Critical for training ViT on smaller datasets
- Reduces overfitting

**Optimization:**
- Learning rate scheduling (warmup + decay)
- Gradient clipping for stability
- Weight decay for regularization

### ViT Performance

**ImageNet-21k Pre-training:**
- ViT-L: 87% top-1 accuracy on ImageNet-1k
- Outperforms ResNet-152 with lower compute
- Benefits significantly from pre-training on large data

**Scaling Laws:**
- Performance improves smoothly with model size
- Competitive with CNNs at smaller scales
- Surpass CNNs with sufficient data

## 🎯 DETR (Detection Transformer)

### Key Concept
DETR reformulates object detection as a direct set prediction problem using transformers, eliminating hand-designed components like NMS.

**Novel Approach:**
- Encoder-Decoder transformer architecture
- Direct prediction of object coordinates and classes
- No anchor boxes or region proposals

### Architecture

**Backbone:**
- CNN feature extractor (ResNet, ViT)
- Reduces spatial dimensions
- Creates feature maps

**Positional Encoding:**
- Encodes spatial positions in feature map
- Learned or fixed (sine/cosine)
- Combined with patch embeddings

**Transformer:**
- Encoder processes feature maps
- Decoder attends to encoder outputs
- Produces predictions in parallel

**Prediction Head:**
- MLP predicts class probabilities
- MLP predicts bounding boxes (center, width, height)
- Outputs: (N, num_classes) and (N, 4)

### Training

**Bipartite Matching:**
- Hungarian algorithm matches predicted to ground truth boxes
- Cost matrix: Classification loss + IoU loss

**Loss Function:**
$$L = \lambda_{\text{cls}}L_{\text{ce}} + \lambda_{\text{box}}(L_{\text{L1}} + L_{\text{IoU}})$$

**Advantages:**
- End-to-end training
- No NMS needed
- More elegant formulation

**Limitations:**
- Slower convergence than CNN detectors
- Requires auxiliary losses for small objects
- Larger models needed for competitive speed

### DETR Improvements

**Deformable DETR:**
- Attention only on key spatial locations
- Pyramid of multi-scale features
- Faster convergence and inference

**Conditional DETR:**
- Conditional spatial queries
- Significantly faster training
- Better small object detection

## 🏢 Swin Transformer

### Motivation
Swin Transformer addresses ViT's computational complexity by using **shifted windows** for local attention instead of global attention.

**Problem with ViT:**
- Quadratic complexity in image size: $O(N^2)$ where $N = HW/P^2$
- Computationally expensive for high-resolution images
- Limited receptive field in early layers

### Shifted Window Attention

**Local Window Attention:**
- Divide feature map into non-overlapping windows
- Apply attention within each window
- Reduces complexity: $O(N \times w^2)$ where $w$ is window size

**Window Shifting:**
- Shift windows in alternating layers
- Enables information flow between windows
- Maintains computational efficiency

**Illustration:**
```
Layer 1: Regular Windows     Layer 2: Shifted Windows
┌───┬───┐                   ┌─┬───┬─┐
│ 1 │ 2 │                   │ 3 │ 4 │ 5 │
├───┼───┤         ──>       ├─┼───┼─┤
│ 3 │ 4 │                   │ 1 │ 2 │ 6 │
└───┴───┘                   └─┴───┴─┘
```

### Architecture

**Hierarchical Structure:**
- Multiple stages with progressively larger patch sizes
- Similar to CNN hierarchy
- Enables dense predictions for segmentation/detection

**Stage Design:**
1. **Patch Embedding**: Project image to tokens
2. **Linear Embedding**: Project to feature dimension
3. **Swin Blocks**: Repeated blocks with shifted windows
4. **Patch Merging**: Merge adjacent patches, reduce spatial resolution

**Patch Merging:**
- Concatenate $2 \times 2$ patches
- Reduces spatial dimensions by 2
- Increases channels by 4
- Linear projection to target dimension

### Complexity Analysis

**ViT Complexity:**
- Attention: $4HWC^2 + 2(HW)^2C$
- Quadratic in number of patches

**Swin Complexity:**
- Attention: $4HWC^2 + 2M^2WC$ where $M$ is window size
- Linear in number of patches!

**Result:** 4-9x faster than ViT on large images

### Performance

**ImageNet Results:**
- Swin-T: 81.5% (4.78M params)
- Swin-B: 85.3% (87.8M params)
- Competitive with EfficientNet and better computational efficiency

**Dense Prediction Tasks:**
- Object Detection (COCO): 58.7 AP (Swin-L)
- Instance Segmentation: 51.1 AP (Swin-L)
- Semantic Segmentation: 53.1 mIoU (ADE20K)

## 🔄 Other Vision Transformer Variants

### DeiT (Data-Efficient Image Transformers)
**Focus:** Training ViT with limited data
- Distillation from CNN teachers
- Advanced augmentation strategies
- Knowledge distillation loss

**Achievement:**
- 72.2% ImageNet accuracy with ViT-S (no external data)
- Shows transformers can work without ImageNet-21k

### T2T-ViT (Tokens-to-Token ViT)
**Key Idea:**
- Progressive tokenization (Tokens-to-Token)
- Gradually aggregate neighboring tokens
- Reduces token redundancy
- Better local structure modeling

### CrossViT
**Multi-Branch Architecture:**
- Two parallel ViT branches at different scales
- Cross-attention between branches
- Enables multi-scale feature fusion

### BEiT (BERT pre-training of Image Transformers)
**Concept:**
- Masked image modeling (MIM) pre-training
- Random patch masking
- Predict masked patch representations
- Leads to better transfer learning performance

### MAE (Masked Autoencoders)
**Approach:**
- Mask 75% of patches
- Encoder only encodes visible patches
- Decoder reconstructs all patches
- Asymmetric architecture
- Excellent pre-training for downstream tasks

**Results:**
- Competitive with supervised pre-training
- Better transfer learning
- Efficient training (less compute than ViT)

## 🎨 Hybrid Architectures

### Combining CNNs and Transformers

**CNN-Backbone + Transformer-Head:**
- Use CNN for feature extraction
- Apply transformer to aggregated features
- Reduces training data requirements

**Bottleneck Transformer:**
- CNN for most layers
- Transformer at high-level features
- Balances inductive bias and expressiveness

### CoAtNet (Combining Convolutional and Attentional Forces)
**Design:**
- Stem: Deep CNN layers
- Early stages: Convolutional blocks
- Later stages: Transformer blocks
- Gradually transition from convolution to attention

**Advantages:**
- Optimal inductive bias at different scales
- Better data efficiency
- Strong performance across tasks

## ⚙️ Vision Transformers for Dense Predictions

### Segmentation with ViT

**Simple Approaches:**
1. **Linear Probing**: Freeze ViT, train decoder
2. **Fine-tuning**: Full model adjustment

**Advanced Methods:**
- Multi-scale features from different ViT layers
- Decoder with upsampling and skip connections
- Combines patch tokens to dense predictions

### Detection with Transformers

**Two Paradigms:**
1. **DETR-style**: Direct set prediction
2. **Hybrid**: CNN backbone + transformer head

**Key Challenges:**
- Small object detection
- Training convergence
- Inference speed compared to CNNs

## 💡 Training Strategies

### Pre-training Approaches

**Supervised Pre-training:**
- ImageNet-21k or larger dataset
- Significant performance boost
- Essential for practical applications

**Self-Supervised Pre-training:**
- Contrastive learning (SimCLR)
- Masked image modeling (MAE, BEiT)
- Reduces dependency on labeled data

### Fine-tuning

**Transfer Learning:**
- Load pre-trained weights
- Adjust learning rates (smaller for backbone)
- Update positional embeddings if resolution changes

**Resolution Changes:**
- Interpolate positional embeddings
- Adjust patch embedding stride
- May require warmup fine-tuning

### Optimization Tricks

**Learning Rate Scheduling:**
- Linear warmup (5-10% of training)
- Cosine annealing decay
- Higher learning rates for ViTs than CNNs

**Data Augmentation:**
- RandAugment for strong augmentation
- Mixup and CutMix for regularization
- Stochastic depth for residual connections

**Regularization:**
- DropPath: Randomly drop residual branches
- Label smoothing
- Stochastic depth in transformer blocks

## 📊 Comparison: CNNs vs Vision Transformers

| Aspect | CNN | ViT | Swin |
|--------|-----|-----|------|
| **Inductive Bias** | Strong (locality) | Weak (global) | Moderate (local windows) |
| **Data Efficiency** | High | Low | High |
| **Complexity** | Linear in spatial size | Quadratic | Linear (shifted windows) |
| **Speed (inference)** | Fast | Slow | Fast |
| **Scaling** | Plateaus eventually | Improves with data | Strong scaling |
| **Pre-training** | ImageNet-1k sufficient | Needs larger data | ImageNet-1k + fine-tune |
| **Implementation** | Optimized | Emerging | Well-optimized |
| **Memory** | Low | High | Moderate |
| **Interpretability** | Attention maps | Attention maps | Window attention maps |

## 🎓 Interview Questions

1. **How does Vision Transformer process images?**
   - Divide into patches, linearly embed, add positional encodings, apply transformer encoder

2. **Why is positional encoding necessary in ViT?**
   - Patches have no inherent spatial relationships
   - Positional embeddings encode 2D structure
   - Enables model to understand spatial arrangement

3. **Compare ViT and CNN architectures**
   - ViT: Global attention, needs large data, stronger scaling
   - CNN: Local receptive fields, data-efficient, established optimizations

4. **What is shifted window attention in Swin Transformer?**
   - Applies attention within local windows
   - Shifts windows in alternate layers for information flow
   - Reduces complexity from $O(N^2)$ to $O(N)$

5. **How does DETR formulate object detection?**
   - Direct set prediction without NMS
   - Bipartite matching with Hungarian algorithm
   - End-to-end transformer encoder-decoder

6. **Why is pre-training crucial for ViTs?**
   - Transformers are data-hungry
   - Large-scale pre-training (ImageNet-21k, etc.) essential
   - Transfer learning provides significant boost

7. **Explain the difference between ViT and Swin Transformer**
   - ViT: Global self-attention, $O(N^2)$ complexity
   - Swin: Local shifted-window attention, $O(N)$ complexity
   - Swin better for dense predictions and large images

8. **What are masked autoencoders (MAE) and their advantage?**
   - Mask random patches, reconstruct masked patches
   - Asymmetric encoder-decoder
   - Better transfer learning, reduced pre-training compute

9. **How do you adapt ViT for different input resolutions?**
   - Interpolate positional embeddings
   - Adjust patch embedding stride
   - Fine-tune with warmup

10. **What is knowledge distillation in DeiT?**
    - Distill CNN teacher to ViT student
    - Enables training without large pre-training data
    - Combines supervised and distillation losses

## 🔗 Key Papers

1. **ViT** (2020): An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale
2. **DETR** (2020): End-to-End Object Detection with Transformers
3. **Swin** (2021): Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
4. **DeiT** (2021): Training data-efficient image transformers & distillation through attention
5. **T2T-ViT** (2021): Tokens-to-Token ViT: Training Vision Transformers from Scratch
6. **BEiT** (2021): BERT Pre-Training of Image Transformers
7. **MAE** (2021): Masked Autoencoders are Scalable Vision Learners
8. **Deformable DETR** (2021): Deformable DETR: Deformable Transformers for End-to-End Object Detection
9. **CoAtNet** (2021): Combining Convolution and Attention for Efficient and Flexible Vision Transformers
10. **CrossViT** (2021): Cross-Attention Multi-Scale Vision Transformers
11. **CLIP** (2021): Learning Transferable Models for Vision and Language
12. **Flamingo** (2022): A Visual Language Model for Few-Shot Learning

## 📚 Study Resources

### Libraries
- **Timm (PyTorch Image Models)**: Pre-trained ViTs and variants
- **Hugging Face Transformers**: Vision transformer models
- **OpenAI CLIP**: Vision-language models
- **Detectron2**: Object detection including DETR

### Datasets
- **ImageNet**: Standard classification benchmark
- **ImageNet-21k**: Large-scale pre-training
- **COCO**: Object detection and segmentation
- **ADE20K**: Scene segmentation
- **Cityscapes**: Autonomous driving

### Implementations
- Official implementations in papers' repositories
- Timm provides optimized implementations
- Hugging Face Model Hub for pre-trained models

## ✅ Key Takeaways

1. **Vision Transformers** apply NLP transformers to vision by tokenizing image patches
2. **Positional encodings** are critical for spatial understanding
3. **ViT requires large-scale pre-training** due to weak inductive bias
4. **Swin Transformer** achieves $O(N)$ complexity with shifted windows
5. **Hierarchical structure** (patch merging) enables dense predictions
6. **DETR** reformulates detection as set prediction problem
7. **Hybrid architectures** combine CNN and transformer strengths
8. **Self-supervised pre-training** (MAE, BEiT) reduces data requirements
9. **Shifted windows** enable efficient multi-scale feature extraction
10. **Vision Transformers are SOTA** across many computer vision tasks
11. Trend toward **unified architectures** for classification, detection, segmentation
12. **Transfer learning** is essential for practical ViT deployment

## 🔮 Future Directions

- **Efficient transformers** for mobile and edge devices
- **Multi-modal models** combining vision and language
- **Sparse attention** mechanisms for better scaling
- **3D vision transformers** for video and point clouds
- **Neuro-symbolic** combinations of transformers with explicit reasoning
- **Continuous learning** and online adaptation

---

[← Back to Computer Vision](./README.md)
