# Object Detection

## Overview

Object Detection is the computer vision task of identifying and localizing objects within images or videos. Unlike image classification which assigns a single label to an entire image, object detection must:
1. **Classify** what objects are present
2. **Localize** where they are (bounding boxes)
3. **Handle multiple objects** in a single image
4. **Deal with scale variation** (objects of different sizes)
5. **Manage occlusion** (partially hidden objects)

Object detection is fundamental to autonomous driving, surveillance, robotics, medical imaging, and many other applications.

## Table of Contents
1. [Fundamentals](#fundamentals)
2. [Performance Metrics](#performance-metrics)
3. [Two-Stage Detectors](#two-stage-detectors)
4. [Single-Stage Detectors](#single-stage-detectors)
5. [Anchor-Free Detectors](#anchor-free-detectors)
6. [Feature Pyramids](#feature-pyramids)
7. [Loss Functions](#loss-functions)
8. [Training and Optimization](#training-and-optimization)
9. [Advanced Techniques](#advanced-techniques)
10. [Applications](#applications)
11. [Practice Problems](#practice-problems)

---

## Fundamentals

### Object Detection Problem

**Input**: Image
**Output**: List of detections
```
{
  "boxes": [[x1, y1, x2, y2], ...],
  "classes": [class_id, ...],
  "scores": [confidence, ...]
}
```

### Bounding Box Representation

#### Coordinate Formats

**1. (x1, y1, x2, y2) - Corners**
```
(x1, y1): Top-left corner
(x2, y2): Bottom-right corner
Width = x2 - x1
Height = y2 - y1
```

**2. (cx, cy, w, h) - Center and Size**
```
(cx, cy): Center point
(w, h): Width and height
x1 = cx - w/2
y1 = cy - h/2
```

**3. (x, y, w, h) - Top-left and Size**
```
(x, y): Top-left corner
(w, h): Width and height
Commonly used in COCO dataset
```

### Challenges in Object Detection

1. **Multiple Scales**
   - Objects vary widely in size
   - Small objects hard to detect
   - Large objects may exceed image

2. **Aspect Ratios**
   - Different object shapes
   - Tall vs. wide objects
   - Square-ish objects

3. **Occlusion**
   - Objects partially hidden
   - Other objects obscure parts
   - Humans infer hidden parts

4. **Background Clutter**
   - Complex backgrounds
   - Similar colors to objects
   - Confusion with clutter

5. **Viewpoint Variation**
   - Different angles
   - Perspective changes
   - Rotations

6. **Class Imbalance**
   - Background much more common
   - Some classes rare
   - Hard to balance training

---

## Performance Metrics

### Intersection over Union (IoU)

Measures overlap between predicted and ground truth boxes.

$$\text{IoU} = \frac{\text{Area of Intersection}}{\text{Area of Union}}$$

```
Predicted box:
┌─────────┐
│    ┌────┼─┐ Ground truth
│    │    │ │
└────┼────┘ │
     └──────┘

Intersection: overlap area
Union: total covered area
IoU = Intersection / Union
```

**Interpretation**:
- IoU = 1.0: Perfect overlap
- IoU = 0.5: Moderate overlap
- IoU = 0.0: No overlap

### Precision and Recall

At a given confidence threshold:

**Precision**: Of detected objects, how many are correct?
$$\text{Precision} = \frac{TP}{TP + FP}$$

**Recall**: Of ground truth objects, how many detected?
$$\text{Recall} = \frac{TP}{TP + FN}$$

Where:
- TP: True Positive (correct detection)
- FP: False Positive (incorrect detection)
- FN: False Negative (missed detection)

### Average Precision (AP)

1. **For each class**:
   - Vary confidence threshold from 0 to 1
   - Calculate precision and recall at each threshold
   - Plot Precision vs. Recall curve
   - AP = Area under curve

2. **mAP (mean Average Precision)**:
   - Average AP across all classes
   - Standard metric for detection

**COCO Standard**:
```
mAP@0.50:0.95: IoU threshold 0.50 to 0.95 (default)
mAP@0.50: IoU threshold 0.50 (easier)
mAP@0.75: IoU threshold 0.75
mAP_s: Small objects (area < 32²)
mAP_m: Medium objects (32² < area < 96²)
mAP_l: Large objects (area > 96²)
```

---

## Two-Stage Detectors

Two-stage detectors split detection into two steps:
1. **Region Proposal Network (RPN)**: Find candidate regions
2. **Classification**: Classify and refine proposals

### R-CNN (Region-based CNN)

**Year**: 2014
**Authors**: Girshick et al.
**Impact**: Introduced region-based detection

**Algorithm**:
```
1. Region Proposal:
   - Use selective search to generate ~2000 candidate regions
   - Selective search: Group similar pixels hierarchically
   
2. Feature Extraction:
   - Warp each region to 227×227
   - Extract features using AlexNet
   - Get 4096-d feature vector per region
   
3. Classification:
   - SVM classifier per class
   - Linear SVM on CNN features
   
4. Bounding Box Regression:
   - Linear regression to refine box
   - Separate regressor per class
   - Predicts offsets to true box
```

**Challenges**:
- Slow (47 seconds per image)
- ~2000 forward passes per image
- Not end-to-end trainable
- Feature extraction inefficient

### Fast R-CNN

**Year**: 2015
**Authors**: Girshick
**Improvement**: Faster training and inference

**Key Innovation: ROI Pooling**

```
Problem: Regions have different sizes
Solution: Warp to fixed size inside network

ROI Pooling:
1. Get region coordinates in feature map
2. Divide region into H×W grid
3. Max pool each grid cell
4. Output: H×W×C feature map

Effect: 
- All regions → same sized output
- Enable batch processing
- Differentiable
```

**Architecture**:
```
Input Image
    ↓
CNN (VGG, AlexNet, etc.)
    ↓
Feature Maps
    ↓ ↖ Region proposals (from selective search)
ROI Pooling
    ↓
FC Layers (4096, 4096)
    ↓
Split
├─→ Classification (softmax over classes)
└─→ Bounding box regression (4 offsets)
```

**Improvements**:
- 9x faster training than R-CNN
- End-to-end trainable
- Single forward pass for feature extraction
- mAP: 66% on PASCAL VOC

### Faster R-CNN

**Year**: 2015 (same year, published after Fast R-CNN)
**Authors**: Ren et al.
**Improvement**: Learnable region proposals

**Key Innovation: Region Proposal Network (RPN)**

```
Problem: Selective search slow and non-differentiable
Solution: Learn region proposals with RPN

RPN Architecture:
Input: Feature map H×W×C
    ↓
Sliding window: 3×3 conv
    ↓
Two branches:
├─→ Classification: K anchor scores
│   Output: H×W×K (K anchors per position)
│   
└─→ Regression: K boxes
    Output: H×W×4K (4 offsets per anchor)

K anchors: Different scales and aspect ratios
Typical: 3 scales × 3 ratios = 9 anchors per position
```

**Anchors**:
```
Multiple predefined boxes at each position
Scales: 1x, 2x, 4x (relative to feature stride)
Aspect ratios: 1:1, 2:1, 1:2

Example for 16 pixel stride:
Anchor 1: 128×128, centered
Anchor 2: 256×256, centered
...

Network predicts offsets to these anchors
```

**RPN Loss**:
```
L = 1/N_cls * Σ L_cls(p_i, p_i*) + λ/N_reg * Σ L_reg(t_i, t_i*)

L_cls: Classification loss (object vs. background)
L_reg: Localization loss (box offset regression)
p_i: Predicted probability
p_i*: Ground truth (1 if IoU > 0.7, 0 if IoU < 0.3)
λ: Balance parameter (typically 10)
```

**Full Faster R-CNN**:
```
Image
    ↓
Backbone CNN (VGG, ResNet, etc.)
    ↓
Feature Maps
    ├─→ RPN
    │   ├─→ Region Proposals (~300 per image)
    │   └─→ Filtering (NMS, keep top K)
    │
    ├─→ ROI Pooling (on proposals)
    │
    └─→ Classification + Regression Head
        ├─→ Class scores
        └─→ Box refinement
```

**Performance**:
- 17 FPS on GPU (single GPU, real-time capable)
- mAP: 73% on PASCAL VOC
- End-to-end trainable
- Much faster than Fast R-CNN

### Mask R-CNN

**Year**: 2017
**Authors**: He et al.
**Extension**: Instance segmentation (detection + segmentation)

**Key Addition: Mask Head**

```
Standard R-CNN → Classification + Box regression
Mask R-CNN → Classification + Box regression + Mask

Architecture:
Input
    ↓
Backbone + FPN
    ↓
RPN → Region proposals
    ↓
ROI Align (improved ROI pooling)
    ├─→ Fully Connected Head
    │   ├─→ Class prediction
    │   └─→ Box regression
    │
    └─→ Fully Convolutional Head
        └─→ Mask prediction (pixel-level)
```

**Mask Head**:
```
ROI features (e.g., 14×14×256 from ROI Align)
    ↓
Conv 3×3, 256 channels, ReLU
    ↓
Conv 3×3, 256 channels, ReLU
    ↓
Conv 3×3, 256 channels, ReLU
    ↓
Conv 3×3, 256 channels, ReLU
    ↓
Transpose Conv 2×2, stride 2, 256 channels
    ↓
Transpose Conv 2×2, stride 2, 256 channels
    ↓
Conv 1×1, num_classes channels (per-class mask)
    ↓
Sigmoid (probability per pixel)
```

**Loss**:
```
L_total = L_classification + L_box + L_mask

L_mask: Per-pixel binary cross-entropy
Only computed for correct class
```

**Advantages**:
- Instance-level segmentation
- Each object has own mask
- Better understanding of scene
- Multi-task learning benefits

---

## Single-Stage Detectors

Single-stage detectors predict boxes and classes directly from feature maps, without explicit region proposals.

### YOLO (You Only Look Once)

**Year**: 2015
**Authors**: Redmon et al.
**Philosophy**: Treat detection as regression problem

**Key Idea**:
```
Divide image into SxS grid
Each grid cell predicts:
- B bounding boxes (with confidence)
- C class probabilities

Output: SxSx(B*5+C)
5 = (x, y, w, h, confidence)
```

**YOLO Architecture**:
```
Input: 448×448 image
    ↓
Conv layers (24 convolutional layers)
    ↓
2 Fully connected layers
    ↓
Output: 7×7×30
(7×7 grid, 2 boxes, 20 classes = 30 values per cell)

Grid interpretation:
Each cell predicts:
- 2 bounding boxes: [(x,y,w,h,conf), (x,y,w,h,conf)]
- 20 class probabilities: [p1, p2, ..., p20]
```

**Advantages**:
- Very fast (45-155 FPS)
- Real-time capable
- Global context (sees whole image)
- Fewer false positives

**Disadvantages**:
- Lower accuracy than two-stage detectors
- Struggles with small objects
- Struggles with clustered objects
- Coarse spatial precision (7×7 grid)

### YOLOv2

**Year**: 2016
**Improvements**: Better accuracy and speed

**Key Changes**:
```
1. Batch Normalization
   - Added to all conv layers
   - Better convergence
   - Faster training

2. Higher Resolution
   - 448×448 → 416×416
   - Better for small objects

3. Anchor Boxes
   - Like Faster R-CNN but in single-stage
   - Predicts offsets to anchors
   - Better initial boxes

4. Feature Pyramid
   - Multi-scale predictions
   - Detects objects at different scales

5. Passthrough Layer
   - Concatenate high-res and low-res features
   - Better small object detection

Output: 13×13×(5×num_anchors + num_classes)
```

**Improvements**:
- mAP increased from 63.4% to 76.8%
- Still real-time (67 FPS)
- Better small object detection

### YOLOv3

**Year**: 2018
**Further Improvements**:

```
1. Multi-Scale Predictions
   Predictions at 3 scales:
   - 13×13 (for large objects)
   - 26×26 (for medium objects)
   - 52×52 (for small objects)

2. Better Feature Extraction
   - DarkNet-53 backbone
   - 53 convolutional layers
   - Skip connections (residual)

3. Class Predictions
   - Logistic regression per class
   - Instead of softmax
   - Allows multiple classes per object

Loss function:
L = Σ L_confidence + Σ L_class + Σ L_bbox

More granular loss computation
```

**Performance**:
- mAP: 57.9% (COCO)
- Speed: 30 FPS on single GPU
- Good speed-accuracy trade-off

### SSD (Single Shot MultiBox Detector)

**Year**: 2016
**Authors**: Liu et al.
**Approach**: Feature pyramid with multi-scale predictions

**Architecture**:
```
Input: 300×300 image
    ↓
Base network (VGG-16, truncated before classification)
    ↓
Feature Maps (multiple scales):
    ├─→ 38×38 (stride 8)
    ├─→ 19×19 (stride 16)
    ├─→ 10×10 (stride 32)
    ├─→ 5×5   (stride 64)
    ├─→ 3×3   (stride 100)
    └─→ 1×1   (stride 300)

Each feature map:
    ↓
Small convolutional filters (3×3)
    ↓
Predict boxes and class scores
```

**Multi-Scale Detection**:
```
Different feature map scales detect different sizes
38×38: Small objects (close to pixels)
19×19: Medium objects
...
1×1: Large objects (very downsampled)

Aspect ratios:
Multiple aspect ratios per location (like YOLO anchors)
Typical: {1:1, 2:1, 1:2, 3:1, 1:3, √2:1, 1/√2:1}
```

**Advantages**:
- Fast and accurate balance
- Multi-scale approach elegant
- Good small object detection (due to high-res feature maps)
- End-to-end trainable

**Disadvantages**:
- Still lower accuracy than Faster R-CNN
- Fixed input size (300×300 or 512×512)

### RetinaNet

**Year**: 2017
**Authors**: Lin et al.
**Innovation**: Focal loss to address class imbalance

**The Class Imbalance Problem**:
```
In object detection:
- Most proposals are background (negative)
- Few are objects (positive)
- Training dominated by easy negatives
- Network doesn't learn well

Typical ratio:
- Negative proposals: 99%
- Positive proposals: 1%
```

**Focal Loss**:

$$\text{FL}(p_t) = -\alpha_t (1 - p_t)^{\gamma} \log(p_t)$$

Where:
- $p_t$ = model's probability of true class
- $\alpha_t$ = weight for class balance
- $\gamma$ = focusing parameter (typically 2)

**How it works**:
```
For easy examples (p_t ≈ 1):
(1 - p_t)^γ ≈ 0 → loss ≈ 0
Easy negatives down-weighted

For hard examples (p_t ≈ 0):
(1 - p_t)^γ ≈ 1 → loss = log(p_t)
Hard negatives contribute fully

Effect: Focus on hard examples
```

**RetinaNet Architecture**:
```
Input Image
    ↓
Feature Pyramid Network (FPN) backbone
    ↓
Parallel branches:
├─→ Classification subnet
│   Conv 3×3 × 4
│   Output: A×K predictions (A anchors, K classes)
│
└─→ Regression subnet
    Conv 3×3 × 4
    Output: A×4 predictions (A anchors, 4 offsets)

Focal Loss for classification
Smooth L1 loss for regression
```

**Performance**:
- mAP: 59.1% on COCO
- Competitive with Faster R-CNN
- Faster than Faster R-CNN
- Better balance of speed and accuracy

---

## Anchor-Free Detectors

Recent approaches that don't use predefined anchors.

### CenterNet

**Year**: 2019
**Idea**: Detect objects as points

**Approach**:
```
Treat object center as keypoint
Use center point to detect object

Architecture:
Input Image
    ↓
Backbone (ResNet, etc.)
    ↓
Heatmap Output
    ├─→ Center heatmap (object presence)
    ├─→ Offset (center location refinement)
    ├─→ Size (width and height)
    └─→ Optional: keypoints, orientation

Prediction per pixel in heatmap
```

**Advantages**:
- No anchor design needed
- Simpler pipeline
- Fewer hyperparameters
- Better for small objects

**Disadvantages**:
- Post-processing (peak detection) needed
- NMS sometimes still used

### FCOS (Fully Convolutional One-Stage)

**Year**: 2019
**Approach**: Predict box for each pixel

**Architecture**:
```
Image
    ↓
Backbone + FPN
    ↓
For each location in feature map:
├─→ Class probability (C channels)
├─→ Regression targets (4 values: l, r, t, b)
│   Distance to box edges
│
└─→ Centerness
    How close location is to box center
```

**Centerness**:
```
centerness = √(min(l,r)/max(l,r) × min(t,b)/max(t,b))

Down-weight predictions far from center
Helps NMS, improves accuracy
```

**Loss**:
```
L = L_classification + L_regression + L_centerness

Better performance than anchor-based methods
No design of anchors needed
```

---

## Feature Pyramids

Multi-scale feature extraction is crucial for detecting objects at different scales.

### FPN (Feature Pyramid Network)

**Year**: 2016
**Authors**: Lin et al.
**Problem**: Effective feature representations at all scales

**Architecture**:
```
Backbone (ResNet):
Input → C2 (stride 4)
      → C3 (stride 8)
      → C4 (stride 16)
      → C5 (stride 32)

Top-down pathway:
C5 (1×1 conv) → P5
            ↓ (upsample 2x)
            + (1×1 conv of C4) → P4
                           ↓ (upsample 2x)
                           + (1×1 conv of C3) → P3
                                          ↓ (upsample 2x)
                                          + (1×1 conv of C2) → P2

Output: P2, P3, P4, P5 (all 256 channels typically)
Same resolution information at each scale
```

**Advantages**:
- Efficient feature reuse
- Rich semantic information at all scales
- Single pass through backbone
- Widely adopted in modern detectors

---

## Loss Functions

### Localization Loss

**Smooth L1 Loss**:
$$\text{SmoothL1}(x) = \begin{cases}
0.5x^2 & \text{if } |x| < 1 \\
|x| - 0.5 & \text{otherwise}
\end{cases}$$

**Why Smooth L1 over L2 or L1**:
- L2 (MSE): Sensitive to outliers
- L1 (MAE): Not smooth at 0
- Smooth L1: Smooth, less sensitive to outliers

### Classification Loss

**Cross-Entropy Loss**:
$$L = -\sum_c y_c \log(\hat{y}_c)$$

Where:
- $y_c$ = 1 if true class, 0 otherwise
- $\hat{y}_c$ = predicted probability

**Focal Loss** (for class imbalance):
$$\text{FL} = -\alpha(1-p_t)^\gamma \log(p_t)$$

### Combined Loss

**YOLO Loss**:
```
L = L_coord + L_conf + L_class

L_coord = λ_coord Σ (x-x̂)² + (y-ŷ)² + (√w-√ŵ)² + (√h-√ĥ)²
L_conf = Σ (C - Ĉ)² + λ_noobj Σ (C - Ĉ)²
L_class = Σ (p - p̂)²

λ_coord: Weight for coordinate loss (5 in paper)
λ_noobj: Weight for no-object loss (0.5 in paper)
```

**Faster R-CNN Loss**:
```
L = L_rpn_cls + L_rpn_reg + L_cls + L_reg

Separate losses for RPN and classification head
Weighted combination
```

---

## Training and Optimization

### Data Preparation

**Image Preprocessing**:
```
1. Resize to network input size
2. Normalize by ImageNet mean/std
3. Augmentation
4. Convert to tensor
```

**Augmentation**:
```
1. Random horizontal flip
2. Random crops
3. Color jittering
4. Random perspective transforms
5. Mixup/Cutmix
6. Mosaic (YOLO)
```

**Bounding Box Augmentation**:
```
With image augmentation, must also transform boxes
- Horizontal flip: x' = W - x
- Crops: Clip and adjust coordinates
- Perspective: Transform coordinates
```

### Sampling Strategy

**Hard Negative Mining**:
```
During training, many proposals are easy negatives (background)
Instead of using all:
- Calculate loss for all proposals
- Keep only hard examples (highest loss)
- Ratio: e.g., 3:1 (hard:easy)

Focuses training on difficult cases
```

**Balanced Sampling**:
```
For each batch:
- Ensure mix of objects and background
- Typical ratio: 50% positive, 50% negative
- Positive: IoU > 0.5 with ground truth
- Negative: IoU < 0.1 with ground truth
```

### Learning Rate Schedule

**Warm-up**:
```
Start with small learning rate, increase gradually
Prevents divergence in early training
Typical: 1000 iterations with linear warmup
```

**Decay**:
```
1. Step decay: Divide by 10 at fixed steps
   E.g., at 100K and 130K iterations
   
2. Cosine annealing: Smooth decay
   lr = 0.5 × lr_init × (1 + cos(π × current/total))
   
3. Exponential: lr = lr_init × (0.1)^(epoch/epochs)
```

### Optimization

**Momentum SGD**:
```
Most common optimizer for detection

v = momentum × v + (1 - momentum) × gradient
weight = weight - learning_rate × v

momentum: typically 0.9
learning_rate: depends on batch size, typically 0.01-0.1
```

**Batch Size**:
```
Larger batches:
- More stable gradients
- Better hardware utilization
- But need higher learning rate
- Typical: 16-128 depending on GPU memory

Learning rate scaling:
lr_new = lr_base × (batch_size_new / batch_size_base)
```

---

## Advanced Techniques

### Non-Maximum Suppression (NMS)

**Problem**: Detection networks often output multiple overlapping boxes for same object.

**Algorithm**:
```
1. Sort predictions by confidence score
2. Select highest confidence box
3. Remove all boxes with IoU > threshold to selected box
4. Repeat until no boxes left

Result: One box per object (ideally)
```

**Code Pseudocode**:
```python
def nms(boxes, scores, threshold):
    indices = scores.argsort()[::-1]  # Sort descending
    keep = []
    
    while len(indices) > 0:
        keep.append(indices[0])
        if len(indices) == 1:
            break
        
        # Calculate IoU with first box
        ious = iou(boxes[indices[0]], boxes[indices[1:]])
        
        # Keep boxes with IoU below threshold
        indices = indices[1:][ious < threshold]
    
    return keep
```

**Issues**:
- Fixed threshold (0.5) not optimal for all cases
- Cannot recover if NMS removes correct boxes
- Greedy, not global optimization

**Soft-NMS**:
```
Instead of removing high-IoU boxes, reduce their confidence
Better for crowded scenes
Still used in modern detectors
```

### Network Pruning and Quantization

**Pruning**:
```
Remove unimportant weights
- Magnitude pruning: Remove small weights
- Structured pruning: Remove channels/filters
- Results in speedup and smaller models
```

**Quantization**:
```
Reduce precision of weights and activations
- INT8: 32-bit → 8-bit
- Reduces memory 4x
- Faster inference on mobile
- Minimal accuracy loss with proper training
```

### Knowledge Distillation

```
Train small student detector
using large teacher detector

Student learns to match teacher outputs
- Soft targets (probabilities)
- Feature matching
- Attention transfer

Result:
- Smaller model with better accuracy
- Useful for edge devices
```

---

## Applications

### Autonomous Vehicles

```
Tasks:
- Vehicle detection
- Pedestrian detection
- Lane detection
- Traffic sign recognition

Requirements:
- Real-time (~30 FPS)
- High accuracy
- Works in various lighting
- Robust to weather (rain, snow)

Typical approach:
- YOLO variant or SSD for speed
- Or Faster R-CNN for accuracy
- Multiple models for different tasks
```

### Face Detection

```
Specialized detectors:
- S3FD (Single Stage Headless Face Detector)
- RetinaFace
- YuNet

Challenges:
- Extreme aspect ratios
- Small faces
- Rotated faces
- Occluded faces

Typical:
- High recall important (not missing faces)
- May use cascaded approach
- Post-processing to clean up
```

### Medical Image Detection

```
Applications:
- Lesion detection
- Tumor detection
- Anatomical landmark detection

Challenges:
- 3D volumes (must extend methods)
- Small objects
- Subtle anomalies
- Limited labeled data

Typical:
- Faster R-CNN or RetinaNet
- Small object detection techniques
- Transfer learning from natural images
```

### Surveillance and Video

```
Applications:
- Person detection
- Crowd analysis
- Anomaly detection

Challenges:
- Videos (can use temporal information)
- Various scales and viewpoints
- Occlusion in crowds

Extensions:
- Temporal modeling
- Tracking across frames
- Multi-object tracking
```

---

## Practice Problems

### Problem 1: Implement YOLO Detection

```
Task: Build simple YOLO detector

1. Create SxS grid output
   S=7, C=20 classes, B=2 boxes
   
2. Implement detection loss
   Coordinate loss + confidence loss + class loss
   
3. Generate predictions from network output
   Extract boxes, scores
   Apply NMS
   
4. Evaluate on COCO/PASCAL VOC
   Calculate mAP
   
5. Visualize detections on images
```

### Problem 2: Feature Pyramid Implementation

```
Task: Implement FPN

1. Build backbone (ResNet-50)
   Extract C2, C3, C4, C5

2. Top-down pathway
   1×1 conv on C5
   Upsample and fuse with C4
   Repeat for C3, C2
   
3. Apply detection head
   Classification and regression
   
4. Compare with single-scale features
   Measure performance at different scales
```

### Problem 3: Anchor Design

```
Task: Design anchors for YOLO

1. Analyze dataset
   Distribution of object scales and aspect ratios
   
2. Use K-means clustering
   Cluster ground truth boxes
   K anchors as cluster centers
   
3. Compare hand-designed vs. learned anchors
   Training curves
   Final mAP
   
4. Visualize anchor matches
   Which anchors match which ground truth
```

### Problem 4: Non-Maximum Suppression

```
Task: Implement and analyze NMS

1. Implement standard NMS
   Greedy selection with IoU threshold
   
2. Implement Soft-NMS
   Reduce confidence instead of removing
   
3. Analyze failures
   Cases where NMS removes correct boxes
   Crowded scenes
   
4. Compare NMS variants
   Hard-NMS vs. Soft-NMS
   Other NMS variants
   
5. Visualize suppression process
   Show which boxes are removed
```

### Problem 5: Training Pipeline

```
Task: Build complete training pipeline

1. Data preparation
   Load COCO or PASCAL VOC
   Implement data augmentation
   
2. Model creation
   Build detector from scratch
   Or fine-tune pre-trained
   
3. Training loop
   Forward pass
   Loss calculation
   Backward pass
   Optimization step
   
4. Validation
   Run on validation set
   Calculate mAP
   Save best model
   
5. Analysis
   Training curves
   Error analysis
   Failure cases
```

### Problem 6: Detector Comparison

```
Task: Compare detection architectures

Implement or use pre-trained models:
- YOLO variants (fast)
- SSD (balanced)
- Faster R-CNN (accurate)
- RetinaNet (modern)

Evaluate on:
- Speed (FPS)
- Accuracy (mAP)
- Model size
- Memory usage
- Inference latency

Create trade-off plots:
- Accuracy vs. Speed
- Accuracy vs. Model Size
- FPS vs. mAP

Which best for your use case?
```

---

## Key Takeaways

1. **Two types of detectors**:
   - Two-stage: Accurate but slower (Faster R-CNN)
   - Single-stage: Faster but less accurate (YOLO, SSD)

2. **Modern approach: Anchor-free**:
   - CenterNet, FCOS
   - Simpler pipeline
   - Comparable accuracy

3. **Feature pyramids critical**:
   - Multi-scale detection
   - FPN widely adopted
   - Enables better small object detection

4. **Class imbalance is key**:
   - Most proposals are background
   - Focal loss addresses this
   - Sampling strategies important

5. **No single best detector**:
   - Choose based on constraints
   - Speed vs. accuracy trade-off
   - Application requirements

6. **NMS is simple but effective**:
   - Basic algorithm still useful
   - Soft-NMS improvements marginal
   - Post-processing matters

---

## Interview Tips

1. **Know the evolution**:
   - R-CNN → Fast R-CNN → Faster R-CNN
   - Understand innovations at each step
   - Why two-stage vs. single-stage

2. **Understand IoU and mAP**:
   - How they're calculated
   - Why they're standard metrics
   - Trade-offs

3. **Know key innovations**:
   - Anchor boxes and RPN
   - Multi-scale detection
   - Focal loss for imbalance
   - Anchor-free approaches

4. **Be ready to discuss**:
   - Why your detector of choice
   - Trade-offs with alternatives
   - How to improve performance
   - Failure cases and solutions

5. **Practical implementation**:
   - Can you implement NMS?
   - How would you compute mAP?
   - Design loss function?
   - Handle class imbalance?

---

## References and Further Reading

- Girshick et al. 2014: "R-CNN - Region-based CNN for Object Detection"
- Girshick 2015: "Fast R-CNN"
- Ren et al. 2015: "Faster R-CNN"
- He et al. 2017: "Mask R-CNN"
- Redmon et al. 2015: "YOLO - You Only Look Once"
- Redmon & Farhadi 2016: "YOLOv2"
- Redmon & Farhadi 2018: "YOLOv3"
- Liu et al. 2016: "SSD - Single Shot MultiBox Detector"
- Lin et al. 2017: "RetinaNet - Focal Loss"
- Lin et al. 2016: "FPN - Feature Pyramid Networks"
- Zhou et al. 2019: "CenterNet - Objects as Points"
- Tian et al. 2019: "FCOS - Fully Convolutional One-Stage"
- Papers with Code (object detection implementations)
- Detectron2 (Facebook Research detection framework)
- MMDetection (OpenMMLab detection library)

---

[← Back to Computer Vision](./README.md) | [Previous: CNN Architectures](./CNNArchitectures.md) | [Next: Semantic Segmentation →](./SemanticSegmentation.md)
