# Computer Vision Fundamentals

## Overview

Computer Vision is the field of artificial intelligence that enables computers to interpret and understand visual information from images and videos. It seeks to automate tasks that the human visual system can perform, such as recognizing objects, understanding spatial relationships, and extracting meaningful information from visual data. Computer vision is fundamental to many modern applications including autonomous driving, medical imaging, facial recognition, and robotics.

## Table of Contents
1. [Introduction to Computer Vision](#introduction-to-computer-vision)
2. [Digital Image Representation](#digital-image-representation)
3. [Image Processing Fundamentals](#image-processing-fundamentals)
4. [Convolution Operations](#convolution-operations)
5. [Feature Detection and Extraction](#feature-detection-and-extraction)
6. [Image Filtering and Enhancement](#image-filtering-and-enhancement)
7. [Morphological Operations](#morphological-operations)
8. [Edge Detection](#edge-detection)
9. [Introduction to Convolutional Neural Networks](#introduction-to-convolutional-neural-networks)
10. [Applications](#applications)
11. [Practice Problems](#practice-problems)

---

## Introduction to Computer Vision

### What is Computer Vision?

Computer Vision is a field that aims to enable machines to "see" and understand the visual world. It involves:
- **Image Acquisition**: Capturing images using cameras or sensors
- **Image Processing**: Manipulating raw images to extract features
- **Feature Extraction**: Identifying meaningful patterns and structures
- **Analysis and Interpretation**: Making decisions based on visual information
- **High-Level Understanding**: Recognizing objects, scenes, and concepts

### The Computer Vision Pipeline

```
Real World Scene
     ↓
Camera/Sensor (Image Acquisition)
     ↓
Digital Image
     ↓
Image Processing (Filtering, Enhancement)
     ↓
Feature Extraction (Edges, Corners, Textures)
     ↓
Feature Representation (Descriptors, Embeddings)
     ↓
Classification/Detection (Neural Networks)
     ↓
Interpretation & Output (Labels, Bounding Boxes)
```

### Historical Evolution

**Classical Computer Vision (1960s-2000s)**:
- Hand-crafted features (SIFT, SURF, HOG)
- Geometric approaches
- Statistical methods
- Limited success on complex tasks

**Deep Learning Era (2010s-present)**:
- CNN architectures learn features automatically
- Large-scale datasets (ImageNet)
- GPU acceleration
- State-of-the-art performance
- End-to-end learning

### Key Applications

- **Object Detection**: Identifying and locating objects in images
- **Image Classification**: Assigning labels to entire images
- **Semantic Segmentation**: Pixel-level classification
- **Instance Segmentation**: Individual object segmentation
- **Pose Estimation**: Locating body joints
- **Face Recognition**: Identifying individuals
- **Medical Imaging**: Disease diagnosis and analysis
- **Autonomous Vehicles**: Navigation and obstacle detection
- **Robotics**: Visual feedback and manipulation
- **Document Analysis**: Text recognition and extraction

---

## Digital Image Representation

### Image Structure

A **digital image** is a 2D array of pixel values representing visual information.

#### Grayscale Images
```
Dimensions: Height × Width (H × W)
Value Range: 0-255 (unsigned 8-bit integer)
             0 = Black, 255 = White

Example 4×4 Image:
⎡ 50  100  150  200 ⎤
⎢ 75  125  175  225 ⎥
⎢ 90  140  190  240 ⎥
⎣ 110 160  210  255 ⎦

Each cell is a pixel with intensity value
```

#### Color Images (RGB)
```
Dimensions: Height × Width × 3 (H × W × C)
Channels: Red, Green, Blue
Value Range: 0-255 per channel

Example Pixel at (0,0):
[255, 0, 0] = Pure Red
[0, 255, 0] = Pure Green
[0, 0, 255] = Pure Blue
[255, 255, 0] = Yellow (Red + Green)
[128, 128, 128] = Gray
```

#### Other Color Spaces

**RGBA (with Alpha Channel)**:
```
Includes transparency channel (Alpha)
Useful for overlaying images
```

**HSV (Hue, Saturation, Value)**:
```
Hue: Color (0-360°)
Saturation: Purity of color (0-100%)
Value: Brightness (0-100%)

Useful for color-based detection
More intuitive than RGB for humans
```

**YCbCr**:
```
Y: Luminance (brightness)
Cb, Cr: Chrominance (color information)

Used in compression and video
Exploits human sensitivity to brightness over color
```

### Image Size and Resolution

**Resolution**: Number of pixels in an image
```
VGA: 640 × 480 = 307,200 pixels
HD: 1280 × 720 = 921,600 pixels
Full HD: 1920 × 1080 = 2,073,600 pixels
4K: 3840 × 2160 = 8,294,400 pixels
```

**File Size**:
```
Grayscale, 8-bit: Size = H × W × 1 byte
RGB, 8-bit: Size = H × W × 3 bytes

1920×1080 RGB uncompressed = 6.2 MB
Compression reduces significantly (JPEG, PNG)
```

### Image Coordinates

```
Top-left origin (0, 0)
x-axis points right
y-axis points down

     (0,0) →  x
      ↓
      y [1,2,3,...]
        [4,5,6,...]
        [7,8,9,...]
```

---

## Image Processing Fundamentals

### Linear Image Operations

#### Pixel-wise Operations

Simple element-wise transformations:
```
Output[i,j] = f(Input[i,j])

Examples:
1. Brightness: Out = In + constant
2. Contrast: Out = In × constant
3. Inversion: Out = 255 - In
4. Thresholding: Out = 255 if In > threshold else 0
```

#### Arithmetic Operations

```
1. Addition: C = A + B (blend images)
2. Subtraction: C = A - B (difference detection)
3. Multiplication: C = A × B (element-wise)
4. Division: C = A / B (ratio images)

Clipping: Result must stay in valid range [0, 255]
```

### Neighborhood Operations

Operations using pixel and its neighbors:

```
Pixel neighborhood (3×3):
⎡ p1  p2  p3 ⎤
⎢ p4  p5  p6 ⎥
⎣ p7  p8  p9 ⎦

Output[i,j] = f(p1, p2, ..., p9)
```

#### Local Averaging (Smoothing)

```
Output[i,j] = (p1 + p2 + ... + p9) / 9

Effect: Blur, noise reduction
Problem: Blurs edges and details
```

#### Weighted Averaging

```
Output[i,j] = (w1×p1 + w2×p2 + ... + w9×p9) / sum(w)

Allows different weights for different positions
Forms basis of convolution and filtering
```

---

## Convolution Operations

### What is Convolution?

Convolution is a fundamental operation in image processing and deep learning. It applies a small filter (kernel) across the entire image.

### 1D Convolution Example

```
Input:    [1, 2, 3, 4, 5]
Kernel:   [1, 0, -1]

Convolution at position 0:
[1×1 + 2×0 + 3×(-1)] = 1 + 0 - 3 = -2

At position 1:
[2×1 + 3×0 + 4×(-1)] = 2 + 0 - 4 = -2

At position 2:
[3×1 + 4×0 + 5×(-1)] = 3 + 0 - 5 = -2

Output: [-2, -2, -2] (if valid convolution)
```

### 2D Convolution

```
Input Image (5×5):
⎡ 1  2  3  4  5 ⎤
⎢ 2  4  6  8  10⎥
⎢ 3  6  9  12 15⎥
⎢ 4  8  12 16 20⎥
⎣ 5  10 15 20 25⎦

Kernel (3×3):
⎡ 1  0 -1 ⎤
⎢ 2  0 -2 ⎥
⎣ 1  0 -1 ⎦

Convolution at position (0,0):
⎡1×1  2×0  3×(-1)⎤   ⎡1  0  -3⎤
⎢2×2  4×0  6×(-2)⎥ = ⎢4  0  -12⎥ Sum = -10
⎣3×1  6×0  9×(-1)⎦   ⎣3  0  -9⎦
```

### Convolution Parameters

#### Padding

**Valid Convolution (No Padding)**:
```
Input: H × W
Kernel: K × K
Output: (H - K + 1) × (W - K + 1)

Example: 28×28 input, 5×5 kernel
Output: (28-5+1)×(28-5+1) = 24×24
```

**Same Padding (Zero Padding)**:
```
Add zeros around border to maintain size
Padding = (K-1)/2 for K odd kernel

Output: H × W (same as input)
```

**Full Convolution**:
```
Padding = K - 1
Output: (H + K - 1) × (W + K - 1)
```

#### Stride

**Stride = 1** (default):
```
Move kernel 1 pixel at a time
```

**Stride = 2**:
```
Move kernel 2 pixels at a time
Reduces output size by 2x in each dimension
```

**Output Size Formula**:
$$\text{Output Size} = \left\lfloor \frac{H - K + 2P}{S} \right\rfloor + 1$$

Where:
- H = input height
- K = kernel size
- P = padding
- S = stride

### Types of Kernels

#### Edge Detection Kernel (Sobel X)

```
⎡ -1  0  1 ⎤
⎢ -2  0  2 ⎥
⎣ -1  0  1 ⎦

Detects vertical edges
Weights center row more
```

#### Edge Detection Kernel (Sobel Y)

```
⎡ -1 -2 -1 ⎤
⎢  0  0  0 ⎥
⎣  1  2  1 ⎦

Detects horizontal edges
```

#### Blur Kernel (Gaussian)

```
1/16 × ⎡ 1  4  1 ⎤
       ⎢ 4  16 4 ⎥
       ⎣ 1  4  1 ⎦

Smooths image, removes high frequencies
```

#### Sharpen Kernel

```
⎡  0 -1  0 ⎤
⎢ -1  5 -1 ⎥
⎣  0 -1  0 ⎦

Enhances edges and details
```

#### Identity Kernel

```
⎡ 0  0  0 ⎤
⎢ 0  1  0 ⎥
⎣ 0  0  0 ⎦

No change to image
Used as reference
```

---

## Feature Detection and Extraction

### What are Features?

**Features** are distinctive patterns, structures, or characteristics in an image that can be used to understand content.

**Types of Features**:
- **Edges**: Abrupt changes in intensity
- **Corners**: Points where two edges meet
- **Blobs**: Regions with uniform characteristics
- **Textures**: Patterns of intensity variations
- **Shapes**: Geometric structures

### Corner Detection

#### Harris Corner Detection

A corner is a point where the intensity changes rapidly in multiple directions.

**Algorithm**:
```
1. Compute image gradients (Ix, Iy)
   Using Sobel operators

2. Compute gradient products (IxIx, IyIy, IxIy)
   In small neighborhood

3. Apply Gaussian weighting
   Weight nearby pixels more

4. Compute Harris corner response:
   R = Det(M) - k×Trace(M)²
   
   Where M = ⎡ Σ(Ix²)    Σ(IxIy) ⎤
             ⎣ Σ(IxIy)   Σ(Iy²)  ⎦

5. Threshold R to find corners
   R > threshold = corner detected
```

**Interpretation**:
```
R >> 0: Corner (large gradients both directions)
R ≈ 0: Edge or flat region
R << 0: Edge (large gradient one direction)
```

### Scale-Invariant Feature Transform (SIFT)

One of the most important handcrafted features.

**4 Stages**:

1. **Scale-Space Extrema Detection**
   ```
   - Build Gaussian pyramid
   - Find extrema in Laplacian
   - Detects features at multiple scales
   ```

2. **Keypoint Localization**
   ```
   - Refine extrema position
   - Discard low-contrast points
   - Eliminate edge responses
   ```

3. **Orientation Assignment**
   ```
   - Compute gradient orientations around keypoint
   - Assign dominant orientation
   - Achieves rotation invariance
   ```

4. **Keypoint Descriptor**
   ```
   - 16×16 neighborhood around keypoint
   - Divide into 4×4 grid
   - Compute 8-bin histogram per grid cell
   - 128-dimensional descriptor vector
   
   Properties:
   - Robust to rotation, scale, illumination
   - Distinctive for matching
   ```

**Advantages**:
- Robust and reliable
- Works at multiple scales
- Rotation and illumination invariant
- Distinctive descriptors

**Disadvantages**:
- Computationally expensive
- Patented (licensing issues)
- Superseded by learned features (deep learning)

### SURF (Speeded-Up Robust Features)

Faster alternative to SIFT:
```
- Uses Hessian determinant instead of Laplacian
- Integral images for speed
- 64-dimensional descriptor

Faster but less distinctive than SIFT
```

### ORB (Oriented FAST and Rotated BRIEF)

Open-source, faster alternative:
```
- FAST corner detection
- BRIEF binary descriptors
- Orientation correction

Fast, free, good for real-time applications
Less distinctive than SIFT/SURF
```

---

## Image Filtering and Enhancement

### Linear Filters

**Convolution-based spatial filters**

#### Smoothing Filters

**Box Filter (Average)**:
```
1/9 × ⎡ 1 1 1 ⎤
      ⎢ 1 1 1 ⎥
      ⎣ 1 1 1 ⎦

Effect: Uniform blur
Problem: All pixels weighted equally
```

**Gaussian Filter**:
```
Weight by Gaussian distribution
Center pixels weighted more than edges

σ = standard deviation controls blur amount
Larger σ = more blur
```

**Median Filter**:
```
Replace pixel with median of neighborhood
Non-linear filter

Good for salt-and-pepper noise
Preserves edges better than Gaussian
```

### Image Enhancement

#### Contrast Enhancement (Histogram Equalization)

Problem: Image with poor contrast

```
Original histogram: concentrated in narrow range
Solution: Stretch to use full range

Algorithm:
1. Compute histogram of input
2. Compute cumulative distribution function (CDF)
3. Normalize CDF to [0, 255]
4. Map each pixel value using CDF

Result: Better contrast, more visible details
```

#### Adaptive Histogram Equalization

```
Instead of global histogram,
Use local histogram in small regions

Improves contrast locally
Better results for images with varying brightness
```

#### Image Sharpening

```
High-pass filtering enhances edges

Method:
Output = Input - (Blurred Input)

Or use sharpening kernel directly:
⎡  0 -1  0 ⎤
⎢ -1  5 -1 ⎥
⎣  0 -1  0 ⎦
```

---

## Morphological Operations

Morphological operations process shapes in binary images.

### Binary Images

```
Image with only two values: 0 (background) and 1 (foreground)
Foreground: objects of interest
Background: everything else
```

### Erosion

**Definition**: Remove outer layer of foreground

```
Output[i,j] = 1 if ALL neighbors in kernel are 1
             = 0 otherwise

Effect: Shrink foreground, expand background
Removes small objects
Breaks thin connections
```

**Example**:
```
Input:              After Erosion (3×3 kernel):
⎡ 0 1 1 1 0 ⎤      ⎡ 0 0 0 0 0 ⎤
⎢ 0 1 1 1 0 ⎥  →  ⎢ 0 0 1 0 0 ⎥
⎢ 0 1 1 1 0 ⎥      ⎢ 0 0 1 0 0 ⎥
⎣ 0 0 0 0 0 ⎦      ⎣ 0 0 0 0 0 ⎦
```

### Dilation

**Definition**: Add outer layer to foreground

```
Output[i,j] = 1 if ANY neighbor in kernel is 1
             = 0 otherwise

Effect: Grow foreground, shrink background
Fills holes
Merges nearby objects
```

**Example**:
```
Input:              After Dilation (3×3 kernel):
⎡ 0 0 0 0 0 ⎤      ⎡ 0 1 1 1 0 ⎤
⎢ 0 1 1 1 0 ⎥  →  ⎢ 1 1 1 1 1 ⎥
⎢ 0 1 1 1 0 ⎥      ⎢ 1 1 1 1 1 ⎥
⎣ 0 0 0 0 0 ⎦      ⎣ 0 1 1 1 0 ⎦
```

### Opening (Erosion then Dilation)

```
A ∘ B = (A ⊖ B) ⊕ B

Effect:
- Removes small foreground objects
- Smooths boundaries
- Doesn't change large objects much
```

### Closing (Dilation then Erosion)

```
A • B = (A ⊕ B) ⊖ B

Effect:
- Fills small background holes
- Smooths boundaries
- Doesn't change large objects much
```

---

## Edge Detection

Edges are important features representing object boundaries.

### Sobel Operator

```
Sobel X (vertical edges):
⎡ -1  0  1 ⎤
⎢ -2  0  2 ⎥
⎣ -1  0  1 ⎦

Sobel Y (horizontal edges):
⎡ -1 -2 -1 ⎤
⎢  0  0  0 ⎥
⎣  1  2  1 ⎦

Edge magnitude: √(Gx² + Gy²)
Edge direction: atan2(Gy, Gx)
```

### Canny Edge Detection

State-of-the-art edge detection algorithm:

**Algorithm**:
```
1. Gaussian smoothing
   Reduce noise before edge detection

2. Gradient computation
   Use Sobel or Prewitt operators
   Compute magnitude and direction

3. Non-maximum suppression
   Thin edges (keep only local maxima)
   Suppress non-maximum gradients

4. Double thresholding
   Strong edges: intensity > high_threshold
   Weak edges: low_threshold < intensity < high_threshold
   Non-edges: intensity < low_threshold

5. Edge tracking by hysteresis
   Strong edges = final edges
   Weak edges = edges if connected to strong edges
   Connected = adjacent pixels

Result: Thin, connected edge map
```

**Advantages**:
- High-quality edge detection
- Few false positives
- Well-connected edges
- Robust to noise

---

## Introduction to Convolutional Neural Networks

### Limitations of Traditional Methods

**Hand-crafted Features Problems**:
- Domain expertise required
- Hard to design for new domains
- Not adaptable to new tasks
- Manual tuning needed
- Limited generalization

### Convolutional Neural Networks (CNNs)

**Solution**: Learn features automatically using neural networks

**Key Components**:

#### 1. Convolutional Layer

```
Applies learnable filters to image
Filter size: typically 3×3, 5×5
Learns to detect features (edges, textures, shapes)
Parameters shared across image
```

#### 2. Activation Function

```
Introduces non-linearity
ReLU (Rectified Linear Unit): max(0, x)
Sigmoid: 1/(1+e^-x)
Tanh: tanh(x)
```

#### 3. Pooling Layer

```
Downsamples feature maps
Max Pooling: takes maximum in region
Average Pooling: takes average

Effect:
- Reduces spatial dimensions
- Reduces parameters
- Provides translational invariance
- Computational efficiency
```

#### 4. Fully Connected Layer

```
Standard neural network layer
Connects all neurons to all inputs
Used at end for classification
```

### Basic CNN Architecture

```
Input Image (e.g., 28×28×1 for MNIST)
    ↓
Conv Layer (32 filters, 3×3) → 26×26×32
    ↓
ReLU Activation
    ↓
Max Pooling (2×2) → 13×13×32
    ↓
Conv Layer (64 filters, 3×3) → 11×11×64
    ↓
ReLU Activation
    ↓
Max Pooling (2×2) → 5×5×64
    ↓
Flatten → 1600 units
    ↓
Dense Layer → 128 units
    ↓
ReLU Activation
    ↓
Output Layer → 10 units (for 10 classes)
    ↓
Softmax → Probabilities
```

### Why CNNs Work Well

1. **Local Connectivity**: Exploits spatial locality
2. **Weight Sharing**: Same filters applied everywhere
3. **Hierarchical Features**: Learn simple features first, combine into complex features
4. **Translation Invariance**: Similar objects recognized regardless of position
5. **Automatic Feature Learning**: No manual feature engineering needed

### Feature Hierarchy

```
Layer 1: Low-level features
         Edges, corners, colors
         
Layer 2: Mid-level features
         Textures, simple shapes
         
Layer 3: High-level features
         Object parts
         
Layer 4: Semantic features
         Object categories
```

Visualizing learned features:
- Early layers: Simple patterns (edges)
- Middle layers: Textures and shapes
- Deep layers: Complex patterns (faces, objects)

---

## Applications

### Image Classification

Assign label to entire image
```
Input: Image
Output: Class label (dog, cat, car, etc.)

Typical accuracy:
- CIFAR-10: >99%
- ImageNet-1000: >97%
```

### Object Detection

Locate and classify objects
```
Input: Image
Output: Bounding boxes + class labels for each object

Applications:
- Autonomous vehicles
- Security systems
- Retail analytics
```

### Image Segmentation

Pixel-level classification
```
Semantic: Assign class to each pixel
Instance: Separate individual objects

Applications:
- Medical image analysis
- Autonomous driving
- Scene understanding
```

### Face Recognition

Identify individuals
```
Pipeline:
1. Face detection
2. Face alignment
3. Feature extraction
4. Comparison/matching

Applications:
- Security and authentication
- Surveillance
- Photo organization
```

### Medical Imaging

Analyze X-rays, CT scans, MRI
```
Tasks:
- Disease detection
- Tumor segmentation
- Severity assessment

Deep learning shows great promise
Often matches or exceeds radiologist performance
```

---

## Practice Problems

### Problem 1: Image Processing Basics

**Task**: Implement image processing operations
```
1. Load a color image
2. Convert to grayscale
3. Apply Gaussian blur (σ=2)
4. Apply Sobel edge detection
5. Enhance contrast using histogram equalization
6. Combine results
```

### Problem 2: Convolution Operation

**Task**: Implement 2D convolution
```
1. Implement from scratch (not using library)
2. Test with different kernels (blur, edge detection, sharpen)
3. Compare results
4. Discuss padding and stride effects
```

### Problem 3: Feature Detection

**Task**: Detect corners and features
```
1. Load image
2. Implement Harris corner detection
3. Detect keypoints
4. Visualize detected corners
5. Compare with SIFT/ORB

Analyze:
- How many corners detected?
- Where are they located?
- Robustness to noise?
```

### Problem 4: Morphological Operations

**Task**: Image processing with morphology
```
1. Create binary image (or threshold)
2. Perform erosion
3. Perform dilation
4. Perform opening and closing
5. Analyze effects on object shapes
6. Combine to clean up image
```

### Problem 5: Edge Detection Comparison

**Task**: Compare edge detection methods
```
1. Load test image
2. Apply Sobel, Canny, Laplacian
3. Compare results:
   - Edge quality
   - Noise sensitivity
   - Computational cost
4. Tune parameters
5. Analyze trade-offs
```

### Problem 6: Simple CNN Implementation

**Task**: Build basic CNN for MNIST
```
1. Load MNIST dataset
2. Create simple CNN:
   - Conv + ReLU + Pool
   - Conv + ReLU + Pool
   - Flatten + Dense
   
3. Train the model
4. Evaluate accuracy
5. Visualize learned filters
6. Analyze errors
```

---

## Key Takeaways

1. **Image Fundamentals**:
   - Understand pixel representation
   - Know different image formats and color spaces
   - Grasp basic image transformations

2. **Convolution is Central**:
   - Foundation of image processing
   - Basis of CNNs
   - Efficient with proper implementation

3. **Feature Extraction**:
   - Handcrafted features (SIFT) still useful
   - Learned features superior for complex tasks
   - Hierarchy of representations critical

4. **Preprocessing Matters**:
   - Image quality affects results
   - Normalization improves learning
   - Augmentation helps generalization

5. **CNN Architecture Design**:
   - Deeper doesn't always mean better
   - Skip connections help information flow
   - Regularization prevents overfitting

6. **Modern Approaches**:
   - Transformers emerging in vision
   - Self-supervised learning promising
   - Multi-task learning effective

---

## Interview Tips

1. **Understand Fundamentals**:
   - What is convolution exactly?
   - Why do we use pooling?
   - How does backprop work in CNNs?

2. **Know Common Architectures**:
   - AlexNet, VGG, ResNet concepts
   - Why they improved over time
   - Trade-offs between them

3. **Discuss Practical Considerations**:
   - Computational cost vs. accuracy
   - Inference speed requirements
   - Memory constraints

4. **Be Ready for Implementation**:
   - Code a convolution operation
   - Build simple neural network
   - Load and process images

5. **Analyze Trade-offs**:
   - Accuracy vs. speed
   - Model complexity vs. generalization
   - Precision vs. recall

---

## References and Further Reading

- Gonzalez & Woods: "Digital Image Processing"
- LeCun et al.: "Deep Learning in Convolutional Networks"
- Simonyan & Zisserman: "Very Deep Convolutional Networks (VGG)"
- He et al.: "Deep Residual Learning for Image Recognition (ResNet)"
- OpenCV tutorials and documentation
- Papers with Code (computer vision section)
- Fast.ai Computer Vision course
- Stanford CS231n: Convolutional Neural Networks

---

[← Back to Computer Vision](./README.md) | [Next: CNN Architectures →](./CNNArchitectures.md)
