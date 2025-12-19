# Image Generation

## 📚 Overview

Image generation is the task of creating new, realistic images from scratch or conditioning on specific inputs. This involves learning the data distribution of images and sampling from it to generate novel content. Image generation has applications in art, data augmentation, style transfer, super-resolution, and creative tasks.

**Key Goals:**
- Generate realistic, high-quality images
- Learn meaningful representations of visual data
- Conditional generation based on text, sketches, or class labels
- Efficient sampling and inference

## 🎯 Fundamental Concepts

### 1. Generative Models vs Discriminative Models
- **Generative**: Model $P(X, Y)$ - can generate data
- **Discriminative**: Model $P(Y|X)$ - classify or predict
- Generative models are harder to train but more flexible

### 2. Latent Space
- Low-dimensional representation of high-dimensional data
- Points in latent space correspond to different generated images
- Enables meaningful interpolation between generated samples

### 3. Loss Functions and Training
- **Reconstruction Loss**: How well generated images match targets
- **Adversarial Loss**: Similarity between real and fake distributions
- **Perceptual Loss**: Uses pre-trained networks to measure similarity
- **KL Divergence**: Measures distribution difference

## 🎯 GANs (Generative Adversarial Networks)

### Core Concept
GANs consist of two networks competing in a game:
1. **Generator (G)**: Creates fake images from random noise
2. **Discriminator (D)**: Classifies images as real or fake

**Training Objective:**
$$\min_G \max_D V(D, G) = \mathbb{E}_{x \sim p_{\text{data}}}[\log D(x)] + \mathbb{E}_{z \sim p_z}[\log(1 - D(G(z)))]$$

### Architecture Details

**Generator:**
- Input: Random noise vector $z$ from latent space
- Transposed convolutions for upsampling
- Batch normalization and ReLU activations
- Output: Generated image with tanh activation

**Discriminator:**
- Input: Real or generated image
- Convolutional layers for feature extraction
- Leaky ReLU activations
- Output: Probability that input is real

### Training Process
1. **Discriminator Step**: Maximize ability to distinguish real/fake
   - Train on real images → output 1
   - Train on fake images → output 0
   
2. **Generator Step**: Fool discriminator
   - Generate images
   - Train discriminator to output 1 for fake images

3. **Equilibrium**: Both networks improve simultaneously

### GAN Variants

#### DCGAN (Deep Convolutional GAN)
**Key Improvements:**
- Convolutional layers instead of fully connected
- Batch normalization in both networks
- Leaky ReLU in discriminator, ReLU in generator
- No pooling layers (stride for downsampling)

**Architecture Guidelines:**
- Generator: transposed convolutions, batch norm, ReLU
- Discriminator: strided convolutions, batch norm, Leaky ReLU

#### Conditional GAN (cGAN)
**Concept:**
- Generate images conditioned on class labels or other information
- Concatenate condition to input and intermediate layers

**Advantages:**
- Controllable image generation
- Can generate specific classes
- Used in image-to-image translation

#### Pix2Pix (Image-to-Image Translation)
**Architecture:**
- Conditional GAN with U-Net generator
- PatchGAN discriminator (classifies image patches)
- L1 reconstruction loss + adversarial loss

**Formula:**
$$L = \lambda L_{L1}(G(x)) + L_{\text{GAN}}(G(x), y)$$

**Applications:**
- Style transfer
- Photo enhancement
- Architectural sketches to photos
- Thermal to visible image translation

#### CycleGAN (Unpaired Image Translation)
**Key Innovation:**
- Translates between two domains without paired examples
- Two generators: $G_1: X \to Y$, $G_2: Y \to X$
- Cycle consistency loss: $G_2(G_1(x)) \approx x$

**Loss Function:**
$$L = L_{\text{GAN}}(G_1, D_Y) + L_{\text{GAN}}(G_2, D_X) + \lambda L_{\text{cyc}}$$

**Applications:**
- Horse ↔ Zebra transformation
- Summer ↔ Winter image translation
- Photo style transfer

#### StyleGAN
**Revolutionary Features:**
- Style mixing in latent space
- Adaptive instance normalization (AdaIN)
- Progressive growing during training
- Extremely high-quality face generation

**Key Innovation - AdaIN:**
$$\text{AdaIN}(x, y) = \sigma(y) \left(\frac{x - \mu(x)}{\sigma(x)}\right) + \mu(y)$$

#### BigGAN
**Improvements:**
- Large batch sizes and learning rates
- Spectral normalization for stability
- Class conditioning through conditional batch norm
- State-of-the-art image quality on ImageNet

### Common GAN Challenges

1. **Mode Collapse**
   - Generator produces limited variety
   - Maps different inputs to similar outputs
   - Solution: Minibatch discrimination, unrolled GANs

2. **Training Instability**
   - Discriminator too strong or too weak
   - Gradient vanishing/explosion
   - Solutions: Spectral normalization, gradient penalty

3. **Vanishing Gradients**
   - When discriminator is too good, generator gradients vanish
   - Original loss: $\mathbb{E}[\log(1-D(G(z)))]$ → use $\mathbb{E}[-\log D(G(z))]$

### Stabilization Techniques

**Spectral Normalization:**
- Normalize weights by spectral radius
- Ensures Lipschitz continuity
- Improves discriminator training stability

**Wasserstein Distance:**
- Uses Wasserstein distance instead of Jensen-Shannon divergence
- Better gradient properties
- Formula: $W(p, q) = \inf_{\gamma} \mathbb{E}[|x - y|]$

**Gradient Penalty:**
- Penalizes gradients with respect to input
- Enforces Lipschitz constraint more directly

## 🔄 VAEs (Variational Autoencoders)

### Core Concept
VAEs learn to encode data into a latent distribution and decode back to data space with probabilistic framework.

**Key Idea:** $P(x) = \int P(x|z)P(z) dz$

### Architecture

**Encoder (Inference Network):**
- Maps input $x$ to latent distribution parameters
- Outputs mean $\mu$ and log-variance $\log\sigma^2$
- Uses reparameterization: $z = \mu + \sigma \odot \epsilon$, $\epsilon \sim N(0,1)$

**Decoder (Generative Network):**
- Maps latent code $z$ to data space
- Reconstructs input $\hat{x}$ from $z$
- Outputs parameters of data distribution

### ELBO Loss Function

**Variational Lower Bound:**
$$\log P(x) \geq \mathbb{E}_{q(z|x)}[\log P(x|z)] - KL(q(z|x)||P(z))$$

**Complete Loss:**
$$L = \underbrace{\mathbb{E}[\log P(x|z)]}_{\text{Reconstruction}} - \underbrace{\beta \cdot KL(q(z|x)||P(z))}_{\text{KL Divergence}}$$

Where:
- First term: Reconstruction accuracy
- Second term: Regularization toward prior $N(0,1)$
- $\beta$: Weight for KL term (0 < $\beta$ ≤ 1)

### Advantages
- Stable training compared to GANs
- Meaningful latent space with continuous interpolation
- Can compute log-likelihood
- Flexible framework

### Limitations
- Blurry reconstructions (pixel-level MSE loss)
- Posterior collapse (KL term becomes zero)
- Typically lower quality than GANs

### VAE Variants

#### $\beta$-VAE
**Concept:**
- Adjusts KL weight to improve disentanglement
- Higher $\beta$ → more disentangled factors

**Applications:**
- Face attribute control
- Object rotation learning

#### VQ-VAE (Vector Quantized VAE)
**Innovation:**
- Discrete latent codes instead of continuous
- Codebook of embedding vectors
- Prevents posterior collapse

**Advantages:**
- Better reconstruction quality
- Discrete codes useful for modeling
- Used in VQ-VAE-2 for high-resolution images

#### Ladder VAE
**Architecture:**
- Multiple levels of latent variables
- Skip connections between layers
- Hierarchical representation learning

## 🌊 Diffusion Models

### Core Concept
Diffusion models learn to denoise images by reversing a noising process. Generate images by starting with noise and iteratively denoising.

**Two Processes:**
1. **Forward Process**: Gradually add Gaussian noise
2. **Reverse Process**: Learn to remove noise

### Forward Process (Known)
$$q(x_t|x_{t-1}) = N(x_t; \sqrt{1-\beta_t}x_{t-1}, \beta_t I)$$

With variance schedule $\{\beta_t\}_{t=1}^T$:
$$q(x_t|x_0) = N(x_t; \sqrt{\bar{\alpha}_t}x_0, (1-\bar{\alpha}_t)I)$$

Where $\bar{\alpha}_t = \prod_{s=1}^t (1-\beta_s)$

### Reverse Process (Learned)
$$p_\theta(x_{t-1}|x_t) = N(x_{t-1}; \mu_\theta(x_t, t), \Sigma_\theta(x_t, t))$$

**Neural Network learns:**
- Mean prediction: $\mu_\theta$
- Variance prediction: $\Sigma_\theta$
- Or equivalently, predict noise $\epsilon_\theta$

### Training Objective
$$L = \mathbb{E}_{x_0, \epsilon, t}[\|\epsilon - \epsilon_\theta(x_t, t)\|^2]$$

**Simplified Loss:** Predict noise at each timestep

### Advantages
- Stable training (no adversarial dynamics)
- High-quality image generation
- Flexible conditioning mechanisms
- Theoretical foundation in score-based models

### Denoising Steps
1. Start with $x_T \sim N(0, I)$
2. For $t = T, T-1, ..., 1$:
   - Predict noise $\hat{\epsilon}_t = \epsilon_\theta(x_t, t)$
   - Update: $x_{t-1} = \frac{1}{\sqrt{\alpha_t}}(x_t - \frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\hat{\epsilon}_t) + \sigma_t z$

### DDPM (Denoising Diffusion Probabilistic Models)
**Key Contributions:**
- Proved equivalence to score-based models
- Demonstrated high-quality generation
- Efficient training procedure
- Strong theoretical foundation

**Architecture:**
- U-Net backbone with attention at appropriate scales
- Time conditioning via time embeddings
- Class or text conditioning possible

### Accelerated Sampling

**DDIM (Denoising Diffusion Implicit Models):**
- Deterministic variant of DDPM
- Skips timesteps during reverse process
- Speeds up generation 50x with minimal quality loss
- Formula: $x_{t-\Delta t} = \sqrt{\bar{\alpha}_{t-\Delta t}}x_0 + \sqrt{1-\bar{\alpha}_{t-\Delta t}}\epsilon_\theta(x_t, t)$

### Conditional Diffusion Models

**Classifier-Free Guidance:**
- Condition without explicit classifier
- Model learns both conditional and unconditional distributions
- During inference: blend predictions
$$\hat{\epsilon}_\theta(x_t, t, c) = \epsilon_\theta(x_t, t) + w(\epsilon_\theta(x_t, t, c) - \epsilon_\theta(x_t, t))$$

**Text Conditioning:**
- CLIP embeddings as conditioning signal
- Enables text-to-image generation (DALL-E, Stable Diffusion)

### Latent Diffusion Models
**Key Idea:**
- Diffusion in latent space (not pixel space)
- Faster generation and lower memory
- Encoder-Decoder learns latent representation

**Architecture:**
1. Encode image to latent codes using VAE encoder
2. Run diffusion in latent space
3. Decode using VAE decoder

**Used in:** Stable Diffusion, Imagen

## 🔄 Comparison: GANs vs VAEs vs Diffusion

| Aspect | GANs | VAEs | Diffusion |
|--------|------|------|-----------|
| **Training** | Adversarial | Single objective | Single objective |
| **Stability** | Unstable | Stable | Stable |
| **Quality** | Very High | Blurry | Very High |
| **Speed** | Fast inference | Fast | Slow (many steps) |
| **Likelihood** | No | Explicit | Explicit (approx) |
| **Interpolation** | Disentangled | Smooth | Smooth |
| **Mode Coverage** | Limited | Better | Excellent |
| **Condition. Control** | Good | Good | Excellent |

## 🏆 State-of-the-Art Models

### DALL-E 2
- Text-to-image generation
- Two-stage: text → CLIP embedding → image
- Diffusion model in latent space

### Stable Diffusion
- Text-to-image using latent diffusion
- Open-source and efficient
- Enables community applications

### Imagen
- Photorealistic text-to-image
- Cascaded diffusion models
- State-of-the-art quality

### Parti
- Autoregressive model for text-to-image
- Tokenizes images as sequences
- Competitive quality with diffusion

## 🎨 Applications

### Image-to-Image Translation
- Style transfer (CycleGAN, Pix2Pix)
- Domain adaptation
- Photo enhancement

### Super-Resolution
- Upscale low-resolution images
- Perceptual loss + adversarial training
- Real-ESRGAN for practical use

### Face Generation and Editing
- StyleGAN for high-quality faces
- Attribute editing in latent space
- Face swapping and morphing

### Data Augmentation
- Generate synthetic training data
- Balance imbalanced datasets
- Reduce overfitting

### Video Generation
- Extend to temporal dimension
- Conditional generation from keyframes
- Used in predictive models

### 3D Generation
- Novel view synthesis
- 3D object generation
- Nerf + diffusion combinations

## 💡 Training Strategies

### Evaluation Metrics

**Inception Score (IS):**
$$IS = \exp(\mathbb{E}_x KL(p(y|x)||p(y)))$$
- Higher is better
- Measures quality and diversity

**Fréchet Inception Distance (FID):**
$$FID = \|\mu_r - \mu_g\|^2 + Tr(\Sigma_r + \Sigma_g - 2(\Sigma_r\Sigma_g)^{1/2})$$
- Lower is better
- More robust than IS
- Gold standard for generation quality

**Precision and Recall:**
- Precision: Quality of generated images
- Recall: Diversity of generation

### Data Preparation
- Center and normalize images
- Data augmentation (flip, crop, rotate)
- Class balancing for conditional generation
- High-resolution training requires memory management

### Hardware Considerations
- Large batch sizes improve training
- Mixed precision (FP16) saves memory
- Multi-GPU training with distributed backend
- Gradient accumulation for effective batch size

## 🎓 Interview Questions

1. **Explain the GAN training objective**
   - Generator minimizes ability to distinguish
   - Discriminator maximizes classification accuracy
   - Equilibrium when discriminator can't tell difference

2. **What is mode collapse and how do you fix it?**
   - Generator produces limited variety
   - Solutions: minibatch discrimination, wasserstein distance, spectral normalization

3. **Compare reconstruction loss in VAEs vs GANs**
   - VAEs: Explicit pixel-level reconstruction term
   - GANs: Implicit through discriminator feedback

4. **How does reparameterization trick work in VAEs?**
   - Transforms sampling into differentiable operation
   - $z = \mu + \sigma \odot \epsilon$ allows backprop through sampling

5. **Explain diffusion model reverse process**
   - Iteratively remove noise in T steps
   - Network predicts noise to subtract
   - Condition on timestep and class/text

6. **Why are diffusion models more stable than GANs?**
   - Single training objective (MSE)
   - No adversarial dynamics
   - Gradients don't vanish easily

7. **What is classifier-free guidance?**
   - Condition on both conditional and unconditional predictions
   - Blend them to control generation strength

8. **Compare latent vs pixel-space diffusion**
   - Latent: Faster, memory efficient, used in Stable Diffusion
   - Pixel: Slower, higher quality, more compute

9. **How would you evaluate generated images?**
   - FID: Most reliable metric
   - Inception Score: Quick evaluation
   - Precision/Recall: Quality vs diversity
   - Human evaluation: Golden standard

10. **What's the advantage of progressive growing (StyleGAN)?**
    - Train high resolution gradually
    - Better convergence
    - Stable learning dynamics

## 🔗 Key Papers

1. **GAN** (2014): Generative Adversarial Networks
2. **DCGAN** (2015): Unsupervised Representation Learning with DCGANs
3. **Pix2Pix** (2016): Image-to-Image Translation with Conditional Adversarial Networks
4. **CycleGAN** (2017): Unpaired Image-to-Image Translation
5. **StyleGAN** (2018): A Style-Based Generator Architecture
6. **VAE** (2013): Auto-Encoding Variational Bayes
7. **VQ-VAE** (2017): Neural Discrete Representation Learning
8. **DDPM** (2020): Denoising Diffusion Probabilistic Models
9. **DDIM** (2021): Denoising Diffusion Implicit Models
10. **Stable Diffusion** (2022): High-Resolution Image Synthesis with Latent Diffusion
11. **DALL-E 2** (2022): Hierarchical Text-Conditional Image Generation

## 📚 Study Resources

### PyTorch Implementations
- torchvision models for backbones
- pytorch-gan library
- diffusers library for diffusion models

### TensorFlow/Keras
- TensorFlow GAN library
- Keras-GAN implementations
- Hugging Face diffusers

### Datasets
- CelebA: Face generation
- CIFAR-10: Baseline comparisons
- ImageNet: Large-scale training
- LAION: Text-image pairs

### Benchmarks
- Papers with Code (Image Generation leaderboard)
- Hugging Face Model Hub
- Civitai for community models

## ✅ Key Takeaways

1. **GANs** provide fast, high-quality generation but training is unstable
2. **VAEs** are stable but produce blurry results
3. **Diffusion models** balance quality and stability, now SOTA
4. **Latent space** enables meaningful interpolation and editing
5. **Conditioning** mechanisms (class, text) enable controllable generation
6. **FID score** is standard metric for generation quality
7. **Classifier-free guidance** is powerful for conditional generation
8. **Latent diffusion** enables practical, efficient generation
9. Choice of model depends on application: speed, quality, controllability
10. Recent trend: Shift from GANs → Diffusion models due to better quality and stability

---

[← Back to Computer Vision](./README.md)
