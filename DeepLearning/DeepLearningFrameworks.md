# Deep Learning Frameworks

## 📚 Overview

Deep learning frameworks are software libraries that provide pre-built functions, tools, and abstractions for building and training neural networks. They handle the complexity of implementing operations efficiently on various hardware (CPUs, GPUs, TPUs).

**Major Frameworks:**
- **TensorFlow**: Production-focused, comprehensive ecosystem
- **PyTorch**: Research-friendly, dynamic computation graphs
- **Keras**: High-level API (part of TensorFlow)
- **JAX**: Functional approach, automatic differentiation
- **MXNet, Caffe, Theano**: Older frameworks (less common)

**Key Responsibilities:**
- Automatic differentiation (backpropagation)
- Hardware acceleration (GPU/TPU support)
- Pre-built layers and models
- Optimization algorithms
- Data loading and preprocessing
- Model serving and deployment

## 🔥 PyTorch

### Overview

**Key Characteristics:**
- Dynamic computation graphs
- Pythonic and intuitive
- Research-friendly
- Growing production adoption
- Strong community

**Philosophy:**
- "Define-by-run": Build graph as code executes
- Flexible and debuggable
- Natural Python code flow

### Dynamic Computation Graphs

**Unlike static graphs:**
- Graph built at runtime
- Each iteration can have different structure
- Easier debugging (standard Python debugging)
- More flexible control flow

**Example:**
```python
# Dynamic: Different computation based on condition
if x > 0:
    y = x * 2
else:
    y = x / 2
```

Works naturally in PyTorch, harder in static frameworks

### Tensors

**Core Data Structure:**
```python
import torch

# Create tensors
x = torch.tensor([1, 2, 3])  # From list
y = torch.zeros(3, 4)         # Zeros
z = torch.randn(2, 3)         # Random normal

# Operations
result = x + y
result = torch.matmul(x, y)
```

**Properties:**
- **dtype**: Data type (float32, int64, etc.)
- **device**: CPU or GPU (cuda, cpu)
- **requires_grad**: Track gradients (for optimization)

**Moving to GPU:**
```python
x = x.to('cuda')
# or
x = x.cuda()
```

### Automatic Differentiation (Autograd)

**Core Feature:** Automatic gradient computation

**How It Works:**
1. Set `requires_grad=True` on input tensors
2. Do computations
3. Call `backward()` on output
4. Gradients computed automatically

**Example:**
```python
import torch

x = torch.tensor([2.0], requires_grad=True)
y = x ** 2
y.backward()
print(x.grad)  # dy/dx = 2x = 4
```

**Computational Graph:**
- Records operations as forward pass executes
- Builds dynamic graph
- Backward pass computes gradients via chain rule

**Zero Gradients:**
```python
optimizer.zero_grad()  # Reset gradients
# or
x.grad.zero_()
```

Important: Gradients accumulate, must zero before next update

### Layers and Modules

**torch.nn Module:**
Provides building blocks for neural networks

**Basic Layers:**
```python
import torch.nn as nn

# Linear layer
linear = nn.Linear(in_features=10, out_features=5)

# Convolutional layer
conv = nn.Conv2d(in_channels=3, out_channels=64, 
                 kernel_size=3, stride=1, padding=1)

# RNN layers
lstm = nn.LSTM(input_size=10, hidden_size=20, num_layers=2)
gru = nn.GRU(input_size=10, hidden_size=20)

# Batch normalization
bn = nn.BatchNorm2d(64)

# Dropout
dropout = nn.Dropout(p=0.5)

# Activation functions
relu = nn.ReLU()
sigmoid = nn.Sigmoid()
softmax = nn.Softmax(dim=1)
```

### Building Custom Models

**Subclass nn.Module:**
```python
class MyNet(nn.Module):
    def __init__(self):
        super(MyNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.fc = nn.Linear(64 * 32 * 32, 10)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = torch.relu(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

model = MyNet()
```

**Key Methods:**
- `__init__`: Initialize layers
- `forward`: Define computation
- `backward`: Automatic (not needed to define)

### Loss Functions

**Common Loss Functions:**
```python
import torch.nn as nn

# Classification
criterion = nn.CrossEntropyLoss()  # Softmax + NLLLoss
criterion = nn.BCELoss()            # Binary cross-entropy

# Regression
criterion = nn.MSELoss()            # Mean squared error
criterion = nn.L1Loss()             # Mean absolute error

# Distance-based
criterion = nn.CosineSimilarityLoss()
```

**Example Usage:**
```python
outputs = model(inputs)
loss = criterion(outputs, targets)
```

### Optimizers

**Creating Optimizers:**
```python
import torch.optim as optim

# SGD
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

# Adam (recommended)
optimizer = optim.Adam(model.parameters(), lr=0.001)

# RMSprop
optimizer = optim.RMSprop(model.parameters(), lr=0.01)

# AdamW (with weight decay)
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-5)
```

**Optimization Loop:**
```python
for epoch in range(num_epochs):
    for inputs, targets in data_loader:
        # Forward pass
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

### Learning Rate Scheduling

**Step-wise Decay:**
```python
scheduler = optim.lr_scheduler.StepLR(optimizer, 
                                      step_size=10, 
                                      gamma=0.1)

for epoch in range(num_epochs):
    train()
    scheduler.step()
```

**Cosine Annealing:**
```python
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, 
                                                 T_max=100)
```

**ReduceLROnPlateau:**
```python
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer,
                                                 mode='min',
                                                 factor=0.1,
                                                 patience=10)

val_loss = validate()
scheduler.step(val_loss)
```

### DataLoader

**Batch Processing:**
```python
from torch.utils.data import DataLoader, TensorDataset

# Create dataset
dataset = TensorDataset(X, y)

# Create data loader
train_loader = DataLoader(dataset, 
                         batch_size=32,
                         shuffle=True,
                         num_workers=4)

# Iterate through batches
for batch_X, batch_y in train_loader:
    outputs = model(batch_X)
    loss = criterion(outputs, batch_y)
```

**Custom Dataset:**
```python
from torch.utils.data import Dataset

class CustomDataset(Dataset):
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]
```

### Advantages

- ✓ Dynamic computation graphs (flexible)
- ✓ Pythonic and intuitive API
- ✓ Easy debugging (standard Python tools)
- ✓ Strong research community
- ✓ Good documentation
- ✓ Growing production adoption

### Disadvantages

- ✗ Historically slower production deployment
- ✗ Smaller ecosystem than TensorFlow (improving)
- ✗ Community (smaller than TF, but growing)

## 📊 TensorFlow

### Overview

**Key Characteristics:**
- Static computation graphs (v1) → Dynamic (v2+)
- Production-focused
- Comprehensive ecosystem
- Google backing
- Mature and proven

**Philosophy:**
- All operations form graphs
- Separate graph definition and execution (v1)
- Eager execution (v2+): More like PyTorch

### Versions

**TensorFlow 1.x:**
- Static graphs
- Separate session for execution
- Steeper learning curve
- Better for production

**TensorFlow 2.x (Current):**
- Eager execution by default
- Simpler API
- Keras integration
- More Pythonic

**Migration:** 1.x → 2.x recommended

### Eager Execution

**TensorFlow 2.x default:**
Operations execute immediately (like NumPy)

```python
import tensorflow as tf

x = tf.constant([1, 2, 3])
y = x + 1
print(y)  # Executes immediately, output shown
```

### Tensors and Operations

**Creating Tensors:**
```python
import tensorflow as tf

# Different creation methods
x = tf.constant([1, 2, 3])
y = tf.zeros([3, 4])
z = tf.ones((2, 3))
w = tf.random.normal([2, 3])

# Operations
result = x + y
result = tf.matmul(x, y)
```

**Automatic Differentiation:**
```python
x = tf.Variable([2.0])
with tf.GradientTape() as tape:
    y = x ** 2
grad = tape.gradient(y, x)
print(grad)  # 4.0
```

**GradientTape:**
- Records operations within context
- Allows computing gradients
- Similar to PyTorch's autograd

### Keras API

**High-level API** (now part of TensorFlow)

**Sequential Model:**
```python
from tensorflow import keras

model = keras.Sequential([
    keras.layers.Conv2d(64, kernel_size=3, activation='relu', 
                       input_shape=(32, 32, 3)),
    keras.layers.BatchNormalization(),
    keras.layers.MaxPooling2D(),
    keras.layers.Flatten(),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dropout(0.5),
    keras.layers.Dense(10, activation='softmax')
])
```

**Functional API (more flexible):**
```python
inputs = keras.Input(shape=(32, 32, 3))
x = keras.layers.Conv2d(64, kernel_size=3, activation='relu')(inputs)
x = keras.layers.BatchNormalization()(x)
x = keras.layers.Flatten()(x)
outputs = keras.layers.Dense(10, activation='softmax')(x)
model = keras.Model(inputs=inputs, outputs=outputs)
```

**Model Compilation:**
```python
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
```

**Training:**
```python
history = model.fit(
    x_train, y_train,
    batch_size=32,
    epochs=10,
    validation_split=0.2,
    callbacks=[
        keras.callbacks.EarlyStopping(monitor='val_loss', patience=3)
    ]
)
```

**Simple and Readable:**
- High-level abstraction
- Good for standard architectures
- Less flexible than custom models

### Custom Models with GradientTape

**Full Control:**
```python
class CustomModel(keras.Model):
    def __init__(self):
        super(CustomModel, self).__init__()
        self.conv = keras.layers.Conv2d(64, kernel_size=3)
        self.fc = keras.layers.Dense(10)
    
    def call(self, x):
        x = self.conv(x)
        x = keras.layers.Flatten()(x)
        x = self.fc(x)
        return x

model = CustomModel()

# Manual training loop
for x, y in train_dataset:
    with tf.GradientTape() as tape:
        logits = model(x)
        loss = keras.losses.categorical_crossentropy(y, logits)
    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
```

### Advantages

- ✓ Production-ready
- ✓ Comprehensive ecosystem (TFLite, TFServing, etc.)
- ✓ Great documentation
- ✓ Keras simplicity + TensorFlow power
- ✓ Distributed training support
- ✓ TPU support (Google's hardware)
- ✓ Model deployment tools

### Disadvantages

- ✗ Steeper learning curve (v1)
- ✗ More verbose than PyTorch
- ✗ Eager execution slower (some cases)

## ⚖️ Keras

### Standalone vs Integrated

**Keras:**
- Originally: Independent high-level API
- Now: Part of TensorFlow (keras)
- Also available as separate package (multi-backend)

**Modern Usage:**
- `tensorflow.keras` (TensorFlow backend)
- `keras` (multi-backend: JAX, PyTorch, TensorFlow)

### Key Features

**1. Simplicity:**
Simple API for standard models

**2. Modularity:**
Components easily composed

**3. Extensibility:**
Can customize when needed

### Pre-trained Models

**Transfer Learning:**
```python
from tensorflow.keras.applications import ResNet50, ImageNet

# Load pre-trained model
base_model = ResNet50(weights='imagenet', 
                     include_top=False)

# Freeze early layers
base_model.trainable = False

# Add custom head
model = keras.Sequential([
    base_model,
    keras.layers.GlobalAveragePooling2D(),
    keras.layers.Dense(256, activation='relu'),
    keras.layers.Dropout(0.5),
    keras.layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam', 
             loss='categorical_crossentropy',
             metrics=['accuracy'])
```

**Available Models:**
- CNN: ResNet, VGG, Inception, MobileNet, EfficientNet, DenseNet
- Transfer learning-ready
- Pre-trained on ImageNet

### Callbacks

**Early Stopping:**
```python
callback = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

model.fit(..., callbacks=[callback])
```

**Learning Rate Scheduling:**
```python
def scheduler(epoch, lr):
    if epoch < 10:
        return lr
    else:
        return lr * 0.1

callback = keras.callbacks.LearningRateScheduler(scheduler)
```

**Model Checkpoint:**
```python
callback = keras.callbacks.ModelCheckpoint(
    'best_model.h5',
    monitor='val_accuracy',
    save_best_only=True
)
```

## 🔄 Comparison: PyTorch vs TensorFlow

| Aspect | PyTorch | TensorFlow |
|--------|---------|-----------|
| **Ease of Use** | Easier (Pythonic) | Moderate |
| **Learning Curve** | Gentle | Steeper |
| **Debugging** | Easier (Python tools) | Harder (v1) |
| **Dynamic Graphs** | Native (dynamic) | Native (v2+) |
| **Performance** | Excellent | Excellent |
| **Production** | Improving | Mature |
| **Deployment** | TorchServe | TFServing |
| **Ecosystem** | Growing | Comprehensive |
| **Research** | Dominant | Common |
| **Industry** | Growing | Established |
| **Community** | Large | Large |
| **TPU** | Partial | Native |
| **Distributed** | PyTorch Lightning | Built-in |

**Choice Depends On:**
- **Research**: PyTorch (but both acceptable)
- **Production**: TensorFlow (but PyTorch improving)
- **Learning**: PyTorch (easier)
- **Simplicity**: Keras (TensorFlow)
- **Flexibility**: PyTorch (pure flexibility)

## 🛠️ Other Frameworks

### JAX

**Functional Approach:**
- NumPy-like API
- Automatic differentiation (grad)
- JIT compilation (jit)
- Vectorization (vmap)

**Philosophy:** Functional programming style

**Use Cases:**
- Research requiring custom operations
- Scientific computing
- Reinforcement learning

### Hugging Face Transformers

**Built on:** PyTorch/TensorFlow

**Specialization:** NLP and Vision models

**Features:**
- Pre-trained models
- Easy fine-tuning
- Multi-framework support
- Large community

**Usage:**
```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=2
)
```

### Lightning (PyTorch Lightning)

**Abstraction over PyTorch:**
- Simplifies training loops
- Automatic multi-GPU support
- Automatic mixed precision
- Logging and checkpointing

**Philosophy:** Framework without the boilerplate

## 📦 Installation and Setup

### PyTorch

```bash
# CPU
pip install torch torchvision torchaudio

# GPU (CUDA)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Conda
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
```

### TensorFlow

```bash
# CPU
pip install tensorflow

# GPU
pip install tensorflow[and-cuda]

# Or specific GPU support
pip install tensorflow tf-cuda
```

### Keras (Standalone)

```bash
pip install keras
```

## 🎓 Interview Questions

1. **Compare PyTorch and TensorFlow**
   - PyTorch: Dynamic graphs, research-friendly, easier
   - TensorFlow: Production-ready, comprehensive, static (v1)
   - Choice depends on use case

2. **Explain PyTorch's autograd**
   - Automatic differentiation system
   - Records operations in computational graph
   - Backward pass computes gradients via chain rule
   - Automatic gradient computation

3. **What is a computational graph?**
   - Nodes: Operations
   - Edges: Data flow (tensors)
   - Forward pass: Execute operations
   - Backward pass: Compute gradients

4. **Difference between torch.nn and torch.nn.functional**
   - nn: Stateful modules (parameters stored)
   - functional: Stateless functions
   - nn.Linear has weight matrix, F.linear doesn't
   - Use nn for trainable layers, F for operations

5. **How do you implement custom layers?**
   - Subclass nn.Module (PyTorch) or Layer (Keras)
   - Define parameters in __init__
   - Implement forward/call method
   - Automatic differentiation handles backward

6. **Explain gradient accumulation**
   - Gradients add up (don't reset)
   - Use optimizer.zero_grad() to reset
   - Or x.grad.zero_() for specific tensor
   - Important before backward() call

7. **What is mixed precision training?**
   - Use float16 for forward pass (faster, less memory)
   - Use float32 for loss computation (stability)
   - Automatic casting with autocast()
   - Gradient scaling to prevent underflow

8. **How do you do distributed training?**
   - DataParallel: Multiple GPUs on single machine
   - DistributedDataParallel: Multiple machines
   - PyTorch Lightning: Automatic setup
   - Set up distributed backend (NCCL, GLOO)

9. **Explain tf.GradientTape**
   - Records operations within context
   - Computes gradients with tape.gradient()
   - Similar to PyTorch's autograd
   - Allows manual control of gradient computation

10. **When to use Keras vs custom models?**
    - Keras: Simple architectures, quick prototyping
    - Custom: Special logic, complex data flow
    - Keras sufficient for most cases
    - Use custom when needed flexibility

## 🔗 Key Resources

### Official Documentation
- PyTorch: pytorch.org/docs
- TensorFlow: tensorflow.org
- Keras: keras.io
- JAX: jax.readthedocs.io

### Learning Resources
- PyTorch Tutorials: Official tutorials
- TensorFlow Tutorials: Official guides
- Fast.ai: High-level fast learning
- Stanford CS231N: Deep learning course

### Community
- PyTorch Forum
- TensorFlow Forum
- GitHub discussions
- Stack Overflow

## ✅ Key Takeaways

1. **PyTorch**: Dynamic, research-friendly, easier debugging
2. **TensorFlow**: Production-ready, comprehensive ecosystem
3. **Keras**: Simple high-level API (part of TensorFlow)
4. **Autograd/GradientTape**: Automatic differentiation
5. **Computational Graphs**: Record operations for backprop
6. **Modules/Layers**: Reusable building blocks
7. **DataLoader**: Efficient batch processing
8. **Optimizers**: Update parameters based on gradients
9. **Callbacks**: Monitoring and control during training
10. **Transfer Learning**: Leverage pre-trained models
11. **Distributed Training**: Scale to multiple devices
12. **Choice Framework**: Depends on use case (research vs production)

---

[← Back to Deep Learning](./README.md)
