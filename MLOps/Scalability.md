# Scalability

## 📚 Overview

**Scalability** = Ability of ML systems to handle increasing data, users, or compute requirements.

### The Scaling Challenge

**Small Scale (Research):**
```python
# Single machine, small dataset
data = load_data('1GB_dataset.csv')  # Fits in memory
model = train_model(data)  # Minutes
predictions = model.predict(test_data)  # Seconds
```

**Large Scale (Production):**
```
Data: 100GB+
├─ Doesn't fit in one machine's memory
├─ Requires distributed storage
└─ Must process in parallel

Training:
├─ Single GPU exhausted (needs 8-16 GPUs)
├─ Weeks to complete on single machine
├─ Need distributed training
└─ Synchronization overhead

Serving:
├─ 1000s requests/second
├─ Single server can't handle
├─ Need horizontal scaling
└─ Load balancing, caching
```

### Scaling Dimensions

```
Data Scale:
├─ GB (laptop)
├─ TB (single server)
├─ PB (distributed)
└─ EB (cloud scale)

Model Scale:
├─ Millions parameters (LSTM)
├─ Billions parameters (BERT)
└─ Trillions parameters (GPT-3)

Traffic Scale:
├─ 10s requests/sec (batch)
├─ 100s requests/sec (moderate)
├─ 1000s requests/sec (peak)
└─ 100,000s requests/sec (global)
```

---

## 📊 Distributed Training

**Problem:** Single GPU can't handle large models or datasets.

**Solution:** Distribute training across multiple GPUs/TPUs/machines.

### Data Parallelism

**Different data on different GPUs, same model:**

```
         Model (shared)
    /         |         \
GPU 1       GPU 2       GPU 3
  ↓           ↓           ↓
Data         Data         Data
batch 1      batch 2      batch 3
  ↓           ↓           ↓
Gradient    Gradient    Gradient
  └───────────┬───────────┘
        Synchronize
              ↓
        Update Model
```

**Algorithm (Synchronous):**
```
For each epoch:
  1. Divide batch across 3 GPUs
  2. Each GPU: Forward pass on its data
  3. Each GPU: Backward pass, compute gradients
  4. All GPUs: Wait (synchronization)
  5. Average gradients across GPUs
  6. All GPUs: Update model with average gradient
```

**Implementation (PyTorch):**

```python
import torch
import torch.nn as nn
from torch.nn import DataParallel
from torch.utils.data import DataLoader

# Single GPU code
model = MyModel()
optimizer = torch.optim.Adam(model.parameters())

# Distribute across GPUs
if torch.cuda.device_count() > 1:
    model = DataParallel(model)  # Wraps model for multi-GPU

model = model.to('cuda')

# Training loop (same as single GPU)
for epoch in range(num_epochs):
    for batch in train_loader:
        batch = batch.to('cuda')
        
        # Forward pass
        outputs = model(batch)
        loss = loss_fn(outputs, labels)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()  # DataParallel handles synchronization

# Speedup: 3x GPUs → ~2.8x faster (some overhead)
```

**Pros & Cons:**

| Aspect | Pros | Cons |
|--------|------|------|
| Simple | ✓ Easy to implement | - |
| Scalable | ✓ Works with many GPUs | - |
| Overhead | - | ✗ Communication overhead |
| Best for | ✓ Large data | ✗ Fits in single GPU memory |

### Model Parallelism

**Different model parts on different GPUs:**

```
Input
  ↓
Layer 1,2 (GPU 1)
  ↓
Layer 3,4 (GPU 2)
  ↓
Layer 5,6 (GPU 3)
  ↓
Output
```

**When to use:**
- Model too large for single GPU (BERT, GPT)
- Each layer >> GPU memory

**Implementation:**

```python
class ModelParallel(nn.Module):
    def __init__(self):
        super().__init__()
        
        # First layers on GPU 0
        self.layer1_2 = nn.Sequential(
            MyLayer(in_size=1024, out_size=512),
            MyLayer(in_size=512, out_size=256)
        ).to('cuda:0')
        
        # Middle layers on GPU 1
        self.layer3_4 = nn.Sequential(
            MyLayer(in_size=256, out_size=128),
            MyLayer(in_size=128, out_size=64)
        ).to('cuda:1')
        
        # Last layers on GPU 2
        self.layer5_6 = nn.Sequential(
            MyLayer(in_size=64, out_size=32),
            MyLayer(in_size=32, out_size=10)
        ).to('cuda:2')
    
    def forward(self, x):
        x = x.to('cuda:0')
        x = self.layer1_2(x)
        
        x = x.to('cuda:1')
        x = self.layer3_4(x)
        
        x = x.to('cuda:2')
        x = self.layer5_6(x)
        
        return x

# Training (same as before)
model = ModelParallel()
```

**Challenges:**
- GPUs idle while waiting for data
- Communication overhead (move between GPUs)
- Debugging harder

### Distributed Data Parallelism (DDP)

**Multi-machine data parallelism:**

```
Machine 1          Machine 2          Machine 3
  GPU 1              GPU 2              GPU 3
    ↓                  ↓                  ↓
Data batch        Data batch        Data batch
    ↓                  ↓                  ↓
Train              Train              Train
    ↓                  ↓                  ↓
Gradient          Gradient          Gradient
    └──────────────────┬──────────────────┘
                 All-Reduce
                      ↓
              Update Model (All)
```

**Implementation (PyTorch DDP):**

```python
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

def train_ddp(rank, world_size):
    # Setup distributed environment
    dist.init_process_group(
        backend='nccl',  # NVIDIA GPU backend
        init_method='env://',
        rank=rank,
        world_size=world_size
    )
    
    # Move model to GPU
    torch.cuda.set_device(rank)
    model = MyModel().to(rank)
    
    # Wrap with DDP
    model = DDP(model, device_ids=[rank])
    
    # Distributed sampler (each process gets different data)
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True
    )
    
    loader = DataLoader(dataset, sampler=sampler)
    optimizer = torch.optim.Adam(model.parameters())
    
    # Training loop
    for epoch in range(num_epochs):
        sampler.set_epoch(epoch)  # Shuffle
        
        for batch in loader:
            batch = batch.to(rank)
            
            outputs = model(batch)
            loss = loss_fn(outputs, labels)
            
            optimizer.zero_grad()
            loss.backward()  # DDP synchronizes gradients
            optimizer.step()
    
    dist.destroy_process_group()

# Launch on multiple machines
# torchrun --nproc_per_node=2 --nnodes=3 train.py
```

**Launch command:**
```bash
# Local: 4 GPUs, 1 machine
torchrun --nproc_per_node=4 train.py

# Distributed: 2 GPUs per machine, 3 machines
torchrun --nproc_per_node=2 --nnodes=3 \
    --node_rank=$NODE_RANK \
    --master_addr=master_ip \
    --master_port=29500 \
    train.py
```

**Benefits:**
- ✓ Horizontal scaling (add machines)
- ✓ Fault tolerance (restart failed machine)
- ✓ Efficient (minimal synchronization overhead)

### Gradient Compression & Optimization

**Communication bottleneck in distributed training.**

**Problem:**
```
Gradient size: 1GB
Number of machines: 10
Communication per step: 10GB
Steps per epoch: 1000
Total communication: 10TB/epoch!
```

**Solutions:**

**1. Gradient Compression (Reduce size):**

```python
# Top-K sparsification: Only send top 1% gradients
def compress_gradients(gradients, k=0.01):
    # Flatten
    flat_grads = torch.cat([g.flatten() for g in gradients])
    
    # Keep only top k%
    threshold = torch.quantile(torch.abs(flat_grads), 1 - k)
    mask = torch.abs(flat_grads) >= threshold
    
    # Send only non-zero
    compressed = flat_grads[mask]
    indices = torch.where(mask)[0]
    
    return compressed, indices

# Sends 1% of gradients → 100x faster!
# Accuracy loss: < 0.5% (empirically)
```

**2. Gradient Accumulation (Reduce frequency):**

```python
# Update model every N steps (not every step)
for i, batch in enumerate(loader):
    loss = model(batch)
    loss.backward()
    
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()  # Update every N steps
        optimizer.zero_grad()

# Fewer synchronizations → Faster training
```

**3. Mixed Precision Training:**

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for batch in loader:
    # Forward pass in FP16
    with autocast():
        outputs = model(batch)
        loss = loss_fn(outputs, labels)
    
    # Backward pass
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()

# FP16 → 2x faster, 2x less memory, same accuracy
```

---

## 🚀 Distributed Serving

**Serve predictions to thousands of users.**

### Horizontal Scaling

**Add more server replicas:**

```
Load Balancer
     │
  ┌──┼──┬─────┐
  ↓  ↓  ↓     ↓
Pod Pod Pod ... Pod
 1   2   3      N

Each pod runs model, can handle ~100 req/sec
10 pods → 1000 req/sec
```

**Kubernetes Auto-scaling:**

```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: model-hpa

spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: recommendation-model
  
  minReplicas: 2
  maxReplicas: 20
  
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70  # Scale up if CPU > 70%
  
  - type: Resource
    resource:
      name: memory
      target:
        type: Utilization
        averageUtilization: 80  # Scale up if memory > 80%
  
  behavior:
    scaleDown:
      stabilizationWindowSeconds: 300
      policies:
      - type: Percent
        value: 50  # Scale down by 50% max
        periodSeconds: 60
    scaleUp:
      stabilizationWindowSeconds: 0
      policies:
      - type: Percent
        value: 100  # Scale up by 100% (double)
        periodSeconds: 15
      - type: Pods
        value: 2  # Add 2 pods
        periodSeconds: 60
      selectPolicy: Max  # Use whichever scales up faster
```

**Behavior:**
```
Time: 0:00     Traffic: 100 req/sec
               Pods: 2 (100 req/sec capacity)
               CPU: 50%

Time: 0:05     Traffic: 500 req/sec
               Pods: 2 (can't handle, queuing)
               CPU: 95% (threshold exceeded!)
               Action: Scale up to 4 pods
               
Time: 0:20     Pods: 4
               CPU: 60%
               
Time: 0:30     Traffic: 1000 req/sec
               Pods: 4 (can't handle)
               CPU: 95%
               Action: Scale up to 8 pods

Time: 1:00     Pods: 8
               CPU: 65%
               
Time: 2:00     Traffic: 100 req/sec (dropped)
               Pods: 8 (over-provisioned)
               CPU: 25%
               Action: Scale down to 4 pods

Time: 2:30     Pods: 4
               CPU: 50% (stable)
```

### Batch Serving at Scale

**Process millions of predictions offline:**

```
Raw Data (1B users)
    ↓
Partition into shards (100 shards × 10M users)
    ├─ Shard 1 → Worker 1
    ├─ Shard 2 → Worker 2
    ├─ Shard 3 → Worker 3
    └─ ...
    ↓ (Parallel processing)
Predictions (1B predictions)
    ↓
Store in database
```

**Spark implementation:**

```python
from pyspark.sql import SparkSession
import pyspark.ml as ml

spark = SparkSession.builder.appName('batch_predict').getOrCreate()

# Load data (massive, distributed)
df = spark.read.parquet('s3://data/users')  # 1B records

# Load model
model = ml.PipelineModel.load('s3://models/v2.3')

# Predict in parallel (automatically distributed)
predictions = model.transform(df)

# Write results
predictions.write.mode('overwrite').parquet('s3://predictions/2024-01-15')

# Spark handles:
# - Partitioning data
# - Distributed processing
# - Fault tolerance
# - Scheduling
```

**Performance:**
```
Single machine: 1M records → 10 minutes
Spark on 10 machines: 1B records → 10 minutes
(1000x speedup!)
```

### Online Feature Computation

**Compute features in real-time for serving:**

```python
@app.post('/predict')
def predict(user_id: int):
    # Get user data
    user = db.get_user(user_id)
    
    # Compute features (should be fast)
    features = {
        'days_since_signup': (datetime.now() - user.signup_date).days,
        'avg_purchase': compute_avg_purchase(user_id),
        'num_recent_clicks': count_recent_clicks(user_id)
    }
    
    # Problem: Computing avg_purchase requires DB query
    # Latency: 100ms → p99 latency becomes unacceptable
    
    # Solution 1: Pre-compute and cache features
    # Solution 2: Use feature store (Feast)
    # Solution 3: Stream features in real-time
```

**Feature Store for Serving:**

```python
from feast import FeatureStore

fs = FeatureStore(repo_path='.')

@app.post('/predict')
def predict(user_id: int):
    start = time.time()
    
    # Get features from store (milliseconds)
    features = fs.get_online_features(
        features=[
            'user_features:days_since_signup',
            'user_features:avg_purchase',
            'user_features:num_recent_clicks'
        ],
        entity_rows=[{'user_id': user_id}]
    )
    
    # Predict
    prediction = model.predict(features)
    
    latency = (time.time() - start) * 1000
    print(f'Latency: {latency}ms')  # < 10ms!
    
    return {'prediction': prediction}
```

---

## 💻 Large Model Serving

**Serve models that don't fit on single GPU.**

### Techniques

**1. Model Quantization (Reduce size):**

```python
from torch.quantization import quantize_dynamic

# Original model: 1GB (float32)
model = load_model()

# Quantize to int8
quantized = quantize_dynamic(
    model,
    {torch.nn.Linear},
    dtype=torch.qint8
)

# Quantized model: 250MB (8x smaller!)
# Inference: 2-4x faster
# Accuracy: 99% of original (0.5% loss)
```

**2. Knowledge Distillation (Smaller model):**

```python
# Teacher model: BERT-large (300M params)
teacher = load_teacher_model()

# Student model: BERT-small (100M params)
student = load_student_model()

# Train student to mimic teacher
for batch in loader:
    teacher_logits = teacher(batch)
    student_logits = student(batch)
    
    # KL divergence loss
    loss = torch.nn.functional.kl_div(
        torch.log_softmax(student_logits),
        torch.softmax(teacher_logits)
    )
    
    loss.backward()
    optimizer.step()

# Result: Student 70% size, 95% accuracy of teacher
```

**3. Model Sharding (Distribute inference):**

```
Input: "What is machine learning?"
  ↓
Tokenizer (CPU) → tokens
  ↓
Layer 1 (GPU 0)
  ↓
Layer 2 (GPU 1)
  ↓
Layer 3 (GPU 2)
  ↓
Output probabilities
```

**4. Tensor Parallelism:**

```python
# Shard large weight matrices across GPUs

# Original layer: [4096 × 4096] matrix on one GPU
# Sharded: [4096 × 2048] on GPU 0, [4096 × 2048] on GPU 1

# Forward pass involves all-gather between GPUs
# More communication, but fits!
```

---

## 📈 Performance Optimization

### Bottleneck Analysis

**Where is time spent?**

```
Request arrives
  ↓ (1ms)
Load features from database
  ↓ (45ms)
Preprocess features
  ↓ (2ms)
Model inference
  ↓ (15ms)
Format response
  ↓ (2ms)
Total: 65ms

Bottleneck: Database query (45ms / 65ms = 69%)
Action: Add caching or feature store
```

### Profiling

```python
import cProfile
import pstats

profiler = cProfile.Profile()
profiler.enable()

# Run prediction many times
for _ in range(1000):
    predict(user_id=123)

profiler.disable()
stats = pstats.Stats(profiler)
stats.sort_stats('cumulative')
stats.print_stats(20)  # Top 20 functions

# Output:
#   cumtime   function
#   45.2ms    load_features_from_db  ← BOTTLENECK
#   15.3ms    model.predict
#    2.1ms    preprocess
#    2.0ms    format_response
```

### Optimization Strategies

**1. Caching:**

```python
import redis

cache = redis.Redis()

@app.post('/predict')
def predict(user_id):
    # Check cache
    cached = cache.get(f'pred:{user_id}')
    if cached:
        return json.loads(cached)  # Cache hit: < 1ms
    
    # Compute
    features = compute_features(user_id)
    prediction = model.predict(features)
    
    # Cache result (1 hour)
    cache.setex(
        f'pred:{user_id}',
        3600,
        json.dumps(prediction)
    )
    
    return prediction
```

**2. Batching:**

```python
# Instead of predicting one by one
predictions = []
for user_id in user_ids:
    pred = model.predict(get_features(user_id))  # Slow
    predictions.append(pred)

# Batch predictions
features = [get_features(uid) for uid in user_ids]
predictions = model.predict_batch(features)  # Fast!

# Batching utilizes GPUs better
# Batch size 1: 100 req/sec
# Batch size 32: 3000 req/sec (30x faster!)
```

**3. Async/Concurrency:**

```python
import asyncio
from concurrent.futures import ThreadPoolExecutor

executor = ThreadPoolExecutor(max_workers=10)

@app.post('/predict')
async def predict(user_id):
    # Don't block on I/O
    features = await asyncio.get_event_loop().run_in_executor(
        executor,
        compute_features,
        user_id
    )
    
    prediction = model.predict(features)
    return prediction

# Handles concurrent requests efficiently
# Without async: 1 thread per request → OS limits
# With async: Many requests per thread
```

---

## 💡 Interview Questions

### Conceptual Questions

**1. What is the difference between data parallelism and model parallelism?**

*Good Answer:*
"Both distribute training, but in different ways:

**Data Parallelism:**
- Different data on different GPUs
- Same model replica on each GPU
- Gradients averaged across GPUs

Architecture:
```
GPU 1: Model copy + Batch 1
GPU 2: Model copy + Batch 2
GPU 3: Model copy + Batch 3
   ↓ Compute gradients
   ↓ Average gradients
   ↓ Update all models
```

When to use:
- Large dataset (TB+)
- Model fits in GPU memory
- Many GPUs available
- Easy to scale (add GPU → 2x speedup)

Speedup: Near-linear (8 GPUs → ~7.5x faster)

Example:
- ResNet-50 (100M params) training on ImageNet (1.2M images)
- Fits on single GPU
- Data parallelism across 8 GPUs → 8x faster training

**Model Parallelism:**
- Different model layers on different GPUs
- Same data passes through layers sequentially

Architecture:
```
Input
  ↓
Layers 1-10 (GPU 1)
  ↓
Layers 11-20 (GPU 2)
  ↓
Layers 21-30 (GPU 3)
  ↓
Output
```

When to use:
- Huge model (doesn't fit on single GPU)
- Dataset not bottleneck
- Need to train large models
- Few GPUs available

Speedup: Less than data parallel (GPUs idle waiting)

Example:
- GPT-3 (175B params)
- Doesn't fit on any single GPU
- Must use model parallelism
- Sequential processing → lower throughput

**Comparison:**

| Aspect | Data Parallel | Model Parallel |
|--------|---|---|
| GPU utilization | High | Lower (pipeline stalls) |
| Scalability | Linear | Sublinear |
| Implementation | Simple | Complex |
| Best for | Large data | Large models |
| Communication | Medium | High |

**Hybrid Approach (Pipeline Parallel):**

```
Stage 1 (GPU 1):
  Layers 1-5
    ↓ (micro-batch 1)
  Layers 1-5
    ↓ (micro-batch 2)
  (GPU 1 busy with different batches)

Stage 2 (GPU 2):
  Layers 6-10
    ↓ (micro-batch 1 from GPU 1)
  Layers 6-10
    ↓ (micro-batch 2 from GPU 1)
```

Benefits: Both model and data parallelism
Used for: GPT-3, BERT training at scale"

**2. How would you scale batch prediction for 1 billion users?**

*Good Answer:*
"Batch prediction for 1 billion users at scale:

Challenges:
- Data: 1B records > single machine memory
- Time: Single machine would take days
- Cost: Must be efficient

Solution: Distributed batch processing with Spark

Architecture:
```
User Data (1B records in S3)
    ↓
Spark Driver (orchestrates)
    ├─ Partition 1: 10M users → Worker 1
    ├─ Partition 2: 10M users → Worker 2
    ├─ ...
    └─ Partition 100: 10M users → Worker 100
    ↓ (Parallel inference)
Predictions (1B predictions)
    ↓
Store in S3
```

Code:
```python
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, struct, pandas_udf
import pandas as pd

spark = SparkSession.builder \
    .config('spark.executor.memory', '8g') \
    .config('spark.executor.cores', 4) \
    .config('spark.sql.adaptive.enabled', 'true') \
    .getOrCreate()

# Load data (1B records)
df = spark.read.parquet('s3://users/data')

# Pandas UDF for efficient batch prediction
@pandas_udf('double')
def batch_predict(iterator):
    import joblib
    model = joblib.load('model.pkl')
    
    for features_df in iterator:
        predictions = model.predict(features_df)
        yield pd.Series(predictions)

# Apply prediction (distributed)
predictions = df.select(
    col('user_id'),
    batch_predict(struct(features)).alias('prediction')
)

# Write results
predictions.write.mode('overwrite').parquet('s3://predictions/2024-01-15')

# Performance:
# - 100 workers × 4 cores = 400 cores
# - Process 1B / 400 = 2.5M per core
# - Each core: 100k predictions/sec
# - Total: 40M predictions/sec
# - Time: 1B / 40M = 25 seconds

# Plus I/O: 10 min total
```

Optimization:
1. Batch size: 1000-5000 records per batch
2. Partition size: 10M-100M records per partition
3. Workers: 50-200 depending on cluster
4. Cache model in executor memory
5. Use columnar format (Parquet)
6. Pre-compute features

Cost consideration:
- 100 machines × $1/hour = $100/hour
- 10 minutes = 0.17 hours = $17
- 1B predictions = $0.000017 per prediction
- Must be < $0.0001 per prediction (business viable)"

**3. How do you handle model serving at 10,000 requests per second?**

*Good Answer:*
"Serving 10,000 req/sec requires multiple strategies:

Baseline capacity:
```
Single server:
- Model inference: 20ms
- Feature lookup: 10ms
- Total latency: 30ms
- Throughput: 1 / 0.03 = 33 req/sec

Needed: 10,000 / 33 = 303 servers
```

More efficient approach:

1. **Reduce Latency:**

```python
# Original: 30ms
├─ Feature lookup: 10ms (DB query) ← Bottleneck
├─ Model inference: 20ms
└─ I/O, formatting: 0ms

Optimization: Cache features (1ms)
├─ Feature lookup: 1ms (cache hit)
├─ Model inference: 20ms
└─ I/O, formatting: 1ms
Total: 22ms

Throughput: 1 / 0.022 = 45 req/sec per server
Servers needed: 10,000 / 45 = 222 servers
```

2. **Increase Batch Size:**

```
Sequential inference:
- Request 1: model.predict([features_1])
- Request 2: model.predict([features_2])
- GPU utilization: 20%

Batch inference:
- Collect requests for 100ms
- Request 1-3: model.predict([features_1, features_2, features_3])
- GPU utilization: 95%
- Throughput per server: 300 req/sec

Servers needed: 10,000 / 300 = 34 servers
```

3. **Horizontal Scaling:**

```yaml
Deployment:
├─ 34 servers (base)
├─ Auto-scale: 20-50 servers
├─ Load balancer distributes traffic
└─ Each handles 200-500 req/sec
```

4. **Model Optimization:**

```python
# Quantization: 20ms → 10ms inference
# Distillation: Smaller model 20ms → 8ms
# Optimized runtime: 20ms → 15ms (ONNX)

# Combined: 30ms → 10ms total latency
# Throughput: 100 req/sec per server
# Servers needed: 100 servers
```

5. **Caching (80% hit rate):**

```
Request comes in
  ├─ Check cache (1ms)
  ├─ Cache hit (80%): Return immediately
  └─ Cache miss (20%): Compute (22ms average)

Effective latency:
= 0.8 × 1 + 0.2 × 22 = 0.8 + 4.4 = 5.2ms

Throughput: 1 / 0.0052 = 192 req/sec per server
Servers needed: 10,000 / 192 = 52 servers
```

**Complete Architecture:**

```
10,000 req/sec
        ↓
   Load Balancer (nginx)
        ↓
┌───────┬────────┬────────┬─────┐
↓       ↓        ↓        ↓     ↓
Pod 1   Pod 2    Pod 3  ... Pod 50-70
(200 req/sec each)

Each pod:
├─ Model (quantized, 200MB)
├─ Feature cache (Redis, 1M entries)
├─ Inference: 10ms (optimized)
├─ Cache: 1ms
└─ Network: 1ms

Monitoring:
├─ Auto-scale if latency p99 > 50ms
├─ Auto-scale if CPU > 80%
├─ Auto-scale if memory > 85%
└─ Scale down if CPU < 30%

Cost:
- 60 servers × $0.50/hour = $30/hour
- 10,000 req/sec × 86400 sec/day = 864M req/day
- Cost per 1M requests: $30 × 24 / 864 = $0.83
```"

### Implementation Questions

**4. Implement distributed training with PyTorch DDP.**

*Good Answer:*
```python
# train_ddp.py

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
import torch.optim as optim

def setup_ddp():
    """Initialize distributed training"""
    dist.init_process_group(
        backend='nccl',  # NVIDIA GPU backend
        init_method='env://',  # From environment variables
    )
    torch.cuda.set_device(dist.get_rank())

def cleanup_ddp():
    """Clean up distributed training"""
    dist.destroy_process_group()

def train(rank, world_size):
    """Training function for one process"""
    
    # Setup
    setup_ddp()
    
    # Model
    model = MyModel()
    model = model.to(rank)
    model = DDP(model, device_ids=[rank])
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Data
    train_dataset = MyDataset()
    
    # Distributed sampler ensures each process gets different data
    sampler = DistributedSampler(
        train_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=42
    )
    
    loader = DataLoader(
        train_dataset,
        batch_size=32,
        sampler=sampler,
        num_workers=4
    )
    
    # Training loop
    num_epochs = 10
    
    for epoch in range(num_epochs):
        # Reset shuffle
        sampler.set_epoch(epoch)
        
        for batch_idx, (data, labels) in enumerate(loader):
            data = data.to(rank)
            labels = labels.to(rank)
            
            # Forward
            outputs = model(data)
            loss = nn.CrossEntropyLoss()(outputs, labels)
            
            # Backward (DDP handles synchronization)
            optimizer.zero_grad()
            loss.backward()  # Synchronizes gradients across processes
            optimizer.step()
            
            if batch_idx % 100 == 0 and rank == 0:
                print(f'Epoch {epoch}, Batch {batch_idx}, Loss {loss:.4f}')
        
        # Synchronize before next epoch
        dist.barrier()
    
    # Save model (only rank 0)
    if rank == 0:
        torch.save(model.state_dict(), 'model.pt')
    
    cleanup_ddp()

def main():
    """Main entry point"""
    import os
    from torch.multiprocessing import spawn
    
    # Number of GPUs
    world_size = torch.cuda.device_count()
    
    # Spawn processes (one per GPU)
    spawn(train, args=(world_size,), nprocs=world_size, join=True)

if __name__ == '__main__':
    main()

# Usage:
# torchrun --nproc_per_node=4 train_ddp.py

# Or manually:
# python -m torch.distributed.launch --nproc_per_node=4 train_ddp.py

# Performance:
# Single GPU: 8 hours
# 4 GPUs: 2-2.5 hours (not 2x due to synchronization overhead)
# 8 GPUs: 1-1.5 hours
```

**5. Design a batch serving system for 1B predictions.**

*Good Answer:*
```python
# batch_predict_system.py

import spark
from pyspark.sql import SparkSession
from pyspark.sql.functions import pandas_udf, col, struct
import pandas as pd
import joblib

class BatchPredictionSystem:
    def __init__(self, spark_config):
        self.spark = SparkSession.builder \
            .appName('batch_prediction') \
            .config('spark.executor.memory', '8g') \
            .config('spark.executor.cores', 8) \
            .config('spark.sql.shuffle.partitions', 400) \
            .getOrCreate()
        
        # Configure for large-scale
        self.spark.conf.set('spark.sql.adaptive.enabled', 'true')
        self.spark.conf.set('spark.sql.adaptive.coalescePartitions.enabled', 'true')
    
    def prepare_features(self, raw_data_path):
        """Load and prepare features"""
        
        # Read raw data (distributed)
        df = self.spark.read.parquet(raw_data_path)
        
        # Feature engineering (map partitions)
        def engineer_features(partition):
            for row in partition:
                # Compute features
                features = {
                    'age': row['age'],
                    'income': row['income'],
                    'purchase_count': row['purchases_count'],
                    'days_active': compute_days_active(row['signup_date'])
                }
                yield features
        
        # Apply feature engineering
        features_df = df.mapPartitions(engineer_features)
        
        return features_df
    
    @pandas_udf('double')
    def batch_predict_udf(self, iterator):
        """Vectorized prediction function"""
        
        # Load model once per partition
        model = joblib.load('s3://models/v2.3/model.pkl')
        
        for features_batch in iterator:
            # Batch prediction (GPU optimized)
            predictions = model.predict(features_batch.values)
            
            yield pd.Series(predictions)
    
    def predict(self, features_df):
        """Run predictions on features"""
        
        # Apply UDF (vectorized, distributed)
        predictions = features_df.select(
            col('user_id'),
            self.batch_predict_udf(struct('*')).alias('prediction')
        )
        
        return predictions
    
    def save_predictions(self, predictions, output_path):
        """Save results"""
        
        # Optimize output format
        predictions.repartition(200).write \
            .mode('overwrite') \
            .option('compression', 'snappy') \
            .parquet(output_path)
    
    def run(self, input_path, output_path):
        """End-to-end pipeline"""
        
        print('Loading features...')
        features = self.prepare_features(input_path)
        
        print('Running predictions...')
        predictions = self.predict(features)
        
        print('Saving results...')
        self.save_predictions(predictions, output_path)
        
        print('Done!')

# Usage
if __name__ == '__main__':
    system = BatchPredictionSystem({})
    
    system.run(
        input_path='s3://users/data/2024-01-15',
        output_path='s3://predictions/2024-01-15'
    )

# Configuration for 1B predictions:
# - 100 workers
# - 8 cores each = 800 cores total
# - 1B / 800 = 1.25M per core
# - 100k predictions/sec per core = 0.08M/sec
# - Actual: 80M predictions/sec
# - Time: 1B / 80M = 12.5 seconds
# - Total (with I/O): ~10 minutes
```

---

## ✅ Best Practices

1. **Profile First**
   - Find bottlenecks
   - Optimize where it matters
   - Don't optimize prematurely

2. **Start Simple, Scale as Needed**
   - Single machine until limitation
   - Add distributed training when needed
   - Horizontal scaling for serving

3. **Monitoring at Scale**
   - Resource utilization (CPU, memory, GPU)
   - Latency percentiles (p50, p95, p99)
   - Throughput and error rates
   - Scaling metrics

4. **Communication Optimization**
   - Minimize data transfer
   - Use efficient serialization
   - Batch operations
   - Overlap computation with communication

5. **Fault Tolerance**
   - Checkpointing during training
   - Graceful degradation
   - Rollback mechanisms
   - Health checks

6. **Cost Awareness**
   - Right-size infrastructure
   - Auto-scale appropriately
   - Monitor cost per prediction
   - Trade accuracy for latency carefully

7. **Testing at Scale**
   - Load testing before production
   - Canary deployments
   - Gradual rollout
   - Monitor after deployment

8. **Documentation**
   - Scaling limits and bottlenecks
   - Configuration parameters
   - Deployment procedures
   - Troubleshooting guides

---

## ✨ Key Takeaways

1. **Data Parallelism**: Multiple GPUs, same model - for large datasets

2. **Model Parallelism**: Multiple GPUs, different model layers - for huge models

3. **Distributed Training**: DDP across machines for massive scale

4. **Horizontal Scaling**: Add servers for serving more users

5. **Batch Processing**: Spark for processing billions of records

6. **Feature Store**: Central repository for consistency at scale

7. **Caching**: Dramatically improves latency and throughput

8. **Optimization**: Quantization, distillation, async processing

9. **Monitoring**: Essential for understanding bottlenecks

10. **Cost-Effectiveness**: Right infrastructure for problem size

11. **Auto-Scaling**: Dynamically adjust resources to demand

12. **End-to-End**: Entire pipeline must be scalable

---

[← Back to MLOps](./README.md)
