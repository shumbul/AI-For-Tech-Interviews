# Model Deployment

## 📚 Overview

**Model Deployment** = Making trained ML models available for predictions in production.

### The Challenge

**Research (Laptop):**
```python
model = load_model('model.pkl')
predictions = model.predict(X_test)
```

**Production (Real World):**
- ✓ Model must serve 1000 requests/second
- ✓ Response time < 50ms
- ✓ Available 99.99% uptime
- ✓ Handle millions of features
- ✓ Scale automatically with traffic
- ✓ Easy to update/rollback
- ✓ Secure (authentication, rate limiting)
- ✓ Monitored (latency, errors, accuracy)
- ✓ Cost efficient

### Why It's Hard

```
Model (100MB) + Dependencies (5GB) + Inference Code + Configuration
        ↓
     Docker (Container)
        ↓
  Kubernetes (Orchestration)
        ↓
  Load Balancing, Caching, Monitoring
        ↓
  Production at Scale
```

### Deployment Topology

```
┌──────────────────────────────────────────┐
│         Users / Client Apps              │
└─────────────┬──────────────────────────────┘
              │
       Load Balancer
         (Route requests)
              │
    ┌─────────┼─────────┐
    ↓         ↓         ↓
┌────────┐┌────────┐┌────────┐
│ Model  ││ Model  ││ Model  │
│ Pod 1  ││ Pod 2  ││ Pod 3  │
└────────┘└────────┘└────────┘
    (Kubernetes Pods)
       Horizontal Scaling
```

---

## 🐳 Containerization with Docker

### Why Docker?

**Problem:** "Works on my machine" but not on production server.

**Solution:** Container = Package application + all dependencies → guaranteed to work anywhere.

### Docker Basics

**Dockerfile:** Recipe for building image
```dockerfile
# Base image (OS + Python)
FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Copy application code
COPY . /app

# Install dependencies
RUN pip install -r requirements.txt

# Expose port
EXPOSE 8000

# Command to run
CMD ["python", "app.py"]
```

**Build Image:**
```bash
docker build -t recommendation-model:v2.3 .
```

**Run Container:**
```bash
docker run -p 8000:8000 recommendation-model:v2.3
```

Now application runs in isolated environment with:
- Same Python version
- Same dependencies
- Same configuration
- Anywhere (laptop, server, cloud)

### Multi-Stage Build (Optimization)

**Problem:** Docker image 5GB (includes build tools, unnecessary files).

**Solution:** Multi-stage build → slim final image.

```dockerfile
# Stage 1: Build
FROM python:3.9 as builder

WORKDIR /app
COPY requirements.txt .
RUN pip install --user --no-cache-dir -r requirements.txt

# Stage 2: Runtime (small image)
FROM python:3.9-slim

WORKDIR /app
COPY --from=builder /root/.local /root/.local
COPY app.py .
COPY model.pkl .

ENV PATH=/root/.local/bin:$PATH

EXPOSE 8000
CMD ["python", "app.py"]
```

**Result:** Final image 500MB (instead of 5GB).

### Docker for ML Models

**Typical ML Container:**

```dockerfile
FROM python:3.9-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Install Python packages
RUN pip install --no-cache-dir -r requirements.txt

# Copy model and code
COPY model.pkl .
COPY inference.py .
COPY feature_engineering.py .

# Expose prediction API port
EXPOSE 8000

# Health check (Kubernetes uses this)
HEALTHCHECK --interval=10s --timeout=5s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/health')"

# Run inference server
CMD ["python", "inference.py"]
```

**requirements.txt:**
```
scikit-learn==1.3.0
numpy==1.24.3
pandas==2.0.2
flask==2.3.2
prometheus-client==0.17.1
```

---

## 🌐 Model Serving Frameworks

### Flask (Lightweight)

**Simple REST API:**

```python
from flask import Flask, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

# Load model once (on startup)
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

@app.route('/health', methods=['GET'])
def health():
    """Health check for load balancer"""
    return jsonify({'status': 'healthy'}), 200

@app.route('/predict', methods=['POST'])
def predict():
    """Make prediction"""
    try:
        # Parse request
        data = request.get_json()
        features = np.array(data['features']).reshape(1, -1)
        
        # Make prediction
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0]
        
        return jsonify({
            'prediction': float(prediction),
            'probabilities': [float(p) for p in probability]
        }), 200
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/predict-batch', methods=['POST'])
def predict_batch():
    """Batch predictions"""
    data = request.get_json()
    features = np.array(data['features'])
    
    predictions = model.predict(features)
    
    return jsonify({'predictions': predictions.tolist()}), 200

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000, debug=False)
```

**Test:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [1.5, 2.3, 3.1]}'
```

### FastAPI (Modern, Fast)

**High-performance API:**

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
import numpy as np
import time
from prometheus_client import Counter, Histogram

app = FastAPI()

# Load model
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

# Metrics
predictions_counter = Counter(
    'predictions_total',
    'Total predictions'
)

latency_histogram = Histogram(
    'prediction_latency_seconds',
    'Prediction latency'
)

# Request schema
class PredictionRequest(BaseModel):
    features: list[float]

class PredictionResponse(BaseModel):
    prediction: float
    probabilities: list[float]

@app.get('/health')
def health():
    return {'status': 'healthy'}

@app.post('/predict', response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """Make single prediction"""
    start = time.time()
    
    try:
        features = np.array(request.features).reshape(1, -1)
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0]
        
        latency = time.time() - start
        latency_histogram.observe(latency)
        predictions_counter.inc()
        
        return PredictionResponse(
            prediction=float(prediction),
            probabilities=[float(p) for p in probability]
        )
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post('/predict-batch')
def predict_batch(request: dict):
    """Batch predictions"""
    features = np.array(request['features'])
    predictions = model.predict(features)
    return {'predictions': predictions.tolist()}

# Automatic docs at /docs (Swagger)
# Run: uvicorn app:app --reload
```

**Advantages over Flask:**
- ✓ Automatic request validation (Pydantic)
- ✓ Built-in docs (Swagger UI at /docs)
- ✓ Async support (handle more requests)
- ✓ Better performance (via uvicorn)

### TensorFlow Serving

**For TensorFlow/Keras Models:**

```docker
FROM tensorflow/serving:latest

COPY model /models/recommendation-model/1

ENV MODEL_NAME=recommendation-model

EXPOSE 8500 8501

# gRPC server on 8500
# HTTP server on 8501
```

**Client:**
```python
import tensorflow as tf

# Connect to serving
channel = tf.grpc.secure_channel(
    'model-server:8500',
    tf.grpc.ssl_channel_credentials()
)
stub = tf.serving.prediction_service_pb2_grpc.PredictionServiceStub(channel)

# Make prediction
request = tf.serving.predict_pb2.PredictRequest()
request.model_spec.name = 'recommendation-model'
request.model_spec.signature_name = 'serving_default'
request.inputs['input'].CopyFromNumpy(features)

result = stub.Predict(request, 10.0)
```

### KServe (Kubernetes-native)

**Modern, cloud-native serving:**

```yaml
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata:
  name: recommendation-model

spec:
  predictor:
    sklearn:
      storageUri: s3://models/recommendation-v2.3
    
    minReplicas: 2
    maxReplicas: 10
    
    resources:
      requests:
        cpu: "1"
        memory: "2Gi"
      limits:
        cpu: "2"
        memory: "4Gi"
```

**Automatically:**
- ✓ Scales based on load
- ✓ Handles canary deployments
- ✓ Traffic splitting
- ✓ Auto-scaling
- ✓ Monitoring

---

## 🚀 Deployment Strategies

### 1. Shadow Deployment

**New model runs alongside current, doesn't serve users.**

```
Users → Load Balancer ─┬─→ Production Model (99%) ─→ Serve
                       └─→ New Model (1%, shadow) ─→ Log (not served)
```

**Benefits:**
- ✓ Test in real production data
- ✓ Zero risk (users don't see)
- ✓ Compare metrics offline

**When:**
- Validating model behavior on real data
- Comparing with current model
- Low risk testing

### 2. Canary Deployment

**Gradually roll out to percentage of users.**

```
Phase 1 (Hour 1):
Users → Load Balancer ─┬─→ Current Model (95%)
                       └─→ New Model (5%, canary)

Phase 2 (Hour 2):
Users → Load Balancer ─┬─→ Current Model (50%)
                       └─→ New Model (50%)

Phase 3 (Hour 3):
Users → Load Balancer ──→ New Model (100%)
```

**Monitoring:**
- Metrics from 5% canary
- If good: Increase to 50%
- If bad: Rollback (revert to 0%)

**Code (Kubernetes):**
```yaml
apiVersion: networking.istio.io/v1beta1
kind: VirtualService
metadata:
  name: recommendation

spec:
  hosts:
  - recommendation
  http:
  - match:
    - uri:
        prefix: /
    route:
    - destination:
        host: recommendation-v1
      weight: 95  # Current model
    - destination:
        host: recommendation-v2
      weight: 5   # Canary
```

**Benefits:**
- ✓ Early issue detection (small user impact)
- ✓ Gradual rollout
- ✓ Easy rollback
- ✓ Most popular in production

### 3. Blue-Green Deployment

**Two identical environments, switch traffic at once.**

```
BLUE Environment (Current):
   ├─ Servers
   ├─ Database Replicas
   └─ Load Balancer → SERVING USERS

GREEN Environment (New):
   ├─ Servers
   ├─ Database Replicas
   └─ Not serving

Deploy new model to GREEN → Fully test → Switch router BLUE→GREEN at once
```

**Switch:**
```python
# DNS or load balancer routing
current_model_endpoint = 'blue.example.com'

# Test green thoroughly...

# Switch traffic
update_dns_alias('recommendation.example.com', 'green.example.com')
# All traffic instantly switches
```

**Benefits:**
- ✓ Zero downtime
- ✓ Instant rollback (switch back to BLUE)
- ✓ Full validation before switch

**Drawbacks:**
- ✗ Need 2x infrastructure (expensive)
- ✗ All-or-nothing (no gradual rollout)

### 4. A/B Testing Deployment

**Route different users to different models, measure impact.**

```
┌─────────────────────────────────────┐
│         User Request                │
└────────────┬────────────────────────┘
             │
    Hash(user_id) % 100
             │
    ┌────────┼────────┐
    ↓        ↓        ↓
0-33%     33-66%   66-100%
  │         │        │
  ↓         ↓        ↓
Model-A  Model-B   Model-C
  │         │        │
  └────────┬────────┘
           │
    Log: (model, user_id, outcome)
           │
      Analyze after 1 week
      Which model has best CTR?
```

**Metrics Comparison:**
```
Model-A: CTR 3.2%, Engagement 4.5 min
Model-B: CTR 3.5%, Engagement 4.8 min ← Winner
Model-C: CTR 3.1%, Engagement 4.2 min

Result: Deploy Model-B to 100%
```

---

## 🔧 Production Considerations

### 1. Batch vs Real-time Serving

**Batch Serving:**
```python
# Process many examples at once (offline)

def batch_predict(data_path):
    """Generate predictions for all users daily"""
    
    # Load batch data
    data = pd.read_parquet(data_path)
    
    # Predict for all
    predictions = model.predict(data[features])
    
    # Save to database
    db.save_predictions(predictions)
    
    return len(predictions)

# Schedule: Run daily at 2 AM
# Latency: Can take hours
# Use case: Pre-compute recommendations for all users
```

**Real-time Serving:**
```python
# Respond immediately to single request

@app.post('/predict')
def predict_realtime(user_id: int):
    """Predict for single user in real-time"""
    
    # Get user features (cached)
    features = feature_store.get(user_id)
    
    # Predict (must be < 50ms!)
    pred = model.predict(features)
    
    return {'prediction': pred}

# Latency: Must be < 50-100ms
# Scale: Handle 1000s requests/second
# Use case: Ranking search results, personalized ads
```

### 2. Feature Store

**Problem:** Features computed differently in training vs serving → inconsistency.

**Solution:** Centralized feature store.

```
Training:
  ├─ Load user historical data (1 year)
  ├─ Compute features (avg purchase, days since, etc)
  └─ Train model

Serving:
  ├─ Load same user features from store
  ├─ Predict
  └─ Return

Consistency: Same features used everywhere!
```

**Example (Feast):**

```python
from feast import Feature, FeatureView, FileSource, FeatureStore

# Define features
user_fv = FeatureView(
    name='user_features',
    entities=['user_id'],
    features=[
        Feature(name='avg_purchase_amount', dtype=ValueType.FLOAT),
        Feature(name='days_since_last_purchase', dtype=ValueType.INT32),
        Feature(name='num_purchases', dtype=ValueType.INT32)
    ]
)

# Training: Get historical features
fs = FeatureStore(repo_path='.')
features = fs.get_historical_features(
    entity_df=pd.DataFrame({'user_id': [1, 2, 3]}),
    features=['user_features:avg_purchase_amount', 'user_features:num_purchases']
)
model.fit(features, y)

# Serving: Get real-time features
online_features = fs.get_online_features(
    features=['user_features:avg_purchase_amount'],
    entity_rows=[{'user_id': 123}]
)
prediction = model.predict(online_features)
```

### 3. Model Versioning & Rollback

**Multiple versions in production:**

```
Model Registry
├── recommendation-v2.1 (Old, stable)
├── recommendation-v2.2 (Current, 100% traffic)
├── recommendation-v2.3 (New, testing)
└── recommendation-v2.4 (In development)
```

**Instant rollback:**
```python
# Current serving v2.2
deployment_config['model_version'] = 'v2.2'

# Issue detected in v2.3
if detect_degradation():
    deployment_config['model_version'] = 'v2.2'  # Rollback!
    alert('Rolled back to v2.2')
```

### 4. Caching

**Cache predictions to reduce latency & compute.**

```python
from functools import lru_cache
import redis

cache = redis.Redis(host='localhost', port=6379)

@app.post('/predict')
def predict(user_id: int):
    # Check cache first
    cached = cache.get(f'pred:{user_id}')
    if cached:
        return json.loads(cached)
    
    # Compute if not cached
    features = feature_store.get(user_id)
    prediction = model.predict(features)
    
    # Cache for 1 hour
    cache.setex(
        f'pred:{user_id}',
        3600,  # TTL in seconds
        json.dumps(prediction)
    )
    
    return prediction
```

**Cache Invalidation:**
```python
# When user data updates, invalidate cache
def update_user_data(user_id, data):
    db.update_user(user_id, data)
    cache.delete(f'pred:{user_id}')  # Invalidate
```

### 5. API Gateway & Rate Limiting

**Protect model from overload:**

```python
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)

@app.post('/predict')
@limiter.limit("100/minute")  # Max 100 requests/minute per IP
def predict(request: PredictionRequest):
    """Rate-limited endpoint"""
    return model.predict(request.features)

# If exceeded: Return 429 (Too Many Requests)
```

### 6. Input Validation

**Prevent bad requests from breaking model:**

```python
from pydantic import BaseModel, validator, Field
import numpy as np

class PredictionRequest(BaseModel):
    features: list[float] = Field(..., min_items=10, max_items=10)
    user_id: int = Field(..., gt=0)
    
    @validator('features')
    def validate_features(cls, v):
        # Check for NaN, Inf
        if any(np.isnan(x) or np.isinf(x) for x in v):
            raise ValueError('Features contain NaN or Inf')
        
        # Check range
        if any(x < -100 or x > 100 for x in v):
            raise ValueError('Features out of expected range')
        
        return v

@app.post('/predict')
def predict(request: PredictionRequest):
    # Request automatically validated
    return model.predict(request.features)
```

---

## 💻 Kubernetes Deployment

### Why Kubernetes?

**Problems:**
- Single server model crashes → downtime
- Traffic spikes → slow responses
- Manual deployment → risky
- Hard to monitor

**Kubernetes solutions:**
- ✓ Auto-healing (restart crashed pods)
- ✓ Auto-scaling (add pods when busy)
- ✓ Rolling updates (safe deployments)
- ✓ Load balancing
- ✓ Monitoring & logging

### Basic Deployment

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: recommendation-model
  labels:
    app: recommendation

spec:
  replicas: 3  # 3 copies of model
  selector:
    matchLabels:
      app: recommendation
  
  template:
    metadata:
      labels:
        app: recommendation
    spec:
      containers:
      - name: model
        image: recommendation-model:v2.3  # Docker image
        ports:
        - containerPort: 8000
        
        # Resource limits
        resources:
          requests:
            cpu: "1"
            memory: "2Gi"
          limits:
            cpu: "2"
            memory: "4Gi"
        
        # Health check
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 30
          periodSeconds: 10
        
        # Startup check
        readinessProbe:
          httpGet:
            path: /ready
            port: 8000
          initialDelaySeconds: 5
          periodSeconds: 5

---
apiVersion: v1
kind: Service
metadata:
  name: recommendation-service

spec:
  selector:
    app: recommendation
  ports:
  - protocol: TCP
    port: 80       # External port
    targetPort: 8000  # Container port
  
  type: LoadBalancer  # Expose externally
```

**Deploy:**
```bash
kubectl apply -f deployment.yaml

# Check status
kubectl get pods
kubectl logs <pod-name>

# Scale up
kubectl scale deployment recommendation-model --replicas=5

# Update image
kubectl set image deployment/recommendation-model model=recommendation-model:v2.4
```

### Horizontal Pod Autoscaling

```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: recommendation-hpa

spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: recommendation-model
  
  minReplicas: 2
  maxReplicas: 10
  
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
```

**Behavior:**
```
Low traffic (CPU 30%) → 2 pods
↓
High traffic (CPU 75%) → Scale up to 4 pods
↓
Higher traffic (CPU 75%) → Scale up to 6 pods
↓
Traffic drops (CPU 40%) → Scale down to 3 pods
```

---

## 💡 Interview Questions

### Conceptual Questions

**1. Explain the difference between batch and real-time serving.**

*Good Answer:*
"Batch Serving (Offline):
- Generate predictions for many examples at once
- Schedule: Daily, weekly, hourly
- Latency: Not critical (seconds to hours OK)
- Cost: Efficient (amortize compute)
- Use case: Pre-compute recommendations, fraud scores for batch processing

Example: YouTube computes recommendations for all users daily, stores in database

Real-time Serving (Online):
- Generate prediction for single example immediately
- Must respond < 50-200ms
- Must handle traffic spikes
- Use case: User requests personalized content, need instant response

Example: User visits Amazon → need to show recommendations in < 100ms

Comparison:

| Aspect | Batch | Real-time |
|--------|-------|-----------|
| Latency | Minutes/hours | < 100ms |
| Freshness | Stale (daily) | Fresh (seconds old) |
| Scaling | Process millions at once | Handle 1000s/sec concurrently |
| Cost | Cheap | Expensive |
| Complexity | Simple | Complex |
| Example | Daily email | Live recommendations |

Hybrid approach (most common):
- Batch: Pre-rank top 100 recommendations
- Real-time: Re-rank top 10 based on current session
- Best of both: Efficiency + freshness"

**2. What's containerization and why is it important for model deployment?**

*Good Answer:*
"Containerization = Package application + all dependencies in isolated environment.

Problem: 'Works on my machine' but not on server.
- Your laptop: Python 3.9, sklearn 1.3, numpy 1.24
- Server: Python 3.8, sklearn 1.1, numpy 1.23
- Model breaks!

Solution: Docker container contains:
```
┌─────────────────────────────────────┐
│ Application Code                    │
├─────────────────────────────────────┤
│ Dependencies (sklearn, numpy, etc)  │
├─────────────────────────────────────┤
│ Python Runtime (3.9)                │
├─────────────────────────────────────┤
│ OS (Ubuntu)                         │
└─────────────────────────────────────┘
```

Same container runs on:
- Your laptop → Works
- Linux server → Works
- AWS → Works
- Google Cloud → Works
- Kubernetes → Works

Why important for ML:
- ✓ Reproducible (exact same environment)
- ✓ Portable (run anywhere)
- ✓ Isolated (doesn't interfere with other apps)
- ✓ Scalable (easy to run 100 copies)
- ✓ Testing (test locally, deploy to cloud)

Typical workflow:
1. Develop on laptop with model
2. Create Dockerfile (recipe)
3. Build Docker image (contains everything)
4. Test locally: docker run
5. Push to registry (Docker Hub, ECR)
6. Deploy to production (Kubernetes pulls image, runs)

Without Docker:
- Manual dependency installation
- Version conflicts
- Deployment errors
- Time-consuming setup

With Docker:
- One command: docker run
- Guaranteed to work everywhere"

**3. Compare canary, blue-green, and shadow deployments.**

*Good Answer:*
"Three deployment strategies with different risk/speed trade-offs:

Shadow Deployment:
- New model runs alongside current model
- Doesn't serve users (no traffic)
- Compare metrics offline

Example:
```
Current Model → Serves users → Real predictions
New Model → Shadows (runs in parallel) → Logged only
```

Pros:
- ✓ Zero risk (users never see new model)
- ✓ Real production data testing
- ✓ Compare metrics side-by-side

Cons:
- ✗ Doesn't test under load
- ✗ Doesn't catch real-time issues
- ✗ Double compute cost

Use: Initial validation on production data

Canary Deployment:
- Gradually roll out to percentage of users
- Start 5% → 25% → 50% → 100%

Example:
```
Hour 1: 5% traffic to new model
- Monitor latency, error rate, accuracy
- If good → Hour 2: 25% traffic
- If bad → Rollback (revert to 0%)
```

Pros:
- ✓ Early issue detection (small user impact)
- ✓ Gradual rollout (safe)
- ✓ Easy rollback (revert instantly)
- ✓ Tests real traffic

Cons:
- ✗ Slower rollout (takes hours)
- ✗ Complex monitoring needed
- ✗ Different experience for different users

Use: Most common in production

Blue-Green Deployment:
- Two identical environments
- Blue: Current (serving users)
- Green: New (not serving)
- Test green fully → Switch traffic all at once

Example:
```
Blue Environment (Current):
  Model v2.2
  Database replicas
  Load balancer → SERVING

Green Environment (New):
  Model v2.3
  Database replicas
  Not serving

Test green thoroughly...
Switch: All traffic → Green instantly
```

Pros:
- ✓ Zero downtime
- ✓ Instant rollback (switch back to blue)
- ✓ Full environment validation

Cons:
- ✗ Need 2x infrastructure (expensive)
- ✗ All-or-nothing (no gradual rollout)

Use: Critical systems, fast rollback needed

Comparison:

| Factor | Shadow | Canary | Blue-Green |
|--------|--------|--------|-----------|
| Risk | None | Low | Medium |
| Rollback | N/A | Instant | Instant |
| Duration | Hours | Hours | Minutes |
| Cost | 2x | 1.5x | 2x |
| Traffic Exposure | 0% | 5-100% gradual | 100% instant |
| When to use | Initial testing | Standard | Critical systems |"

**4. How would you handle model serving with high traffic (1000s requests/sec)?**

*Good Answer:*
"High-traffic challenges:
- Latency must be < 50ms per request
- Handle 1000s requests concurrently
- Server crashes → downtime
- Traffic spikes → slow responses

Solutions:

1. **Horizontal Scaling (Add more servers):**
```
Load Balancer
├─ Model Server 1
├─ Model Server 2
├─ Model Server 3
└─ Model Server 4 (auto-add when busy)

If one crashes, others handle traffic
```

2. **Kubernetes Auto-scaling:**
```yaml
HorizontalPodAutoscaler:
  minReplicas: 2
  maxReplicas: 10
  scaleUpWhen: CPU > 70% OR Memory > 80%
  
Behavior:
- Normal: 2-3 pods (baseline)
- High traffic: Auto-scale to 5-10 pods
- Traffic drops: Scale back down
```

3. **Caching:**
```python
# Don't recompute same prediction

Cache frequent predictions:
- Recommendation for user 123 (computed 5 min ago)
- If request arrives < 1 hour later, return cached

Result: 80% of requests hit cache (very fast)
```

4. **Feature Store (Caching):**
```
Problem: Computing features from raw data slow
Solution: Pre-compute and cache in Redis/Memcached

Latency breakdown:
- Load features: 10ms (from cache)
- Model inference: 20ms
- Response: 30ms total

Without cache:
- Compute features: 100ms
- Model inference: 20ms
- Response: 120ms total (4x slower!)
```

5. **Model Optimization:**
```
Reduce inference time:
- Quantization: Float32 → Int8 (4x faster, 0.5% accuracy loss)
- Pruning: Remove unused neurons (3x faster)
- Distillation: Train smaller model to mimic large (faster, nearly same accuracy)
- ONNX: Optimized inference runtime

Result: Model inference 20ms → 5ms
```

6. **Load Balancing Strategy:**
```
Options:
- Round-robin: Server 1 → Server 2 → Server 3 (simple)
- Least connections: Route to server with fewest requests (better)
- IP hash: Same user always → same server (good for caching)

Example (Nginx):
```
upstream model_servers {
    least_conn;  # Route to server with fewest connections
    server model1:8000;
    server model2:8000;
    server model3:8000;
}
```

7. **Async Processing (For non-blocking):**
```python
# Long-running predictions
@app.post('/predict-async')
def predict_async(user_id: int):
    # Add to queue immediately (fast)
    job_id = queue.enqueue(model.predict, user_id)
    
    # Return immediately
    return {'job_id': job_id}

# Client polls for result
@app.get('/result/{job_id}')
def get_result(job_id: str):
    result = queue.get_result(job_id)
    if result is None:
        return {'status': 'processing'}
    return {'status': 'done', 'result': result}
```

8. **Monitoring & Alerting:**
```python
# Monitor key metrics
- Latency: Alert if p99 > 100ms
- Throughput: Track requests/sec
- Error rate: Alert if > 1%
- Queue depth: Alert if > 1000 waiting

Alert → Scale up or investigate
```

Complete architecture:
```
Client Requests
    ↓
Load Balancer (distribute traffic)
    ↓
┌───────────────┬───────────────┬───────────────┐
│ Model Pod 1   │ Model Pod 2   │ Model Pod 3   │
└─────┬─────────┴───────┬───────┴─────┬─────────┘
      │                 │             │
      └────────┬────────┴────────┬────┘
               │                 │
          Redis Cache     Feature Store
            (1-hour TTL)    (cached features)
               │                 │
               └────────┬────────┘
                        │
                Monitoring & Alerts
                        │
              Auto-scale if CPU > 70%
```

Result:
- 1000s requests/sec ✓
- < 50ms latency ✓
- 99.99% uptime ✓
- Auto-scales with traffic ✓"

**5. Explain data drift and its impact on deployed models.**

*Good Answer:*
"Data Drift = Input distribution changed from what model was trained on.

Why it happens:
- Seasonality (holiday shopping vs normal)
- User behavior changes
- New user segments
- System changes
- Economic conditions

Impact:
- Model accuracy degrades
- Predictions become unreliable
- Silent failure (no alert, accuracy drops)

Example:
```
Training data (July):
- User age: avg 35, range 18-70
- Purchase amount: avg $50, max $500
- Device: 70% mobile, 30% desktop

Production (December - Holiday):
- User age: avg 28 (younger shoppers), range 15-80
- Purchase amount: avg $150, max $2000 (gift buying!)
- Device: 80% mobile (more app usage)

Result:
- Model trained on July patterns
- December data is different
- Predictions become inaccurate
```

Detection Methods:

1. **Statistical Tests:**
```python
from scipy.stats import ks_2samp

# Compare feature distributions
stat, p_value = ks_2samp(train_feature, current_feature)

if p_value < 0.05:  # Significant difference
    alert('Data drift detected')
```

2. **Population Stability Index (PSI):**
```
PSI = Σ (Current% - Expected%) * ln(Current% / Expected%)

PSI < 0.1: No drift
PSI 0.1-0.25: Small drift (monitor)
PSI > 0.25: Significant drift (retrain)
```

3. **Visualization:**
```
Plot feature distributions over time
- December data visibly different from July
```

Handling Drift:

1. **Alert & Investigate:**
```python
if detect_drift():
    alert_data_scientists()
    pause_auto_deployment()  # Don't auto-retrain
    investigate_root_cause()
```

2. **Automatic Retraining:**
```python
if detect_significant_drift():
    new_data = load_recent_data()
    new_model = retrain(new_data)
    
    if new_model.metrics > threshold:
        deploy(new_model)
    else:
        alert('Retraining failed')
```

3. **Rollback:**
```python
if detect_degradation():
    revert_to_previous_model()
```

Monitoring Dashboard:
```
PSI Score: 0.32 (ALERT - significant drift!)
Feature Drift Details:
  - User Age: PSI 0.15 (small drift)
  - Purchase Amount: PSI 0.48 (large drift!)
  - Device Type: PSI 0.08 (no drift)
  
Action: Investigate purchase amount change
Root Cause: Holiday season (gift buying)
Solution: Retrain model on recent data
```"

### Implementation Questions

**6. Design a production model serving API.**

*Good Answer:*
```python
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel, validator, Field
import pickle
import numpy as np
import redis
import logging
from datetime import datetime
from prometheus_client import Counter, Histogram
import time

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create app
app = FastAPI(
    title='Recommendation Model API',
    version='2.3'
)

# Load model once (on startup)
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

# Load feature scaler
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Connect to cache
cache = redis.Redis(host='redis', port=6379, db=0)

# Metrics
predictions_total = Counter(
    'model_predictions_total',
    'Total predictions',
    ['status']
)

prediction_latency = Histogram(
    'model_prediction_latency_seconds',
    'Prediction latency'
)

cache_hits = Counter('model_cache_hits_total', 'Cache hits')
cache_misses = Counter('model_cache_misses_total', 'Cache misses')

# Request/response schemas
class PredictionRequest(BaseModel):
    user_id: int = Field(..., gt=0, description='User ID')
    features: list[float] = Field(..., min_items=10, max_items=10)
    
    @validator('features')
    def validate_features(cls, v):
        if any(np.isnan(x) or np.isinf(x) for x in v):
            raise ValueError('Features contain NaN or Inf')
        if any(x < -100 or x > 100 for x in v):
            raise ValueError('Features out of range')
        return v

class PredictionResponse(BaseModel):
    user_id: int
    prediction: float
    probability: list[float]
    latency_ms: float
    cached: bool

# Health endpoints
@app.get('/health')
def health():
    '''Health check for load balancer'''
    return {'status': 'healthy', 'timestamp': datetime.now()}

@app.get('/ready')
def readiness():
    '''Readiness check (can serve requests?)'''
    try:
        # Quick test
        test_data = np.random.randn(1, 10)
        model.predict(test_data)
        return {'ready': True}
    except Exception as e:
        return {'ready': False, 'error': str(e)}, 503

# Prediction endpoints
@app.post('/predict', response_model=PredictionResponse)
def predict(request: PredictionRequest):
    '''Make single prediction'''
    start = time.time()
    
    try:
        # Check cache
        cache_key = f'pred:{request.user_id}'
        cached_result = cache.get(cache_key)
        
        if cached_result:
            cache_hits.inc()
            logger.info(f'Cache hit for user {request.user_id}')
            return json.loads(cached_result)
        
        cache_misses.inc()
        
        # Prepare features
        features = np.array(request.features).reshape(1, -1)
        features_scaled = scaler.transform(features)
        
        # Predict
        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0]
        
        latency = (time.time() - start) * 1000  # ms
        
        response = PredictionResponse(
            user_id=request.user_id,
            prediction=float(prediction),
            probability=[float(p) for p in probability],
            latency_ms=latency,
            cached=False
        )
        
        # Cache result (1 hour TTL)
        cache.setex(
            cache_key,
            3600,
            response.json()
        )
        
        # Log metrics
        predictions_total.labels(status='success').inc()
        prediction_latency.observe(latency / 1000)
        
        logger.info(f'Prediction for user {request.user_id}: {prediction}')
        
        return response
    
    except Exception as e:
        predictions_total.labels(status='error').inc()
        logger.error(f'Prediction error: {str(e)}')
        raise HTTPException(status_code=400, detail=str(e))

@app.post('/predict-batch')
def predict_batch(requests: list[PredictionRequest]):
    '''Batch predictions'''
    predictions = []
    
    for req in requests:
        pred = predict(req)
        predictions.append(pred)
    
    return {'predictions': predictions, 'count': len(predictions)}

# Model info
@app.get('/model-info')
def model_info():
    '''Get model metadata'''
    return {
        'version': '2.3',
        'model_type': 'RandomForest',
        'features': 10,
        'classes': 2,
        'accuracy': 0.875,
        'deployed_at': '2024-01-15T10:00:00Z'
    }

# Metrics endpoint (Prometheus)
@app.get('/metrics')
def metrics():
    '''Prometheus metrics endpoint'''
    from prometheus_client import generate_latest
    return generate_latest()

# Error handler
@app.exception_handler(ValueError)
async def value_error_handler(request, exc):
    return HTTPException(status_code=400, detail=str(exc))

# Run: uvicorn app:app --host 0.0.0.0 --port 8000 --workers 4
```

**7. How would you implement canary deployment for a new model?**

*Good Answer:*
```yaml
# Kubernetes deployment with traffic splitting

apiVersion: networking.istio.io/v1beta1
kind: VirtualService
metadata:
  name: recommendation-model

spec:
  hosts:
  - recommendation.example.com
  
  http:
  # Initially: 95% to stable, 5% to canary
  - match:
    - uri:
        prefix: /
    route:
    - destination:
        host: recommendation-model-v2-2
        port:
          number: 8000
      weight: 95
    - destination:
        host: recommendation-model-v2-3
        port:
          number: 8000
      weight: 5

---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: recommendation-model-v2-3

spec:
  replicas: 1  # Just 1 canary instance
  selector:
    matchLabels:
      app: recommendation
      version: v2-3
  
  template:
    metadata:
      labels:
        app: recommendation
        version: v2-3
    spec:
      containers:
      - name: model
        image: recommendation-model:v2.3
        ports:
        - containerPort: 8000
        
        resources:
          requests:
            cpu: "1"
            memory: "2Gi"

---
# Monitoring during canary
kind: PrometheusRule
metadata:
  name: canary-alerts

spec:
  groups:
  - name: canary
    rules:
    - alert: CanaryErrorRateHigh
      expr: rate(model_errors_total{version="v2-3"}[5m]) > 0.01
      for: 5m
      annotations:
        summary: 'Canary v2.3 error rate too high'
        action: 'Rollback to v2-2'
    
    - alert: CanaryLatencyHigh
      expr: histogram_quantile(0.99, model_latency{version="v2-3"}) > 0.1
      for: 5m
      annotations:
        summary: 'Canary v2.3 latency degraded'
        action: 'Rollback to v2-2'
```

**Canary Process:**

```python
# Automated canary progression

def canary_deployment():
    current_model = 'v2-2'
    new_model = 'v2-3'
    
    # Phase 1: Deploy canary (5%)
    phase1_traffic = {new_model: 5, current_model: 95}
    apply_traffic_weights(phase1_traffic)
    
    # Monitor for 30 minutes
    time.sleep(1800)
    
    # Check metrics
    if metrics_degraded(new_model):
        rollback(current_model)
        alert('Canary failed, rolled back')
        return
    
    # Phase 2: Increase to 25%
    phase2_traffic = {new_model: 25, current_model: 75}
    apply_traffic_weights(phase2_traffic)
    time.sleep(1800)
    
    if metrics_degraded(new_model):
        rollback(current_model)
        return
    
    # Phase 3: 50%
    phase3_traffic = {new_model: 50, current_model: 50}
    apply_traffic_weights(phase3_traffic)
    time.sleep(1800)
    
    if metrics_degraded(new_model):
        rollback(current_model)
        return
    
    # Phase 4: 100%
    phase4_traffic = {new_model: 100, current_model: 0}
    apply_traffic_weights(phase4_traffic)
    
    logger.info('Canary promotion complete: v2-3 at 100%')
```

**8. How would you monitor model performance in production?**

*Good Answer:*
```python
# Comprehensive production monitoring

from prometheus_client import Counter, Histogram, Gauge
from datetime import datetime
import logging

# Metrics collection
class ModelMonitoring:
    def __init__(self):
        # Performance metrics
        self.predictions_total = Counter(
            'model_predictions_total',
            'Total predictions'
        )
        
        self.prediction_latency = Histogram(
            'model_prediction_latency_seconds',
            'Prediction latency',
            buckets=(0.01, 0.05, 0.1, 0.5, 1.0)
        )
        
        self.errors_total = Counter(
            'model_errors_total',
            'Total errors'
        )
        
        # Model accuracy (daily)
        self.daily_accuracy = Gauge(
            'model_daily_accuracy',
            'Daily model accuracy'
        )
        
        # Data drift detection
        self.data_drift_score = Gauge(
            'model_data_drift_score',
            'Data drift PSI score'
        )
        
        # Cache metrics
        self.cache_hit_ratio = Gauge(
            'model_cache_hit_ratio',
            'Cache hit ratio'
        )
    
    # Real-time monitoring
    def log_prediction(self, latency, success, user_segment):
        self.predictions_total.inc()
        if success:
            self.prediction_latency.observe(latency)
        else:
            self.errors_total.inc()
    
    # Daily batch monitoring
    def compute_daily_metrics(self):
        # Get predictions from last 24 hours
        predictions = get_predictions(days=1)
        outcomes = get_actual_outcomes(days=1)
        
        # Compute accuracy
        accuracy = (predictions == outcomes).mean()
        self.daily_accuracy.set(accuracy)
        
        if accuracy < 0.85:
            alert_slack(f'Model accuracy below threshold: {accuracy}')
    
    # Drift detection
    def detect_drift(self):
        current_data = get_data(days=1)
        training_data = get_training_data()
        
        # PSI for each feature
        for feature in features:
            psi = compute_psi(
                current_data[feature],
                training_data[feature]
            )
            
            self.data_drift_score.labels(feature=feature).set(psi)
            
            if psi > 0.25:  # Significant drift
                alert_slack(f'Data drift detected for {feature}: PSI={psi}')
                trigger_retraining()

# Dashboard (Grafana queries)
queries = {
    'Latency (p99)': 'histogram_quantile(0.99, model_prediction_latency_seconds)',
    'Error Rate': 'rate(model_errors_total[5m])',
    'Daily Accuracy': 'model_daily_accuracy',
    'Data Drift': 'model_data_drift_score',
    'Cache Hit Ratio': 'model_cache_hit_ratio',
    'Throughput': 'rate(model_predictions_total[1m])'
}

# Alerting rules
alerts = {
    'HighLatency': {
        'condition': 'p99_latency > 0.1s',
        'action': 'page_on_call'
    },
    'HighErrorRate': {
        'condition': 'error_rate > 0.01 (> 1%)',
        'action': 'rollback_model'
    },
    'AccuracyDegraded': {
        'condition': 'daily_accuracy < 0.85',
        'action': 'trigger_investigation'
    },
    'DataDrift': {
        'condition': 'psi > 0.25',
        'action': 'trigger_retraining'
    }
}
```

---

## ✅ Best Practices

1. **Start Simple, Scale as Needed**
   - Flask for simple models
   - FastAPI when you need performance
   - Kubernetes when you need scale

2. **Test Deployments**
   - Shadow deployment first
   - Canary to small % users
   - Monitor closely

3. **Version Control Everything**
   - Model versions in registry
   - API versions (v1, v2)
   - Easy rollback to previous

4. **Feature Consistency**
   - Use feature store (same features training & serving)
   - No data leakage
   - Reproducible predictions

5. **Monitor Production**
   - Real-time latency, error rates
   - Daily accuracy checks
   - Data drift detection
   - Automated alerts

6. **Input Validation**
   - Validate request format
   - Check feature ranges
   - Prevent bad requests from crashing

7. **Caching Strategy**
   - Cache frequent predictions
   - Invalidate when data changes
   - Significant latency improvement

8. **Horizontal Scaling**
   - Multiple replicas (not single server)
   - Load balancing
   - Auto-scaling based on CPU/memory

---

## ✨ Key Takeaways

1. **Model Deployment**: Making models available for predictions in production

2. **Containerization (Docker)**: Package model + dependencies, run anywhere consistently

3. **Serving Frameworks**: Flask (simple), FastAPI (performant), TensorFlow Serving (specialized)

4. **Batch vs Real-time**: Batch (pre-compute offline), Real-time (respond to requests)

5. **Feature Store**: Ensure consistent features between training and serving

6. **Deployment Strategies**: Shadow (test), Canary (gradual), Blue-Green (instant), A/B (measure impact)

7. **Kubernetes**: Orchestrates containers, auto-scaling, health checks, rolling updates

8. **High Traffic Handling**: Horizontal scaling, caching, optimization, load balancing

9. **Monitoring**: Latency, error rate, accuracy, data drift detection

10. **Versioning**: Multiple model versions, easy rollback if issues

11. **API Design**: Input validation, rate limiting, health checks, metrics

12. **Cache Strategy**: Reduce latency significantly with strategic caching

---

[← Back to MLOps](./README.md)
