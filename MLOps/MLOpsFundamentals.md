# MLOps Fundamentals

## 📚 Overview

**MLOps (Machine Learning Operations)** = DevOps applied to machine learning systems.

Traditional DevOps automates software deployment, testing, and operations. MLOps extends this to ML workflows, handling data, models, and algorithms across their full lifecycle.

### Why MLOps Matters

**The Gap:**
- ML research: Build model, get 95% accuracy → Ship
- Production reality: Model degrades, data changes, needs monitoring, retraining, versioning, governance

**Statistics:**
- Only ~5% of ML code is model training
- 95% is data management, model serving, monitoring, infrastructure

```
┌─────────────────────────────────────┐
│   ML Project Composition            │
├─────────────────────────────────────┤
│ 5%   - ML Code (training)          │
│ 15%  - Feature Engineering         │
│ 20%  - Data Management             │
│ 20%  - Monitoring & Evaluation     │
│ 40%  - Infrastructure & DevOps     │
└─────────────────────────────────────┘
```

**Challenges Without MLOps:**
- ✗ Model training not reproducible
- ✗ No version control for models/data
- ✗ No automated testing
- ✗ Manual deployments (risky)
- ✗ No monitoring (silent failures)
- ✗ Data drift undetected
- ✗ Cannot rollback bad models

**MLOps Solutions:**
- ✓ Reproducible training pipelines
- ✓ Version control for code, data, models
- ✓ Automated testing (model quality, data quality)
- ✓ Automated deployments (CI/CD)
- ✓ Production monitoring
- ✓ Drift detection & alerts
- ✓ Easy rollback

### Core MLOps Principles

1. **Reproducibility:** Same code, same data → same model
2. **Version Control:** Track all components (code, data, models)
3. **Automation:** Minimize manual steps, reduce errors
4. **Monitoring:** Continuous tracking of model/data performance
5. **Testing:** Data quality, model quality, integration tests
6. **Collaboration:** Data scientists, engineers, ops teams
7. **Documentation:** Understand what, why, how of each model

---

## 🔄 ML Lifecycle

### Phases

```
┌──────────────┐
│ 1. Ideation  │ Define problem, success metrics
└──────┬───────┘
       │
       ↓
┌──────────────────────┐
│ 2. Development       │ Build, train, experiment
│    (Notebooks)       │
└──────┬───────────────┘
       │
       ↓
┌──────────────────────┐
│ 3. Training Pipeline │ Automated, reproducible
└──────┬───────────────┘
       │
       ↓
┌──────────────────────┐
│ 4. Validation        │ Model performance, fairness
└──────┬───────────────┘
       │
       ↓
┌──────────────────────┐
│ 5. Deployment        │ Shadow, canary, full
└──────┬───────────────┘
       │
       ↓
┌──────────────────────┐
│ 6. Monitoring        │ Performance, data drift
└──────┬───────────────┘
       │
       ↓ (Feedback Loop)
┌──────────────────────┐
│ 7. Retraining        │ With new data
└──────────────────────┘
```

### 1. Ideation Phase

**Define the Problem:**
- Business objective (not just metrics)
- Success criteria (increase revenue by 10%)
- Constraints (latency <100ms, cost <$1K/month)
- Scope (initial users, expansion plan)

**Identify Metrics:**
- **Business metrics:** Revenue, retention, user satisfaction
- **ML metrics:** Accuracy, AUC, F1, RMSE
- **System metrics:** Latency, throughput, cost

**Example:**
```
Problem: Recommend products to increase user engagement

Business Metric: Click-through rate (CTR) ↑ 5%
ML Metric: Ranking model NDCG@10 > 0.7
System Metric: <100ms latency per recommendation
Budget: <$50K/month server cost
```

### 2. Development Phase

**Data Scientists in Notebooks:**
- Exploratory data analysis
- Feature engineering experiments
- Model selection & hyperparameter tuning
- Validation on local machine

**Typical Workflow:**
```
Jupyter Notebook
├─ EDA & data understanding
├─ Feature engineering
├─ Model selection (comparing algorithms)
├─ Hyperparameter tuning (GridSearch)
├─ Validation metrics
└─ Save best model
```

**Problem:** Not reproducible, hard to scale, notebook → production is manual.

### 3. Training Pipeline Phase

**Automate the Workflow:**
Convert notebook → Python scripts → Automated pipeline.

**Components:**
```python
# 1. Data Loading
data = load_data('s3://bucket/data.csv')

# 2. Preprocessing
data = preprocess(data)
features = engineer_features(data)

# 3. Splitting
X_train, X_val, X_test = split_data(features)

# 4. Training
model = train_model(X_train, y_train)

# 5. Evaluation
metrics = evaluate(model, X_val, y_val)

# 6. Validation & Logging
log_metrics(metrics)
validate_model(model)

# 7. Save
save_model(model, version="v2.3")
```

**Benefits:**
- ✓ Reproducible (same input → same output)
- ✓ Scalable (run on larger data)
- ✓ Automated (scheduled retraining)
- ✓ Tested (data quality, model quality checks)
- ✓ Versioned (track all artifacts)

### 4. Validation Phase

**Model Quality Checks:**
- ✓ Accuracy on holdout test set
- ✓ No data leakage
- ✓ Fair across demographic groups
- ✓ Explainability (feature importance)

**Data Quality Checks:**
- ✓ No missing values (or expected)
- ✓ Data distribution reasonable
- ✓ No obvious errors/outliers
- ✓ Training/test distribution similar

**Comparison with Baseline:**
- ✓ Better than simple baseline?
- ✓ Worth deploying?
- ✓ A/B testable?

### 5. Deployment Phase

**Strategies:**

**Shadow Deployment:**
- New model runs alongside current
- No users see predictions
- Compare offline metrics
- Risk: None (not serving)
- Use: Validate in real data

**Canary Deployment:**
- Route 5-10% traffic to new model
- Monitor metrics closely
- Gradually increase (10% → 50% → 100%)
- Risk: Small (minority of users)
- Use: Catch issues early

**Blue-Green Deployment:**
- Two identical environments (Blue, Green)
- Blue: Current model (serving users)
- Green: New model (not serving)
- Switch traffic Blue → Green at once
- Risk: Medium (sudden switch)
- Use: Quick rollback if issues

**Full Deployment:**
- 100% traffic to new model
- Risk: High
- Use: After canary validation

### 6. Monitoring Phase

**Production Monitoring:**

**Model Performance:**
- Real-time prediction accuracy
- AUC, F1, RMSE
- Performance by segment (user type, geography)

**System Performance:**
- Latency (response time)
- Throughput (requests/sec)
- Error rate (% failed predictions)
- CPU, memory, GPU usage

**Data Drift:**
- Input distribution changed?
- Feature values outside training range?
- New feature combinations?

**Prediction Drift:**
- Model output distribution changed?
- Predictions systematically higher/lower?

**Example Alerts:**
```
Model Accuracy < 85% → Alert
Latency > 150ms → Alert
Data drift detected (Kolmogorov-Smirnov test) → Alert
```

### 7. Retraining Phase

**Triggers for Retraining:**

**Time-Based:**
- Every week, month, quarter
- Regular updates even if performing well

**Performance-Based:**
- Accuracy < threshold
- Data drift detected
- New evaluation data available

**Event-Based:**
- New product launch
- Seasonal change
- Manual review suggests retraining

**Automated Retraining:**
```python
# Scheduled pipeline (weekly)
if evaluate_current_model() < threshold:
    new_data = fetch_new_data()
    new_model = train_model(new_data)
    if validate(new_model):
        deploy(new_model)
        log_metadata()
```

---

## 🏗️ MLOps Architecture

### High-Level Components

```
┌─────────────────────────────────────────────────────────────┐
│                     Data Sources                            │
│   (Databases, APIs, Logs, Data Warehouses)                 │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ↓
┌─────────────────────────────────────────────────────────────┐
│              Data Pipeline / ETL                            │
│         (Ingestion, Cleaning, Transformation)              │
└──────────────────────┬──────────────────────────────────────┘
                       │
        ┌──────────────┴──────────────┐
        ↓                             ↓
┌──────────────────┐        ┌──────────────────┐
│ Training         │        │ Feature Store    │
│ Pipeline         │        │ (Cached Features)│
└────────┬─────────┘        └──────────────────┘
         │
         ↓
    ┌─────────┐
    │ Model   │
    │ Registry│  (Version control for models)
    └────┬────┘
         │
         ↓
┌──────────────────┐
│ Model Serving    │
│ (Batch/Real-time)│
└────────┬─────────┘
         │
         ↓
┌─────────────────────────────────────────────────────────────┐
│              Monitoring & Logging                           │
│     (Performance, Drift, System Metrics)                    │
└─────────────────────────────────────────────────────────────┘
```

### Key Components

**1. Data Pipeline:**
- Ingest data from sources
- Clean and transform
- Create features
- Store in data warehouse

**2. Training Pipeline:**
- Automated, reproducible training
- Runs on schedule or trigger
- Version control all artifacts
- Log metrics

**3. Model Registry:**
- Store trained models
- Version tracking
- Metadata (metrics, features, dependencies)
- Track which model in production

**4. Model Serving:**
- Expose model via API
- Batch predictions (offline)
- Real-time predictions (online)
- A/B testing infrastructure

**5. Monitoring:**
- Track model performance
- Detect data drift
- Alert on anomalies
- Log all predictions

**6. Feedback Loop:**
- Collect actual outcomes
- Compare with predictions
- Trigger retraining if needed

---

## 🛠️ MLOps Tools & Technologies

### Categories

**Data Management:**
- Apache Spark, Pandas (data processing)
- Apache Kafka (streaming)
- Delta Lake, Apache Iceberg (data versioning)
- DVC (data version control)

**Training & Experimentation:**
- MLflow (experiment tracking, model registry)
- Weights & Biases (experiment logging)
- Kubeflow (ML workflows on Kubernetes)
- Apache Airflow (workflow orchestration)

**Model Serving:**
- Docker (containerization)
- Kubernetes (container orchestration)
- TensorFlow Serving, KServe (ML serving)
- FastAPI (Python API framework)
- AWS SageMaker, Google Vertex AI (managed)

**Monitoring:**
- Prometheus (metrics collection)
- ELK Stack (logging)
- Datadog, New Relic (APM)
- Grafana (visualization)

**CI/CD:**
- Jenkins, GitLab CI, GitHub Actions (automation)
- ArgoCD (GitOps for deployments)

### MLflow Example

**Experiment Tracking:**
```python
import mlflow
import mlflow.sklearn

# Log parameters
mlflow.log_param("max_depth", 5)
mlflow.log_param("learning_rate", 0.01)

# Train model
model = RandomForestClassifier(max_depth=5)
model.fit(X_train, y_train)

# Log metrics
accuracy = model.score(X_test, y_test)
mlflow.log_metric("accuracy", accuracy)
mlflow.log_metric("f1", f1_score(y_test, predictions))

# Log model
mlflow.sklearn.log_model(model, "model")

# Later: Compare experiments
# MLflow UI shows all runs with different parameters
# Can easily identify best performing model
```

**Model Registry:**
```python
# Register model
model_uri = "runs:/abc123/model"
mv = mlflow.register_model(model_uri, "recommendation-model")

# Transition to production
client = mlflow.tracking.MlflowClient()
client.transition_model_version_stage(
    name="recommendation-model",
    version=1,
    stage="Production"
)

# Load from registry
model = mlflow.pyfunc.load_model(
    f"models:/recommendation-model/Production"
)
```

---

## 📊 MLOps Maturity Levels

### Level 0: Manual, Ad-Hoc

**Characteristics:**
- Scripts, notebooks
- Manual deployment
- No version control (models)
- No monitoring
- Data scientists as "DevOps"

**Problems:**
- Not reproducible
- No audit trail
- High risk deployments
- Silent failures

**Example:** Data scientist trains model in notebook, emails pickle file to engineer.

### Level 1: Basic ML Pipeline

**Characteristics:**
- Training pipeline (some automation)
- Model versioning (basic)
- Git version control (code only)
- Manual deployment
- Basic monitoring

**Improvements:**
- ✓ Reproducible training
- ✓ Model history
- ✓ Scheduled retraining
- ✗ Still manual deployment
- ✗ Limited monitoring

### Level 2: CI/CD for ML

**Characteristics:**
- Automated testing (data, model, code)
- Automated deployment (pipeline)
- A/B testing
- Canary deployments
- Model monitoring with alerts

**Improvements:**
- ✓ Safer deployments
- ✓ Faster iteration
- ✓ Catch issues early
- ✓ Easy rollback

**Example:** Push code → tests run → model trains → if better than baseline → deploy canary → monitor metrics → promote to production if stable.

### Level 3: Fully Automated MLOps

**Characteristics:**
- End-to-end automation (data → deployment)
- Full monitoring & alerting
- Automatic retraining on drift
- A/B testing at scale
- Self-healing systems

**Advanced:**
- ✓ Data quality monitoring
- ✓ Feature store
- ✓ Online/offline consistency
- ✓ Model explanability in production

---

## 🔄 Iteration & Feedback

### Continuous Improvement Loop

```
User Feedback
    ↑        │
    │        ↓
 Monitor ← Deploy
    ↑        │
    │        ↓
 Retrain ← Validate
    ↑        │
    │        ↓
  Train ← Develop
    ↑        │
    └────────┘
```

**Key Metrics to Track:**

1. **Business Impact:**
   - Revenue change
   - User engagement
   - Retention

2. **Model Metrics:**
   - Accuracy, AUC, RMSE
   - Fairness (disparity across groups)
   - Explainability score

3. **System Metrics:**
   - Deployment frequency
   - Lead time for changes
   - Mean time to recovery (MTTR)
   - Change failure rate

**Metrics Drive:**
- Iteration speed (fast feedback)
- Confidence in deployments
- Data-driven decisions

---

## 🤝 Roles & Responsibilities

### Data Scientists

**Responsibilities:**
- Problem definition
- Feature engineering
- Model selection & tuning
- Experiment documentation
- Model validation

**Skills:**
- Python/R
- ML algorithms
- Statistics
- Domain knowledge

### ML Engineers

**Responsibilities:**
- Training pipeline design
- Model serving infrastructure
- Model monitoring
- Optimization (latency, cost)
- Scaling

**Skills:**
- Software engineering
- ML systems
- Infrastructure
- Databases

### Data Engineers

**Responsibilities:**
- Data pipelines (ETL)
- Data quality
- Data versioning
- Feature engineering (productionizing)
- Data governance

**Skills:**
- SQL, Spark
- Distributed systems
- Data warehousing
- Database optimization

### DevOps / SRE

**Responsibilities:**
- Infrastructure (cloud, Kubernetes)
- Monitoring & alerting
- On-call support
- Disaster recovery
- Security

**Skills:**
- Kubernetes, Docker
- Cloud platforms
- Monitoring tools
- Systems design

### Collaboration

**Cross-functional (not silos):**
- Data scientists suggest features → Data engineers implement
- ML engineers set monitoring → Data scientists act on alerts
- DevOps ensures reliability → Team owns quality

---

## 💡 Interview Questions

### Conceptual Questions

**1. Explain what MLOps is and why it's important.**

*Good Answer:*
"MLOps (Machine Learning Operations) applies DevOps principles to ML workflows. It's about managing the full ML lifecycle in production.

Why important:
- Research vs Production gap: Researchers think about accuracy. Production thinks about reliability, monitoring, updates.
- 95% of ML code is NOT model training: It's data pipelines, serving, monitoring, infrastructure.
- Problems without MLOps:
  - Models degrade over time (data drift)
  - No way to retrain automatically
  - No version control for models
  - Risky manual deployments
  - Silent failures (monitoring undetected)

MLOps solves:
- Reproducible pipelines (same input → same output)
- Version control (track code, data, models)
- Automated testing (data quality, model quality)
- Automated deployment (CI/CD)
- Production monitoring (performance, drift)
- Easy rollback (bad model? revert in minutes)

Analogy: Software DevOps automated code deployment. MLOps automates model deployment + retraining + monitoring."

**2. What's the difference between training a model in a notebook vs. production pipeline?**

*Good Answer:*
"Notebook:
- Interactive, exploratory
- Great for experiments
- Hard to reproduce (clicked, skipped cells)
- Can't scale (local machine)
- Manual steps (load data, train, save)
- Not testable

Production Pipeline:
- Automated, deterministic
- Reproducible (same code → same output)
- Scalable (runs on clusters)
- Tested (data quality, model quality checks)
- Versioned (track all artifacts)
- Monitored (performance, drift alerts)

Example conversion:
Notebook: Load data → EDA → Feature engineer → Train → Save
Pipeline: Trigger (schedule/webhook) → Load data → Validate data → Feature engineer → Train → Validate model → Save + Log

Pipeline benefits:
- Retrain automatically
- Catch issues early
- Scale to larger data
- Audit trail (who ran what when)"

**3. How do you detect and handle data drift?**

*Good Answer:*
"Data Drift = Input distribution changed from training data.

Why problem:
- Model trained on old data distribution
- New data → model predictions become unreliable
- Silent failure (no alert, accuracy drops)

Detection methods:

1. **Statistical Tests:**
   - Kolmogorov-Smirnov test: Compare distributions
   - Chi-square test: Categorical features
   - Population Stability Index (PSI)

2. **Visualization:**
   - Distribution plots (training vs current)
   - Quantile comparisons
   - New value detection (unseen categories)

3. **Rule-Based:**
   - Min/max value checks
   - Missing value rates
   - New category appearance

4. **ML-Based:**
   - Train detector model: training data = label 0, new data = label 1
   - If detector gets > 90% accuracy, drift detected

Example code:
```python
from scipy.stats import ks_2samp

# Compare feature distribution
statistic, p_value = ks_2samp(train_feature, current_feature)

if p_value < 0.05:  # Significant difference
    alert('Data drift detected!')
    trigger_retraining()
```

Handling drift:
- Alert data scientists immediately
- Trigger automatic retraining
- Retrain model on recent data (includes drift)
- Monitor new model performance
- If severe: Rollback to previous model + investigate root cause"

**4. Describe an MLOps workflow from training to monitoring.**

*Good Answer:*
"Complete ML lifecycle:

1. **Development (Data scientist):**
   - Notebook exploration
   - Feature engineering
   - Model selection
   - Save best model

2. **Training Pipeline (Automated):**
   - Trigger: Schedule (weekly) or drift detected
   - Load data from warehouse
   - Validate data quality (missing values, outliers)
   - Engineer features
   - Train model
   - Validate against holdout test set
   - Log metrics to MLflow

3. **Model Registry:**
   - Save model + metadata (accuracy, features, dependencies)
   - Assign version (v2.3)
   - Mark stage: 'Staging' (not production yet)

4. **Testing:**
   - Integration tests (model loads, predicts correct shape)
   - Shadow deployment (runs parallel, no users affected)
   - Compare metrics vs current production model

5. **Deployment:**
   - If better: Canary deployment (5% traffic)
   - Monitor metrics closely (latency, accuracy)
   - If stable: Increase traffic (50% → 100%)
   - If issues: Rollback (revert to previous model)

6. **Monitoring:**
   - Real-time: Accuracy, latency, error rate
   - Daily: Data drift detection
   - Weekly: Performance by segment (user type)
   - Alert if accuracy < 85% or latency > 150ms

7. **Feedback:**
   - Collect actual outcomes (what happened after prediction)
   - Compare with predictions
   - Identify systematic errors

8. **Retraining:**
   - New data available → Retrain
   - Drift detected → Retrain
   - Performance degraded → Retrain

Loop back to step 2.

Benefits:
- Fast iteration (automated, not manual)
- Safe deployments (canary, rollback)
- Catches issues early (monitoring, drift detection)
- Continuous improvement"

**5. What's the difference between batch and online serving?**

*Good Answer:*
"Batch Serving (Offline):
- Generate predictions for many examples at once
- Schedule: Daily/weekly/hourly
- Use case: Pre-compute recommendations, fraud scores for all users
- Latency: Not critical (minutes to hours OK)
- Examples:
  - Compute YouTube recommendations for all users daily
  - Daily email with recommendations
  - Fraud scores for all transactions overnight

Advantages:
- ✓ Easy to scale (process millions at once)
- ✓ Cost efficient (amortize compute)
- ✓ Can precompute and cache

Disadvantages:
- ✗ Stale predictions (generated yesterday)
- ✗ Latency not suitable for real-time (can't wait hours)

Code:
```python
# Load batch data
users_df = spark.read.parquet('s3://data/users')

# Get features for all users
features = feature_store.get_batch(user_ids=users_df)

# Generate predictions
predictions = model.predict(features)

# Save to database
save_predictions(predictions)
```

Online Serving (Real-time):
- Generate prediction for single example immediately
- Must be fast (<100ms typical)
- Use case: Respond to user request with personalized content
- Examples:
  - Search results (user types query → need ranking in <50ms)
  - Ad selection (show ad immediately)
  - Recommendation on profile (user visits page → show items)

Advantages:
- ✓ Real-time, fresh predictions
- ✓ Responsive user experience
- ✓ Personalized to current context

Disadvantages:
- ✗ Must be fast (requires optimization)
- ✗ Scale to handle traffic (parallel replicas)
- ✗ Complex infrastructure

Code:
```python
# API server
@app.post('/predict')
def predict(user_id: int):
    # Get user features
    features = feature_store.get(user_id)
    
    # Predict (must be fast!)
    prediction = model.predict(features)
    
    return {'score': prediction}

# Client calls API with <50ms latency requirement
response = requests.post('/predict', json={'user_id': 123})
```

Hybrid Approach (Most Common):
- Pre-compute rankings (batch)
- Re-rank with real-time context (online)
- Example: Pre-rank 100 recommendations, re-rank top 10 based on user's current session"

### Implementation Questions

**6. Design the training pipeline for a recommendation system.**

*Good Answer:*
```python
# Apache Airflow DAG (scheduled training)

from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta

default_args = {
    'start_date': datetime(2024, 1, 1),
    'retries': 2,
    'retry_delay': timedelta(minutes=5)
}

dag = DAG('recommendation_training', 
          default_args=default_args,
          schedule_interval='0 2 * * *')  # Daily at 2 AM

def load_data():
    """Load user interactions from warehouse"""
    data = spark.sql('''
        SELECT user_id, item_id, rating, timestamp
        FROM user_interactions
        WHERE timestamp >= date_sub(current_date, 30)  # Last 30 days
    ''')
    return data

def preprocess(data):
    """Clean and validate"""
    # Remove duplicates, validate range
    data = data.dropDuplicates(['user_id', 'item_id'])
    data = data.filter((data.rating >= 1) & (data.rating <= 5))
    return data

def engineer_features(data):
    """Create user and item features"""
    # User features: average rating, num items rated, recency
    user_feats = data.groupby('user_id').agg({
        'rating': 'avg',
        'item_id': 'count',
        'timestamp': 'max'
    })
    
    # Item features: average rating, popularity
    item_feats = data.groupby('item_id').agg({
        'rating': 'avg',
        'user_id': 'count'
    })
    
    return user_feats, item_feats

def train_model(user_feats, item_feats):
    """Train collaborative filtering model"""
    model = als_model.fit(data)
    
    # Evaluate on holdout
    val_metrics = evaluate(model, val_data)
    
    # Log metrics
    mlflow.log_metrics(val_metrics)
    
    return model

def validate_model(model):
    """Check model quality"""
    # Test on held-out data
    ndcg = compute_ndcg(model, test_data)
    
    if ndcg < 0.65:  # Threshold
        raise ValueError('Model quality below threshold')
    
    return ndcg

def save_and_register(model):
    """Save model to registry"""
    mlflow.sklearn.log_model(model, 'recommendation-model')
    
    client = mlflow.tracking.MlflowClient()
    client.register_model(...)  # Register to MLflow

# DAG dependencies
load_task = PythonOperator(
    task_id='load_data',
    python_callable=load_data,
    dag=dag
)

preprocess_task = PythonOperator(
    task_id='preprocess',
    python_callable=preprocess,
    dag=dag
)

# ... more tasks ...

# Define execution order
load_task >> preprocess_task >> engineer_features_task >> train_task >> validate_task >> save_task
```

**7. How would you monitor a deployed ML model?**

*Good Answer:*
```python
# Monitoring strategy for production model

# 1. Real-time metrics (Prometheus)
from prometheus_client import Counter, Histogram

predictions_counter = Counter(
    'model_predictions_total',
    'Total predictions',
    ['model_version']
)

latency_histogram = Histogram(
    'model_latency_seconds',
    'Prediction latency'
)

# 2. Log predictions with outcomes
import logging

@app.post('/predict')
def predict(user_id: int):
    start = time.time()
    
    # Make prediction
    features = get_features(user_id)
    prediction = model.predict(features)
    
    # Log for monitoring
    latency = time.time() - start
    log_entry = {
        'user_id': user_id,
        'prediction': prediction,
        'features': features,
        'timestamp': datetime.now(),
        'model_version': 'v2.3'
    }
    
    # Send to logging service
    logger.info(json.dumps(log_entry))
    
    # Update metrics
    predictions_counter.labels(model_version='v2.3').inc()
    latency_histogram.observe(latency)
    
    return {'score': prediction}

# 3. Batch monitoring (daily)
def monitor_daily():
    # Get yesterday's predictions and outcomes
    predictions = get_predictions(date='yesterday')
    outcomes = get_outcomes(date='yesterday')
    
    # Compute metrics
    accuracy = (predictions == outcomes).mean()
    auc = compute_auc(predictions, outcomes)
    
    # Check drift
    current_data = get_data(date='yesterday')
    drift_detected = detect_drift(current_data, training_data)
    
    # Alert if issues
    if accuracy < 0.85:
        alert_slack('Model accuracy degraded: {}'.format(accuracy))
    
    if drift_detected:
        trigger_retraining()
    
    # Log to monitoring system
    log_metrics({
        'accuracy': accuracy,
        'auc': auc,
        'drift': drift_detected
    })

# 4. Dashboard (Grafana)
# Track over time:
# - Accuracy trend
# - Latency distribution
# - Error rate
# - Traffic volume
# - Data drift score
```

**8. How do you handle model rollback?**

*Good Answer:*
```python
# Model rollback strategy

# 1. Keep version history
class ModelRegistry:
    def __init__(self):
        self.models = {}
    
    def register(self, model, version, metrics):
        """Register new model version"""
        self.models[version] = {
            'model': model,
            'metrics': metrics,
            'timestamp': datetime.now()
        }
    
    def get_current(self):
        """Get currently deployed model"""
        return redis.get('current_model_version')
    
    def list_versions(self):
        """Show all versions with metrics"""
        return self.models

# 2. Set production version
def deploy_model(version):
    """Deploy specific version to production"""
    # Load model from registry
    model = load_from_registry(version)
    
    # Validate can load and predict
    test_pred = model.predict(test_sample)
    assert test_pred.shape[0] > 0
    
    # Update routing (point to new model)
    redis.set('current_model_version', version)
    
    # Gradually increase traffic (canary)
    for traffic_pct in [5, 25, 50, 100]:
        update_traffic(version, traffic_pct)
        time.sleep(300)  # Wait 5 min
        
        if detect_degradation():
            rollback(previous_version)
            return

# 3. Detect issues
def detect_degradation():
    """Monitor metrics during deployment"""
    current_accuracy = compute_accuracy_last_5min()
    baseline_accuracy = get_baseline()
    
    if current_accuracy < baseline_accuracy * 0.95:  # 5% drop
        return True
    
    if compute_latency_p99() > 200:  # More than 200ms
        return True
    
    return False

# 4. Rollback
def rollback(previous_version):
    """Revert to previous version immediately"""
    redis.set('current_model_version', previous_version)
    
    alert_slack('Rolled back to {}'.format(previous_version))
    trigger_investigation()

# Example timeline:
# 12:00 - Deploy v2.5 (canary 5%)
# 12:05 - Monitor OK, increase to 25%
# 12:10 - Accuracy drops 5%, ROLLBACK to v2.4
# 12:11 - User unaffected (only 25% saw v2.5)
# 12:15 - Investigate why v2.5 bad
```

---

## ✅ Best Practices

1. **Automate Everything Possible**
   - Training pipelines
   - Testing
   - Deployment
   - Monitoring
   - Alerting

2. **Version Control Everything**
   - Code (Git)
   - Data (DVC, Delta Lake)
   - Models (Model Registry)
   - Configurations

3. **Test Like Code**
   - Data quality tests
   - Model quality tests
   - Integration tests
   - Canary deployments

4. **Monitor Continuously**
   - Model performance metrics
   - System performance (latency, error rate)
   - Data drift
   - Concept drift (ground truth changes)

5. **Fast Feedback Loops**
   - Quick iteration (automated pipelines)
   - Rapid deployment (CI/CD)
   - Quick rollback (if issues)

6. **Documentation**
   - Why model was built (problem statement)
   - How to train (pipeline steps)
   - Limitations (when not to use)
   - Owner & contact info

7. **Security & Privacy**
   - Restrict model access (API keys)
   - Audit trail (who deployed what)
   - Data privacy (PII handling)
   - Model explainability (regulatory)

8. **Cross-Functional Communication**
   - Regular sync between data science, engineering, ops
   - Shared metrics & goals
   - Clear ownership

---

## ✨ Key Takeaways

1. **MLOps Definition**: DevOps applied to ML workflows for reproducible, reliable, scalable systems

2. **Why It Matters**: 95% of ML code is infrastructure, not model training

3. **ML Lifecycle**: Ideation → Development → Training → Validation → Deployment → Monitoring → Retraining (cycle)

4. **Reproducibility**: Same input, same code → same model (critical for debugging, collaboration)

5. **Automation**: Minimal manual steps = fewer errors, faster iteration

6. **Version Control**: Track code, data, models - enables rollback, reproducibility

7. **Testing**: Data quality, model quality, integration tests before production

8. **Monitoring**: Production tracking of performance, system metrics, drift detection

9. **Deployment Strategies**: Shadow, canary, blue-green reduce risk of bad deployments

10. **Data Drift**: Input distribution changes - must detect and retrain

11. **Tools**: MLflow (tracking), Kubernetes (serving), Airflow (orchestration), monitoring stack

12. **Maturity Levels**: Progress from manual (Level 0) to fully automated (Level 3)

---

[← Back to MLOps](./README.md)
