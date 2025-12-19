# CI/CD for ML (Continuous Integration/Continuous Deployment)

## 📚 Overview

**CI/CD for ML** = Automated testing, building, and deployment of ML systems.

Traditional software has CI/CD. ML needs CI/CD too, but with additional complexity:
- Testing code
- Testing data
- Testing model quality
- Managing model artifacts
- Retraining automation

### The Problem Without CI/CD

**Manual ML Deployment:**
```
Data Scientist develops model
    ↓
Data Scientist saves .pkl file
    ↓
Data Scientist emails file to Engineer
    ↓
Engineer manually updates code
    ↓
Engineer manually deploys
    ↓
Oops, wrong version deployed (human error)
    ↓
Rollback manual
    ↓
Data lost, revenue impact
```

**Issues:**
- ✗ Manual steps = error-prone
- ✗ No reproducibility (which code version? which data?)
- ✗ No testing (deploy bad model accidentally)
- ✗ Slow iteration (days to deploy)
- ✗ No audit trail (who deployed what?)

### With CI/CD for ML

```
Data Scientist pushes code to Git
    ↓ (Automatic)
Tests run (unit, data quality, model quality)
    ↓
Training pipeline runs
    ↓
Model metrics computed
    ↓
Model compared to baseline
    ↓
If better: Model registered
    ↓
Canary deployment (5% traffic)
    ↓
Monitor metrics (latency, accuracy)
    ↓
If good: Promote to 100%
    ↓
If bad: Automatic rollback
```

**Benefits:**
- ✓ Automated (minimal manual steps)
- ✓ Fast iteration (hours instead of days)
- ✓ Safe (testing prevents bad deploys)
- ✓ Reproducible (track every version)
- ✓ Audit trail (who changed what)
- ✓ Rollback easy (one command)

---

## 🔀 CI/CD Pipeline Stages

### 1. Code Commit (Trigger)

**Developer pushes code to Git:**

```
Developer: git push origin feature/new-features
    ↓
GitHub receives commit
    ↓
Webhook triggers CI pipeline
    ↓
CI/CD system starts tests
```

### 2. Continuous Integration (CI)

**Automated testing phase:**

```
┌─────────────────────────────────────┐
│ Code Quality Checks                 │
├─────────────────────────────────────┤
│ ✓ Linting (code style)              │
│ ✓ Type checking                     │
│ ✓ Security scanning                 │
│ ✓ Unit tests                        │
└─────────────────────────────────────┘
         ↓ (All pass?)
┌─────────────────────────────────────┐
│ Data Quality Checks                 │
├─────────────────────────────────────┤
│ ✓ Missing values check              │
│ ✓ Schema validation                 │
│ ✓ Outlier detection                 │
│ ✓ Data drift check                  │
└─────────────────────────────────────┘
         ↓ (All pass?)
┌─────────────────────────────────────┐
│ Model Quality Checks                │
├─────────────────────────────────────┤
│ ✓ Model trains successfully         │
│ ✓ Accuracy > threshold (85%)        │
│ ✓ Model size reasonable             │
│ ✓ Training time < limit             │
│ ✓ No data leakage                   │
└─────────────────────────────────────┘
         ↓ (All pass?)
┌─────────────────────────────────────┐
│ Integration Tests                   │
├─────────────────────────────────────┤
│ ✓ Model loads correctly             │
│ ✓ Inference works                   │
│ ✓ API responds correctly            │
│ ✓ Database connections work         │
└─────────────────────────────────────┘
```

**If any test fails → Notify developer, don't continue**

### 3. Build & Package

**Create production artifact:**

```
Build Stage:
├─ Compile code
├─ Install dependencies
├─ Create Docker image
└─ Push to registry (Docker Hub, ECR)

Artifact: Docker image ready for deployment
```

### 4. Continuous Deployment (CD)

**Automated deployment:**

```
┌─────────────────────────────────────┐
│ Deploy to Staging                   │
├─────────────────────────────────────┤
│ Run smoke tests                     │
│ Check basic functionality           │
└─────────────────────────────────────┘
         ↓ (Pass?)
┌─────────────────────────────────────┐
│ Deploy to Production (Canary)       │
├─────────────────────────────────────┤
│ Route 5% traffic to new model       │
│ Monitor metrics (latency, accuracy) │
│ Monitor error rate                  │
└─────────────────────────────────────┘
         ↓ (Stable for 30 min?)
┌─────────────────────────────────────┐
│ Promote to 100%                     │
├─────────────────────────────────────┤
│ Route all traffic to new model      │
│ Continue monitoring                 │
└─────────────────────────────────────┘
```

**If issues detected → Automatic rollback**

---

## 🧪 Testing Strategy for ML

### Unit Tests (Code)

**Test individual functions:**

```python
import unittest

def preprocess_features(X):
    """Preprocess input features"""
    X = X.fillna(0)  # Missing values
    X = (X - X.mean()) / X.std()  # Standardize
    return X

class TestPreprocessing(unittest.TestCase):
    def test_missing_values_handled(self):
        """Test that missing values are filled"""
        X = pd.DataFrame({'a': [1, np.nan, 3]})
        X_processed = preprocess_features(X)
        assert X_processed.isnull().sum() == 0
    
    def test_standardization(self):
        """Test that features are standardized"""
        X = pd.DataFrame({'a': [1, 2, 3, 4, 5]})
        X_processed = preprocess_features(X)
        assert np.abs(X_processed.mean()) < 1e-10
        assert np.abs(X_processed.std() - 1.0) < 1e-10
    
    def test_shape_preserved(self):
        """Test that shape is unchanged"""
        X = pd.DataFrame(np.random.randn(100, 10))
        X_processed = preprocess_features(X)
        assert X_processed.shape == X.shape

if __name__ == '__main__':
    unittest.main()
```

### Data Quality Tests

**Validate input data:**

```python
def validate_data(df):
    """Data quality checks"""
    
    # Check schema
    assert df.shape[1] == 10, f'Expected 10 features, got {df.shape[1]}'
    
    # Check required columns
    required_cols = ['age', 'income', 'purchase_history']
    assert all(col in df.columns for col in required_cols)
    
    # Check data types
    assert df['age'].dtype in [int, float], 'Age must be numeric'
    
    # Check missing values
    missing_pct = df.isnull().sum() / len(df)
    assert all(missing_pct < 0.10), f'Missing values > 10%: {missing_pct}'
    
    # Check value ranges
    assert (df['age'] >= 18).all() and (df['age'] <= 120).all()
    
    # Check for duplicates
    assert df.duplicated().sum() < len(df) * 0.01, 'Duplicates > 1%'
    
    # Check data drift (compare to training)
    training_mean = 35.2
    current_mean = df['age'].mean()
    assert abs(current_mean - training_mean) < 5, f'Data drift: mean age {current_mean}'
    
    return True

# Run before training
try:
    validate_data(training_data)
    print('✓ Data validation passed')
except AssertionError as e:
    print(f'✗ Data validation failed: {e}')
    sys.exit(1)
```

### Model Quality Tests

**Validate model performance:**

```python
def validate_model(model, X_test, y_test):
    """Model quality checks"""
    
    predictions = model.predict(X_test)
    
    # Check accuracy threshold
    accuracy = (predictions == y_test).mean()
    assert accuracy > 0.85, f'Accuracy {accuracy} below 0.85 threshold'
    
    # Check AUC threshold
    probabilities = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, probabilities)
    assert auc > 0.80, f'AUC {auc} below 0.80 threshold'
    
    # Check F1 score
    f1 = f1_score(y_test, predictions)
    assert f1 > 0.75, f'F1 {f1} below 0.75 threshold'
    
    # Check model fairness (similar accuracy across groups)
    for group in df['demographic'].unique():
        group_mask = df[df['demographic'] == group].index
        group_acc = (predictions[group_mask] == y_test[group_mask]).mean()
        assert group_acc > 0.80, f'Accuracy for {group} is {group_acc}'
    
    # Check prediction latency (inference time)
    import time
    start = time.time()
    for _ in range(100):
        model.predict(X_test[:10])
    latency = (time.time() - start) / 100 * 1000  # ms
    assert latency < 50, f'Inference latency {latency}ms > 50ms'
    
    return True

# CI/CD would run this after training
if not validate_model(new_model, X_test, y_test):
    print('Model validation failed, not deploying')
    sys.exit(1)
```

### Regression Tests (vs Baseline)

**Compare new model to current model:**

```python
def compare_to_baseline(new_model, baseline_model, X_test, y_test):
    """Ensure new model is better than current"""
    
    new_predictions = new_model.predict(X_test)
    baseline_predictions = baseline_model.predict(X_test)
    
    # New model accuracy
    new_accuracy = (new_predictions == y_test).mean()
    
    # Baseline accuracy
    baseline_accuracy = (baseline_predictions == y_test).mean()
    
    # New must be at least as good
    assert new_accuracy >= baseline_accuracy * 0.99, \
        f'New accuracy {new_accuracy} < baseline {baseline_accuracy}'
    
    # Preferably better
    if new_accuracy > baseline_accuracy:
        improvement = (new_accuracy - baseline_accuracy) / baseline_accuracy * 100
        print(f'✓ New model {improvement:.2f}% better than baseline')
    else:
        print(f'⚠ New model same as baseline')
    
    # Check no data leakage
    # (ensure features are available at prediction time)
    assert all(col in training_cols for col in new_model.feature_names_in_)
    
    return True
```

### Integration Tests

**Test full pipeline:**

```python
def integration_test():
    """Test entire ML pipeline"""
    
    # Load data
    X, y = load_data()
    assert len(X) > 0, 'No data loaded'
    
    # Preprocess
    X_processed = preprocess(X)
    assert X_processed.shape[0] == X.shape[0], 'Samples lost in preprocessing'
    
    # Train
    model = train_model(X_processed, y)
    assert model is not None, 'Model training failed'
    
    # Evaluate
    metrics = evaluate(model, X_test, y_test)
    assert metrics['accuracy'] > 0.85, 'Model accuracy too low'
    
    # Save
    save_model(model, 'test_model.pkl')
    assert os.path.exists('test_model.pkl'), 'Model save failed'
    
    # Load
    loaded_model = load_model('test_model.pkl')
    assert loaded_model is not None, 'Model load failed'
    
    # Inference
    predictions = loaded_model.predict(X_test[:10])
    assert predictions.shape[0] == 10, 'Inference shape mismatch'
    
    print('✓ Integration tests passed')
    return True
```

---

## 🔨 CI/CD Tools & Platforms

### GitHub Actions

**Free CI/CD integrated with GitHub:**

```yaml
name: ML Pipeline

# Trigger on push to main
on:
  push:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    
    steps:
    # Checkout code
    - uses: actions/checkout@v2
    
    # Setup Python
    - uses: actions/setup-python@v2
      with:
        python-version: '3.9'
    
    # Install dependencies
    - name: Install dependencies
      run: |
        pip install -r requirements.txt
        pip install pytest
    
    # Run linting
    - name: Run linting
      run: |
        pylint *.py
        black --check .
    
    # Run unit tests
    - name: Run unit tests
      run: pytest tests/ -v
    
    # Data quality checks
    - name: Data quality checks
      run: python scripts/validate_data.py
    
    # Train model
    - name: Train model
      run: python train.py
    
    # Test model quality
    - name: Test model quality
      run: python test_model.py
    
    # Build Docker image
    - name: Build Docker image
      run: |
        docker build -t recommendation-model:${{ github.sha }} .
        docker tag recommendation-model:${{ github.sha }} recommendation-model:latest
    
    # Push to Docker Registry
    - name: Push to Docker Hub
      run: |
        echo ${{ secrets.DOCKER_PASSWORD }} | docker login -u ${{ secrets.DOCKER_USERNAME }} --password-stdin
        docker push recommendation-model:${{ github.sha }}
    
    # Deploy to staging
    - name: Deploy to staging
      run: |
        kubectl set image deployment/recommendation recommendation-model=recommendation-model:${{ github.sha }} --namespace=staging
    
    # Run smoke tests
    - name: Smoke tests
      run: |
        curl -X POST http://staging-api.example.com/predict -d '{"features": [1,2,3]}'
    
    # Deploy to production (canary)
    - name: Deploy canary
      run: |
        kubectl set image deployment/recommendation recommendation-model=recommendation-model:${{ github.sha }} --namespace=production
        sleep 300  # Wait 5 minutes
        python scripts/check_canary_metrics.py
```

### GitLab CI

**Enterprise CI/CD with GitLab:**

```yaml
stages:
  - test
  - build
  - deploy-staging
  - deploy-production

variables:
  DOCKER_REGISTRY: registry.gitlab.com
  MODEL_NAME: recommendation-model

test:
  stage: test
  image: python:3.9
  script:
    - pip install -r requirements.txt
    - pytest tests/ -v
    - python scripts/validate_data.py
    - python train.py
    - python test_model.py
  artifacts:
    paths:
      - model.pkl
      - metrics.json
    reports:
      junit: test-results.xml

build:
  stage: build
  image: docker:20.10.0
  services:
    - docker:20.10.0-dind
  script:
    - docker build -t $DOCKER_REGISTRY/$MODEL_NAME:$CI_COMMIT_SHA .
    - docker push $DOCKER_REGISTRY/$MODEL_NAME:$CI_COMMIT_SHA
  only:
    - main

deploy-staging:
  stage: deploy-staging
  image: bitnami/kubectl:latest
  script:
    - kubectl set image deployment/recommendation recommendation=$DOCKER_REGISTRY/$MODEL_NAME:$CI_COMMIT_SHA --namespace=staging
  only:
    - main

deploy-production-canary:
  stage: deploy-production
  image: bitnami/kubectl:latest
  script:
    - kubectl set image deployment/recommendation recommendation=$DOCKER_REGISTRY/$MODEL_NAME:$CI_COMMIT_SHA --namespace=production
  when: manual  # Require approval
  only:
    - main
```

### Jenkins

**Traditional CI/CD system:**

```groovy
pipeline {
    agent any
    
    stages {
        stage('Checkout') {
            steps {
                git branch: 'main', url: 'https://github.com/company/ml-repo.git'
            }
        }
        
        stage('Test') {
            steps {
                sh '''
                    pip install -r requirements.txt
                    pytest tests/ -v --junit-xml=test-results.xml
                    python scripts/validate_data.py
                '''
            }
        }
        
        stage('Train') {
            steps {
                sh '''
                    python train.py --output model.pkl
                '''
            }
        }
        
        stage('Evaluate') {
            steps {
                sh '''
                    python evaluate.py --model model.pkl
                '''
            }
        }
        
        stage('Build Docker') {
            steps {
                script {
                    sh '''
                        docker build -t recommendation-model:${BUILD_NUMBER} .
                        docker tag recommendation-model:${BUILD_NUMBER} recommendation-model:latest
                    '''
                }
            }
        }
        
        stage('Push Image') {
            steps {
                sh '''
                    docker login -u $DOCKER_USER -p $DOCKER_PASS
                    docker push recommendation-model:${BUILD_NUMBER}
                '''
            }
        }
        
        stage('Deploy Staging') {
            steps {
                sh '''
                    kubectl set image deployment/recommendation recommendation=recommendation-model:${BUILD_NUMBER} --namespace=staging
                    sleep 60
                    python scripts/smoke_tests.py
                '''
            }
        }
        
        stage('Deploy Production') {
            steps {
                input message: 'Deploy to production?'
                sh '''
                    kubectl set image deployment/recommendation recommendation=recommendation-model:${BUILD_NUMBER} --namespace=production
                '''
            }
        }
    }
    
    post {
        always {
            junit 'test-results.xml'
            archiveArtifacts artifacts: 'model.pkl,metrics.json'
        }
    }
}
```

---

## 📋 ML-Specific CI/CD Considerations

### Model Versioning

**Track model lineage:**

```python
# Save model with metadata
import json
from datetime import datetime

model_metadata = {
    'version': '2.3',
    'git_commit': '3f7a2b1c9d8e',
    'git_branch': 'main',
    'created_at': datetime.now().isoformat(),
    'training_data_version': 'v1.2.3',
    'features_used': ['age', 'income', 'purchase_history'],
    'model_type': 'RandomForest',
    'hyperparameters': {
        'n_estimators': 100,
        'max_depth': 10,
        'min_samples_split': 5
    },
    'metrics': {
        'accuracy': 0.876,
        'auc': 0.91,
        'f1': 0.87
    },
    'training_time_seconds': 245.3,
    'model_size_mb': 15.2
}

# Save model + metadata
joblib.dump(model, 'models/v2.3/model.pkl')
with open('models/v2.3/metadata.json', 'w') as f:
    json.dump(model_metadata, f)
```

### Feature Engineering in CI/CD

**Ensure consistent features:**

```python
# features.py (feature engineering code)

def engineer_features(raw_data):
    """Feature engineering pipeline"""
    
    features = raw_data.copy()
    
    # Feature 1: User age groups
    features['age_group'] = pd.cut(raw_data['age'], bins=[0, 20, 35, 50, 65, 120])
    
    # Feature 2: Purchase frequency
    features['purchase_freq'] = raw_data['num_purchases'] / raw_data['days_since_signup']
    
    # Feature 3: Recency
    features['days_since_purchase'] = (datetime.now() - raw_data['last_purchase']).dt.days
    
    return features

# CI/CD test: Features consistent
def test_features_consistent():
    """Ensure features are reproducible"""
    
    # Load same data twice
    data1 = load_data()
    data2 = load_data()
    
    # Engineer features
    features1 = engineer_features(data1)
    features2 = engineer_features(data2)
    
    # Should be identical
    assert features1.equals(features2)
    
    # Check for NaN in important features
    assert not features1['purchase_freq'].isnull().any()
    
    # Check ranges
    assert features1['age_group'].nunique() == 5
```

### Artifact Management

**Store model versions:**

```python
# Model Registry (MLflow example)

import mlflow

# Log model during training
with mlflow.start_run():
    # Train model
    model = train()
    
    # Log parameters
    mlflow.log_params(hyperparameters)
    
    # Log metrics
    mlflow.log_metrics(metrics)
    
    # Log model
    mlflow.sklearn.log_model(model, 'model')
    
    # Log artifacts
    mlflow.log_artifact('data_profile.json')
    
    # Register model
    mlflow.register_model(...)

# Later: Load from registry
model = mlflow.pyfunc.load_model('models:/recommendation/production')
```

---

## 🔄 Retraining Automation

### Trigger-Based Retraining

```python
# Scheduled retraining (daily)
from apscheduler.schedulers.background import BackgroundScheduler

def retrain_job():
    """Scheduled retraining task"""
    
    # Load new data since last train
    new_data = load_data(since_date='1_day_ago')
    
    # Validate data quality
    if not validate_data(new_data):
        alert_slack('Data quality issues, skipping retrain')
        return
    
    # Train new model
    new_model = train_model(new_data)
    
    # Validate new model
    if not validate_model(new_model):
        alert_slack('New model quality issues, not deploying')
        return
    
    # Compare to current model
    current_model = load_current_model()
    if evaluate(new_model) < evaluate(current_model) * 0.99:
        alert_slack('New model worse than current, not deploying')
        return
    
    # Deploy
    deploy_model(new_model, canary=True)

# Schedule
scheduler = BackgroundScheduler()
scheduler.add_job(retrain_job, 'cron', hour=2, minute=0)  # 2 AM daily
scheduler.start()
```

### Drift-Triggered Retraining

```python
def monitor_and_retrain():
    """Monitor for drift, retrain if detected"""
    
    current_data = get_data(days=1)
    training_data = get_training_data()
    
    # Detect drift
    psi = compute_psi(training_data, current_data)
    
    if psi > 0.25:  # Significant drift
        alert_slack(f'Data drift detected (PSI={psi}), triggering retrain')
        
        # Retrain
        new_model = train_model(current_data)
        
        if validate_model(new_model):
            deploy_model(new_model)
```

---

## 💡 Interview Questions

### Conceptual Questions

**1. Why is CI/CD important for ML systems?**

*Good Answer:*
"CI/CD automates testing, building, and deployment of ML systems. Critical for production ML.

Without CI/CD (Manual):
```
Data scientist develops model (notebook)
    ↓
Saves .pkl file
    ↓
Email to engineer
    ↓
Engineer manually deploys
    ↓
Something goes wrong? No tests caught it
    ↓
Manual rollback (risky, slow)
```

Problems:
- ✗ Human error (manual steps)
- ✗ No testing (bad models deploy)
- ✗ Reproducibility issues (which version?)
- ✗ Slow iteration (days per release)
- ✗ No audit trail

With CI/CD (Automated):
```
Data scientist: git push
    ↓ (Automatic)
Code tests run
    ↓
Data quality checks
    ↓
Model trains
    ↓
Model validation (accuracy > 85%?)
    ↓
Compared to baseline
    ↓
Docker image built
    ↓
Deployed to staging
    ↓
Smoke tests
    ↓
Canary deployment (5% traffic)
    ↓
Monitor for 30 min
    ↓
If good: Promote to 100%
    ↓
If bad: Automatic rollback
```

Benefits:
- ✓ Automated (fewer human errors)
- ✓ Fast (hours instead of days)
- ✓ Safe (tests catch issues)
- ✓ Reproducible (track every version)
- ✓ Audit trail (full history)
- ✓ Confidence (deploy with certainty)

ML-specific:
- Not just code testing
- Also data quality testing
- Model quality testing
- Retraining automation
- Artifact versioning"

**2. What tests should be part of an ML CI/CD pipeline?**

*Good Answer:*
"Multiple layers of testing:

1. **Code Quality Tests:**
   - Linting (code style: pylint, flake8)
   - Type checking (mypy)
   - Security scanning (bandit)
   - Unit tests (individual functions)

2. **Data Quality Tests:**
   - Schema validation (right columns?)
   - Missing value checks (< 5%?)
   - Outlier detection
   - Data drift detection (PSI)
   - Duplicates check
   - Value range validation

3. **Model Quality Tests:**
   - Accuracy threshold (> 85%)
   - AUC threshold (> 0.80)
   - F1 score threshold
   - Training time limit (< 1 hour?)
   - Model size reasonable
   - No data leakage
   - Fairness across groups

4. **Regression Tests:**
   - New model better than baseline?
   - At least 99% as good
   - If significantly better, deploy
   - If worse, reject

5. **Integration Tests:**
   - Full pipeline end-to-end
   - Data → Train → Evaluate → Save → Load → Predict
   - No errors at any step

6. **System Tests:**
   - Inference latency (< 50ms?)
   - Throughput (1000 req/sec?)
   - Error rate (< 1%)
   - Model loads without errors

Example pipeline:
```
Code push
    ↓
Linting + unit tests ✓ (code quality)
    ↓
Data validation ✓ (data quality)
    ↓
Train model ✓ (can train?)
    ↓
Accuracy > 85% ✓ (model quality)
    ✓ Better than baseline?
    ↓
Compare to current model ✓ (regression test)
    ↓
Build Docker image ✓ (artifact)
    ↓
Deploy to staging ✓ (integration test)
    ↓
Smoke tests ✓ (basic functionality)
    ↓
Deploy to production (canary) ✓ (production readiness)

If any test fails → Stop, notify developer
If all pass → Deploy automatically
```

Key insight: ML needs more testing than traditional software because:
- Data quality issues → Bad predictions
- Model degradation → Silent failure
- Need to ensure not just correctness, but also performance"

**3. Describe the difference between CI and CD.**

*Good Answer:*
"CI (Continuous Integration) and CD (Continuous Deployment) are different but complementary:

**Continuous Integration (CI):**
- Automatically run tests on every code commit
- Ensure code quality
- Catch bugs early
- Provide fast feedback
- Make sure all tests pass before merging

Process:
```
Developer: git push
    ↓
Automatically:
- Run unit tests
- Run data quality tests
- Run model tests
- Run integration tests
    ↓
If all pass: ✓ Can merge
If any fail: ✗ Developer must fix
```

Benefits:
- Early bug detection
- Code quality maintained
- Merge confidence
- Fast feedback loop

**Continuous Deployment (CD):**
- Automatically deploy to production
- Fully automated release pipeline
- If tests pass, deploy automatically
- No manual approval steps

Process:
```
Code passes CI tests
    ↓
Build Docker image
    ↓
Deploy to staging
    ↓
Run smoke tests
    ↓
Deploy to production (canary)
    ↓
Monitor metrics
    ↓
If stable: Promote to 100%
If issues: Automatic rollback
```

Benefits:
- Faster releases
- Fewer manual steps = fewer errors
- More frequent deployments (daily)
- Faster feedback from users

**Continuous Delivery (related but different):**
- Ready to deploy but requires approval
- Manual button press to deploy
- More control, less automation

Comparison:

| Stage | CI | Delivery | Deployment |
|-------|----|----|---------|
| Test | Automated | Automated | Automated |
| Build | Automated | Automated | Automated |
| Deploy to Staging | Automated | Automated | Automated |
| Deploy to Prod | - | Manual approval | Automated |
| Risk | Low | Medium | Medium |
| Frequency | Every commit | Daily/weekly | Many times/day |

ML-specific:
- CI: Test data quality, model accuracy
- CD: Automatic retraining, model deployment
- Essential for production ML systems"

**4. How would you structure a retraining pipeline?**

*Good Answer:*
"Automated retraining pipeline triggered by schedule or drift:

Triggers:

1. **Time-based (Daily):**
   - 2 AM every day
   - Incorporate yesterday's data
   - Even if metrics good (stay current)

2. **Performance-based:**
   - Accuracy drops below 85%
   - Drift detected (PSI > 0.25)
   - Error rate increases

3. **Data-based:**
   - New data available (weekly)
   - Significant data change
   - New feature available

Pipeline Steps:

```
1. Data Loading
   └─ Load all training data (updated)

2. Data Validation
   ├─ Check schema
   ├─ Check missing values
   ├─ Check outliers
   └─ Abort if validation fails

3. Feature Engineering
   └─ Apply same transformations as original

4. Model Training
   ├─ Train on full data
   ├─ Split into train/val
   └─ Track training time

5. Model Evaluation
   ├─ Compute accuracy
   ├─ Compute AUC
   ├─ Check fairness
   └─ Abort if accuracy < 85%

6. Comparison to Baseline
   ├─ Load current production model
   ├─ Compare metrics
   └─ Abort if new model worse

7. Artifact Management
   ├─ Save model
   ├─ Save metadata
   ├─ Register in model registry
   └─ Version everything

8. Deployment
   ├─ Deploy to staging
   ├─ Run smoke tests
   ├─ Deploy canary (5%)
   ├─ Monitor for 30 min
   └─ Promote to 100% if stable

9. Monitoring & Rollback
   ├─ Track accuracy
   ├─ Track latency
   └─ Rollback if issues
```

Implementation:

```python
def retrain_pipeline():
    # 1. Load data
    data = load_training_data()
    
    # 2. Validate
    if not validate_data(data):
        alert('Data validation failed')
        return False
    
    # 3. Feature engineering
    X = engineer_features(data)
    y = data['target']
    
    # 4. Split
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    
    # 5. Train
    new_model = train_model(X_train, y_train)
    
    # 6. Evaluate
    accuracy = evaluate(new_model, X_test, y_test)
    if accuracy < 0.85:
        alert(f'Accuracy {accuracy} too low')
        return False
    
    # 7. Compare
    current_model = load_current_model()
    if evaluate(new_model) < evaluate(current_model) * 0.99:
        alert('New model worse')
        return False
    
    # 8. Save
    save_model(new_model, version='v2.4')
    register_model('v2.4')
    
    # 9. Deploy
    deploy_model('v2.4', canary=True)
    monitor_deployment()

# Schedule
schedule.every().day.at('02:00').do(retrain_pipeline)
```

Key aspects:
- Automated (no manual steps)
- Versioned (track every model)
- Safe (tests prevent bad models)
- Monitored (quick rollback if issues)
- Reproducible (same data → same model)"

### Implementation Questions

**5. Write a GitHub Actions workflow for ML CI/CD.**

*Good Answer:*
```yaml
name: ML CI/CD Pipeline

on:
  push:
    branches: [main, develop]
  schedule:
    - cron: '0 2 * * *'  # Daily at 2 AM (retraining)

env:
  REGISTRY: ghcr.io
  IMAGE_NAME: recommendation-model

jobs:
  # Code quality and tests
  test:
    runs-on: ubuntu-latest
    
    steps:
    - uses: actions/checkout@v3
    
    - name: Set up Python
      uses: actions/setup-python@v4
      with:
        python-version: '3.9'
        cache: 'pip'
    
    - name: Install dependencies
      run: |
        pip install -r requirements.txt
        pip install pytest pytest-cov pylint black mypy
    
    - name: Lint with pylint
      run: pylint src/ --exit-zero
    
    - name: Type check with mypy
      run: mypy src/ --ignore-missing-imports
    
    - name: Format check with black
      run: black --check src/
    
    - name: Run unit tests
      run: |
        pytest tests/unit/ -v --cov=src --cov-report=xml
    
    - name: Upload coverage
      uses: codecov/codecov-action@v3
      with:
        files: ./coverage.xml
  
  # Data quality
  data-quality:
    runs-on: ubuntu-latest
    
    steps:
    - uses: actions/checkout@v3
    
    - name: Set up Python
      uses: actions/setup-python@v4
      with:
        python-version: '3.9'
    
    - name: Install dependencies
      run: pip install -r requirements.txt
    
    - name: Validate training data
      run: python scripts/validate_data.py
    
    - name: Check data drift
      run: python scripts/check_drift.py
  
  # Train and evaluate
  train:
    runs-on: ubuntu-latest
    needs: [test, data-quality]
    
    steps:
    - uses: actions/checkout@v3
    
    - name: Set up Python
      uses: actions/setup-python@v4
      with:
        python-version: '3.9'
    
    - name: Install dependencies
      run: pip install -r requirements.txt
    
    - name: Train model
      run: python train.py --output model.pkl --log-metrics
    
    - name: Validate model quality
      run: python validate_model.py --model model.pkl
    
    - name: Compare to baseline
      run: python compare_to_baseline.py --model model.pkl
    
    - name: Upload model artifact
      uses: actions/upload-artifact@v3
      with:
        name: trained-model
        path: model.pkl
    
    - name: Upload metrics
      uses: actions/upload-artifact@v3
      with:
        name: metrics
        path: metrics.json
  
  # Build and push Docker image
  build:
    runs-on: ubuntu-latest
    needs: train
    
    permissions:
      contents: read
      packages: write
    
    steps:
    - uses: actions/checkout@v3
    
    - name: Download model
      uses: actions/download-artifact@v3
      with:
        name: trained-model
    
    - name: Set up Docker Buildx
      uses: docker/setup-buildx-action@v2
    
    - name: Log in to Container Registry
      uses: docker/login-action@v2
      with:
        registry: ${{ env.REGISTRY }}
        username: ${{ github.actor }}
        password: ${{ secrets.GITHUB_TOKEN }}
    
    - name: Build and push Docker image
      uses: docker/build-push-action@v4
      with:
        context: .
        push: true
        tags: |
          ${{ env.REGISTRY }}/${{ github.repository }}/${{ env.IMAGE_NAME }}:${{ github.sha }}
          ${{ env.REGISTRY }}/${{ github.repository }}/${{ env.IMAGE_NAME }}:latest
        cache-from: type=registry
        cache-to: type=inline
  
  # Deploy to staging
  deploy-staging:
    runs-on: ubuntu-latest
    needs: build
    
    steps:
    - uses: actions/checkout@v3
    
    - name: Configure kubectl
      uses: azure/setup-kubectl@v3
      with:
        version: 'latest'
    
    - name: Deploy to staging
      run: |
        kubectl set image deployment/recommendation \
          recommendation=${{ env.REGISTRY }}/${{ github.repository }}/${{ env.IMAGE_NAME }}:${{ github.sha }} \
          --namespace=staging \
          --kubeconfig=${{ secrets.KUBECONFIG }}
    
    - name: Wait for rollout
      run: |
        kubectl rollout status deployment/recommendation \
          --namespace=staging \
          --kubeconfig=${{ secrets.KUBECONFIG }} \
          --timeout=5m
    
    - name: Run smoke tests
      run: python scripts/smoke_tests.py --url https://staging-api.example.com
  
  # Deploy to production (canary)
  deploy-production-canary:
    runs-on: ubuntu-latest
    needs: deploy-staging
    if: github.ref == 'refs/heads/main'
    
    steps:
    - uses: actions/checkout@v3
    
    - name: Configure kubectl
      uses: azure/setup-kubectl@v3
    
    - name: Deploy canary (5% traffic)
      run: |
        kubectl patch vs recommendation -p \
          '{"spec":{"http":[{"route":[{"destination":{"host":"recommendation-v2-3"},"weight":5},{"destination":{"host":"recommendation-current"},"weight":95}]}]}}' \
          --namespace=production \
          --kubeconfig=${{ secrets.KUBECONFIG }}
    
    - name: Monitor canary (30 min)
      run: |
        for i in {1..6}; do
          sleep 300  # 5 min
          python scripts/check_canary_metrics.py
        done
    
    - name: Promote to 100%
      if: success()
      run: |
        kubectl patch vs recommendation -p \
          '{"spec":{"http":[{"route":[{"destination":{"host":"recommendation-v2-3"},"weight":100}]}]}}' \
          --namespace=production \
          --kubeconfig=${{ secrets.KUBECONFIG }}
    
    - name: Rollback on failure
      if: failure()
      run: |
        kubectl patch vs recommendation -p \
          '{"spec":{"http":[{"route":[{"destination":{"host":"recommendation-current"},"weight":100}]}]}}' \
          --namespace=production \
          --kubeconfig=${{ secrets.KUBECONFIG }}
        echo "Rolled back due to canary issues"
```

---

## ✅ Best Practices

1. **Automate Everything**
   - Testing
   - Building
   - Deployment
   - Retraining

2. **Multiple Test Layers**
   - Code tests (unit, integration)
   - Data tests (quality, drift)
   - Model tests (accuracy, fairness)
   - System tests (latency, throughput)

3. **Safe Deployments**
   - Shadow first (test offline)
   - Canary next (5% traffic)
   - Monitor carefully
   - Easy rollback

4. **Version Everything**
   - Code (Git)
   - Data (DVC, Delta Lake)
   - Models (Model Registry)
   - Features (Feature Store)

5. **Fast Feedback**
   - Run tests quickly
   - Parallel execution
   - Quick alerts if issues
   - Iterate fast

6. **Audit Trail**
   - Log all deployments
   - Track model versions
   - Document decisions
   - Compliance ready

7. **Monitoring**
   - During CI: test results
   - During CD: deployment progress
   - After deploy: production metrics

8. **Reproducibility**
   - Same code → same model
   - Docker for consistency
   - Version dependencies
   - Document process

---

## ✨ Key Takeaways

1. **CI/CD Definition**: Automated testing, building, deployment of ML systems

2. **Why Important**: Safe, fast, reproducible, auditable deployments

3. **Test Layers**: Code, data quality, model quality, integration, system tests

4. **Deployment Stages**: Trigger → Build → Test → Staging → Canary → Production

5. **Safe Deployments**: Shadow (test offline) → Canary (5% traffic) → Promote (100%)

6. **Automation**: Minimal manual steps, fewer errors, faster iteration

7. **Versioning**: Track code, data, models, features - enable rollback

8. **Retraining**: Automated on schedule or drift detection

9. **Tools**: GitHub Actions, GitLab CI, Jenkins for automation

10. **Artifact Management**: Model registry for versioning and tracking

11. **Monitoring**: During and after deployment to catch issues

12. **Best Practice**: Treat ML like software - rigorous testing, safe deployment, continuous monitoring

---

[← Back to MLOps](./README.md)
