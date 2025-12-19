# Model Monitoring

## 📚 Overview

**Model Monitoring** = Continuous observation of ML models in production to detect issues early.

### Why It's Critical

**The Silent Failure Problem:**
- Model degrades silently (no alerts)
- Predictions become inaccurate
- Users affected before you notice
- Cost: Revenue loss, reputation damage

**Example:**
```
Recommendation Model Deployed
├─ Week 1: 92% accuracy, all good
├─ Week 2: 90% accuracy (small drop)
├─ Week 3: 85% accuracy (significant degradation)
├─ Week 4: 78% accuracy (CRITICAL!)
└─ Nobody noticed until Week 4 (lost revenue)

With monitoring: Alert at Week 2 → Investigate → Fix
```

### Monitoring Layers

```
┌─────────────────────────────────────┐
│ Model Performance Metrics           │
│ (Accuracy, AUC, F1, RMSE)          │
└──────────────┬──────────────────────┘
               │
┌──────────────▼──────────────────────┐
│ System Metrics                      │
│ (Latency, Throughput, Error Rate)  │
└──────────────┬──────────────────────┘
               │
┌──────────────▼──────────────────────┐
│ Data Quality Metrics                │
│ (Missing values, Outliers, Drift)   │
└──────────────┬──────────────────────┘
               │
┌──────────────▼──────────────────────┐
│ Business Metrics                    │
│ (Revenue, CTR, Engagement)          │
└─────────────────────────────────────┘
```

---

## 📊 Model Performance Metrics

### Real-Time Tracking

**During Inference:**

```python
from datetime import datetime
import json

def log_prediction(user_id, prediction, confidence, latency, model_version):
    """Log every prediction for monitoring"""
    
    log_entry = {
        'timestamp': datetime.now().isoformat(),
        'user_id': user_id,
        'prediction': prediction,
        'confidence': confidence,
        'latency_ms': latency,
        'model_version': model_version
    }
    
    # Send to logging service (ELK, Datadog, etc)
    logger.info(json.dumps(log_entry))
```

### Daily Batch Evaluation

**Compare Predictions vs Actual Outcomes:**

```python
def compute_daily_metrics():
    """Compute accuracy metrics daily"""
    
    # Get yesterday's predictions
    predictions = get_predictions(date='yesterday')
    
    # Get actual outcomes (ground truth)
    actual = get_actual_outcomes(date='yesterday')
    
    # Compute metrics
    accuracy = (predictions == actual).mean()
    precision = true_positives / (true_positives + false_positives)
    recall = true_positives / (true_positives + false_negatives)
    f1 = 2 * (precision * recall) / (precision + recall)
    auc = compute_auc(predictions, actual)
    
    # Log metrics
    metrics = {
        'date': 'yesterday',
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc
    }
    
    save_metrics(metrics)
    
    # Alert if degraded
    if accuracy < 0.85:  # Threshold
        alert_slack(f'Accuracy degraded: {accuracy}')
    
    return metrics
```

### Tracking by Segment

**Performance varies by user type:**

```python
def compute_metrics_by_segment():
    """Compute metrics for different user segments"""
    
    predictions = get_predictions()
    outcomes = get_actual_outcomes()
    user_segments = get_user_segments()  # premium, free, new, etc
    
    for segment in user_segments:
        mask = user_segments == segment
        segment_predictions = predictions[mask]
        segment_outcomes = outcomes[mask]
        
        accuracy = (segment_predictions == segment_outcomes).mean()
        
        metrics[segment] = {
            'accuracy': accuracy,
            'sample_size': len(segment_predictions)
        }
    
    # Check for fairness issues
    max_accuracy = max([m['accuracy'] for m in metrics.values()])
    min_accuracy = min([m['accuracy'] for m in metrics.values()])
    
    if max_accuracy - min_accuracy > 0.10:  # 10% difference
        alert('Fairness issue: High variance across segments')

# Example results:
metrics = {
    'premium_users': {'accuracy': 0.92, 'sample_size': 5000},
    'free_users': {'accuracy': 0.78, 'sample_size': 50000},  # ← Problem!
    'new_users': {'accuracy': 0.70, 'sample_size': 2000}     # ← Problem!
}
```

### Confidence Calibration

**Predictions should be well-calibrated:**

```python
def check_calibration():
    """
    If model predicts probability 0.8, actual label should be 1
    about 80% of the time
    """
    
    predictions_prob = get_prediction_probabilities()
    actual = get_actual_outcomes()
    
    # Bin predictions by confidence
    bins = [0.0, 0.1, 0.2, ..., 0.9, 1.0]
    
    for i, (lower, upper) in enumerate(zip(bins[:-1], bins[1:])):
        mask = (predictions_prob >= lower) & (predictions_prob < upper)
        
        if mask.sum() > 0:
            actual_positive_rate = actual[mask].mean()
            expected_positive_rate = (lower + upper) / 2
            
            calibration_error = abs(actual_positive_rate - expected_positive_rate)
            
            print(f'Bin {lower}-{upper}: Expected {expected_positive_rate:.2f}, Actual {actual_positive_rate:.2f}, Error {calibration_error:.2f}')
    
    # Plot calibration curve
    # If straight line → well-calibrated
    # If curved → needs recalibration
```

---

## 🔀 Data Drift Detection

**Data Drift** = Input distribution changed from training data.

### Why It Matters

**Model Performance Depends on Data Distribution:**

```
Training Data (July):
- Age: avg 35, range 18-70
- Income: avg $50K, range $20K-$200K
- Device: 70% mobile, 30% desktop

Production Data (December):
- Age: avg 28 (younger shoppers), range 15-80
- Income: avg $80K (holiday spending), range $10K-$500K
- Device: 85% mobile (app usage)

Result: Distribution changed → Model accuracy drops
```

### Detection Methods

#### 1. Statistical Tests

**Kolmogorov-Smirnov (KS) Test:**

```python
from scipy.stats import ks_2samp

def detect_drift_ks(train_feature, current_feature):
    """
    Null hypothesis: Features from same distribution
    If p-value < 0.05: Reject null → Distributions differ
    """
    
    statistic, p_value = ks_2samp(train_feature, current_feature)
    
    if p_value < 0.05:
        return True, f'Drift detected (p={p_value:.4f})'
    else:
        return False, f'No significant drift (p={p_value:.4f})'

# Example:
train_age = [25, 30, 35, 40, 45]  # Training
current_age = [20, 22, 24, 26, 28]  # Current (younger!)

is_drift, message = detect_drift_ks(train_age, current_age)
# Output: is_drift=True, 'Drift detected (p=0.0001)'
```

#### 2. Population Stability Index (PSI)

**Measures magnitude of distribution shift:**

$$PSI = \sum_{i=1}^{n} \left( \frac{\text{Current}\%_i - \text{Expected}\%_i}{\text{Expected}\%_i} \right) \times \ln\left( \frac{\text{Current}\%_i}{\text{Expected}\%_i} \right)$$

**Interpretation:**
- PSI < 0.10: No significant change
- PSI 0.10-0.25: Small shift (monitor)
- PSI 0.25-0.35: Moderate shift (investigate)
- PSI > 0.35: Large shift (retrain immediately)

```python
def compute_psi(expected, current, buckets=10):
    """Compute Population Stability Index"""
    
    # Bin data
    breakpoints = np.percentile(expected, np.linspace(0, 100, buckets + 1))
    breakpoints[0] = expected.min() - 1
    breakpoints[-1] = expected.max() + 1
    
    expected_counts = np.histogram(expected, breakpoints)[0]
    current_counts = np.histogram(current, breakpoints)[0]
    
    # Convert to percentages
    expected_pcts = expected_counts / expected_counts.sum()
    current_pcts = current_counts / current_counts.sum()
    
    # Compute PSI
    psi = 0
    for exp, curr in zip(expected_pcts, current_pcts):
        if curr > 0:  # Avoid log(0)
            psi += (curr - exp) * np.log(curr / exp)
    
    return psi

# Example:
training_age = np.random.normal(35, 10, 10000)  # Mean 35
current_age = np.random.normal(28, 12, 10000)   # Mean 28 (different!)

psi = compute_psi(training_age, current_age)
print(f'PSI: {psi:.4f}')  # PSI: 0.18 (small shift, monitor)
```

#### 3. Visualization

**Plot distributions to see what changed:**

```python
import matplotlib.pyplot as plt

def visualize_drift(train_feature, current_feature, feature_name):
    """Compare distributions visually"""
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Histogram
    axes[0].hist(train_feature, bins=30, alpha=0.5, label='Training')
    axes[0].hist(current_feature, bins=30, alpha=0.5, label='Current')
    axes[0].set_xlabel(feature_name)
    axes[0].set_ylabel('Frequency')
    axes[0].legend()
    axes[0].set_title('Distribution Comparison')
    
    # Quantile plot
    quantiles = np.linspace(0, 1, 11)
    train_q = np.quantile(train_feature, quantiles)
    current_q = np.quantile(current_feature, quantiles)
    
    axes[1].plot(quantiles, train_q, marker='o', label='Training')
    axes[1].plot(quantiles, current_q, marker='s', label='Current')
    axes[1].set_xlabel('Quantile')
    axes[1].set_ylabel('Value')
    axes[1].legend()
    axes[1].set_title('Quantile Comparison')
    
    plt.tight_layout()
    plt.show()
```

### Handling Detected Drift

```python
def handle_drift():
    """Response when drift detected"""
    
    # Step 1: Alert
    alert_slack('Data drift detected!')
    logger.warning('Drift detected in user_age feature')
    
    # Step 2: Pause auto-deployment (don't automatically deploy new models)
    pause_auto_deployment()
    
    # Step 3: Investigate root cause
    drift_analysis = analyze_drift()
    # Example: Age distribution shifted (younger users)
    # Root cause: Marketing campaign targeting young users
    
    # Step 4: Decide action
    if drift_is_seasonal():
        # Expected (holiday, summer): Continue monitoring
        logger.info('Seasonal drift, no action needed')
    elif drift_is_permanent():
        # Permanent shift: Retrain model
        trigger_retraining()
        logger.info('Permanent drift, triggered retraining')
    else:
        # Temporary: Monitor closely
        increase_monitoring_frequency()
```

---

## 📈 Concept Drift & Prediction Drift

### Concept Drift

**Relationship between features and target changed.**

```
Training: Click recommendations → 40% CTR
Production (1 month later): Click recommendations → 20% CTR

Same features, different outcome
→ User behavior changed (concept drift)
```

**Detection:**

```python
def detect_concept_drift():
    """
    If P(Y|X) changed but P(X) same → concept drift
    """
    
    # Get old vs new predictions for same users
    old_predictions = get_predictions(date='3_months_ago')
    new_predictions = get_predictions(date='today')
    actual = get_actual_outcomes(date='today')
    
    # Compare accuracy
    old_accuracy = (old_predictions == actual).mean()
    new_accuracy = (new_predictions == actual).mean()
    
    if new_accuracy < old_accuracy * 0.95:  # 5% drop
        return True, f'Accuracy dropped from {old_accuracy} to {new_accuracy}'
    else:
        return False, 'No significant concept drift'
```

### Prediction Drift

**Model output distribution changed.**

```python
def detect_prediction_drift():
    """
    If distribution of predictions changed
    """
    
    old_predictions = get_predictions(date='1_month_ago')
    new_predictions = get_predictions(date='today')
    
    # Compare distributions
    old_mean = old_predictions.mean()
    new_mean = new_predictions.mean()
    
    old_std = old_predictions.std()
    new_std = new_predictions.std()
    
    print(f'Old: mean={old_mean:.3f}, std={old_std:.3f}')
    print(f'New: mean={new_mean:.3f}, std={new_std:.3f}')
    
    # If significantly different
    if abs(new_mean - old_mean) > 0.1:
        return True, 'Prediction distribution shifted'
```

---

## 🚨 Alerting Strategy

### Alert Thresholds

**Define what warrants alerting:**

```python
class MonitoringThresholds:
    # Accuracy metrics
    ACCURACY_THRESHOLD = 0.85
    AUC_THRESHOLD = 0.80
    F1_THRESHOLD = 0.75
    
    # System metrics
    LATENCY_P99_MS = 100  # 99th percentile latency
    ERROR_RATE_PERCENT = 1.0
    
    # Data quality
    MISSING_VALUE_PERCENT = 5.0
    OUTLIER_PERCENT = 2.0
    
    # Drift detection
    PSI_THRESHOLD = 0.25
    KS_P_VALUE = 0.05

def check_thresholds(metrics):
    """Check if any metric violated threshold"""
    
    alerts = []
    
    if metrics['accuracy'] < ACCURACY_THRESHOLD:
        alerts.append(f'Accuracy below {ACCURACY_THRESHOLD}: {metrics["accuracy"]:.3f}')
    
    if metrics['latency_p99'] > LATENCY_P99_MS:
        alerts.append(f'Latency p99 above {LATENCY_P99_MS}ms: {metrics["latency_p99"]}ms')
    
    if metrics['error_rate'] > ERROR_RATE_PERCENT:
        alerts.append(f'Error rate above {ERROR_RATE_PERCENT}%: {metrics["error_rate"]:.2f}%')
    
    return alerts
```

### Alert Routing

**Different alerts to different teams:**

```python
def route_alert(alert_type, severity):
    """Send alert to appropriate team"""
    
    if severity == 'critical':
        page_on_call_engineer()  # Immediate notification
    
    if alert_type == 'accuracy':
        notify_data_scientists()  # ML team
    elif alert_type == 'latency':
        notify_ml_engineers()     # Infrastructure team
    elif alert_type == 'drift':
        notify_data_scientists()  # Investigation team
    elif alert_type == 'errors':
        notify_on_call()          # On-call engineer
    
    # Log all alerts
    log_alert(alert_type, severity, message)

# Example alert chain:
# 1. Accuracy drops below 85% → Alert data scientists
# 2. Data scientists: Investigate root cause
# 3. If drift detected: Trigger automated retraining
# 4. If retraining succeeds: Deploy new model
# 5. If retraining fails: Escalate to on-call engineer
```

---

## 📉 Key Metrics to Monitor

### Classification Models

```python
def monitor_classification_model():
    """Track classification-specific metrics"""
    
    predictions = get_predictions()
    actual = get_actual_outcomes()
    probabilities = get_prediction_probabilities()
    
    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(actual, predictions).ravel()
    
    metrics = {
        # Accuracy
        'accuracy': (tp + tn) / (tp + tn + fp + fn),
        
        # Precision (avoid false positives)
        'precision': tp / (tp + fp) if (tp + fp) > 0 else 0,
        
        # Recall (avoid false negatives)
        'recall': tp / (tp + fn) if (tp + fn) > 0 else 0,
        
        # F1 (harmonic mean)
        'f1': 2 * (precision * recall) / (precision + recall),
        
        # ROC-AUC
        'auc': roc_auc_score(actual, probabilities),
        
        # Class balance
        'class_distribution': actual.value_counts().to_dict(),
        
        # Calibration (are probabilities well-calibrated?)
        'calibration_error': compute_calibration_error(probabilities, actual)
    }
    
    return metrics
```

### Regression Models

```python
def monitor_regression_model():
    """Track regression-specific metrics"""
    
    predictions = get_predictions()
    actual = get_actual_outcomes()
    
    errors = actual - predictions
    
    metrics = {
        # Mean Squared Error
        'mse': (errors ** 2).mean(),
        
        # Root Mean Squared Error
        'rmse': np.sqrt((errors ** 2).mean()),
        
        # Mean Absolute Error
        'mae': np.abs(errors).mean(),
        
        # Mean Absolute Percentage Error
        'mape': np.abs(errors / actual).mean() * 100,
        
        # R-squared
        'r2': 1 - (np.sum(errors ** 2) / np.sum((actual - actual.mean()) ** 2)),
        
        # Bias (systematic over/underestimation)
        'bias': errors.mean(),
        
        # Error percentiles
        'error_p50': np.percentile(errors, 50),
        'error_p95': np.percentile(errors, 95),
        'error_p99': np.percentile(errors, 99),
    }
    
    return metrics
```

### System Metrics

```python
def monitor_system_metrics():
    """Track inference system performance"""
    
    metrics = {
        # Latency
        'latency_p50': 45,      # median
        'latency_p95': 85,
        'latency_p99': 120,     # 99th percentile (important!)
        
        # Throughput
        'requests_per_second': 1200,
        'peak_rps': 5000,
        
        # Errors
        'error_rate_percent': 0.5,
        'timeout_rate': 0.1,
        
        # Resource usage
        'cpu_utilization': 65,
        'memory_utilization': 75,
        'gpu_utilization': 80,
        
        # Availability
        'uptime_percent': 99.95,
        'incidents_24h': 1
    }
    
    return metrics
```

---

## 🛠️ Monitoring Tools

### Prometheus + Grafana

**Metrics Collection & Visualization:**

```python
from prometheus_client import Counter, Histogram, Gauge
import time

# Define metrics
prediction_count = Counter(
    'model_predictions_total',
    'Total predictions',
    ['model_version', 'status']
)

prediction_latency = Histogram(
    'model_prediction_latency_seconds',
    'Prediction latency',
    buckets=(0.01, 0.05, 0.1, 0.5, 1.0)
)

model_accuracy = Gauge(
    'model_accuracy',
    'Daily model accuracy'
)

data_drift_psi = Gauge(
    'data_drift_psi',
    'Data drift PSI score',
    ['feature']
)

# Track metrics during inference
@app.post('/predict')
def predict(request):
    start = time.time()
    
    try:
        prediction = model.predict(request.features)
        
        latency = time.time() - start
        prediction_count.labels(model_version='v2.3', status='success').inc()
        prediction_latency.observe(latency)
        
        return prediction
    except Exception as e:
        prediction_count.labels(model_version='v2.3', status='error').inc()
        raise

# Update daily metrics
def daily_metrics_job():
    accuracy = compute_daily_accuracy()
    model_accuracy.set(accuracy)
    
    for feature in features:
        psi = compute_psi(feature)
        data_drift_psi.labels(feature=feature).set(psi)
```

**Grafana Dashboard:**
```
Dashboard: Model Monitoring

Panels:
├─ Accuracy (Daily)
├─ AUC / F1 Score
├─ Latency (p50, p95, p99)
├─ Error Rate (%)
├─ Throughput (RPS)
├─ Data Drift PSI
├─ Model Errors (Pie: by type)
└─ System Resources (CPU, Memory)
```

### ELK Stack (Elasticsearch, Logstash, Kibana)

**Log-based monitoring:**

```python
import logging
from pythonjsonlogger import jsonlogger

# JSON logging for ELK
logger = logging.getLogger()
handler = logging.StreamHandler()
formatter = jsonlogger.JsonFormatter()
handler.setFormatter(formatter)
logger.addHandler(handler)

# Log structured data
logger.info({
    'event': 'prediction',
    'user_id': 123,
    'prediction': 0.85,
    'confidence': 0.92,
    'latency_ms': 45,
    'model_version': 'v2.3',
    'timestamp': datetime.now().isoformat()
})

# In Kibana, can filter/search:
# - All predictions for user 123
# - Predictions with latency > 100ms
# - Error predictions
# - Predictions by model version
```

---

## 💡 Interview Questions

### Conceptual Questions

**1. Why is monitoring important for ML models?**

*Good Answer:*
"Monitoring is critical because ML models can fail silently:

Silent Failure Problem:
- Model accuracy degrades unnoticed
- Users get bad predictions
- No alerts until damage done
- Cost: Revenue loss, reputation damage

Example:
```
Week 1: Model accuracy 92% ✓
Week 2: Model accuracy 90% (small drop, unnoticed)
Week 3: Model accuracy 85% (significant degradation)
Week 4: Model accuracy 78% (CRITICAL!)
   → Users complain, company loses revenue
```

With monitoring:
```
Week 1: Accuracy 92% ✓
Week 2: Accuracy 90% (Alert triggered!)
    → Investigate root cause
    → Retrain model
    → Deploy new model
    → Back to 91% accuracy
    → Users unaffected
```

Key insights:
1. Models degrade (data drift, concept drift)
2. Need continuous monitoring
3. Automated alerts minimize impact
4. Proactive retraining prevents user impact

Monitoring covers:
- Model performance (accuracy, AUC)
- System performance (latency, error rate)
- Data quality (missing values, outliers)
- Data drift detection
- Business metrics (revenue, engagement)

Why Python scientists don't get this:
- Research: Train model, get 95% accuracy → Done
- Production: Model needs 24/7 monitoring, alerting, retraining
- 95% of work is infrastructure, not accuracy"

**2. Explain data drift and how to detect it.**

*Good Answer:*
"Data Drift = Input distribution changed from training data.

Why it happens:
- User behavior changes over time
- Seasonality (holidays, weather)
- New user segments (marketing expansion)
- System changes (website redesign)
- Economic changes

Impact:
- Model trained on old distribution
- New data outside training distribution
- Predictions become unreliable
- Silent accuracy degradation

Example:
```
Training (July):
- Users: avg age 35, income $50K
- Devices: 70% mobile, 30% desktop

Production (December - Holiday):
- Users: avg age 28 (younger), income $80K (gift buying)
- Devices: 85% mobile (more app usage)

Result: Model trained on July patterns fails on December data
```

Detection Methods:

1. **Statistical Tests (KS test):**
```python
from scipy.stats import ks_2samp

statistic, p_value = ks_2samp(train_feature, current_feature)

if p_value < 0.05:
    print('Drift detected: distributions significantly differ')
```

2. **Population Stability Index (PSI):**
```
PSI = Σ (Current% - Expected%) × ln(Current% / Expected%)

PSI < 0.1:   No drift
PSI 0.1-0.25: Small drift (monitor)
PSI > 0.25:   Significant drift (retrain!)
```

3. **Visualization:**
- Plot distributions side-by-side
- Quantile comparison
- Easy to see if shifted

Handling Drift:

1. Alert data scientists
2. Investigate root cause
   - Seasonal? (expected, monitor)
   - Permanent? (unexpected, investigate)
   - Temporary? (blip, revert)
3. Decide action
   - Retrain on new data
   - Adjust thresholds
   - Collect more data

Key insight: Drift ≠ Always bad
- Seasonal drift: Expected, normal
- Permanent drift: System changed, must retrain
- Temporary drift: Blip, monitor closely"

**3. What's the difference between data drift and concept drift?**

*Good Answer:*
"Data Drift vs Concept Drift:

Data Drift (Covariate Shift):
- P(X) changed, but P(Y|X) stayed same
- Input distribution changed
- But relationship between input and output same

Example:
```
Training: Age feature: Normal(35, 10)
Current: Age feature: Normal(28, 12) ← Different distribution!

But: Older age still means same likelihood of purchase
```

Impact:
- Can cause accuracy issues
- But often fixable with retraining on new data

Concept Drift (Target Shift):
- P(X) same, but P(Y|X) changed
- Input distribution unchanged
- But relationship between input and output changed

Example:
```
Training: If user_clicks_ad → 40% purchase (behavior)
Current: If user_clicks_ad → 20% purchase (behavior changed!)

Same users, different behavior
```

Impact:
- Even with perfect features, predictions wrong
- More serious than data drift
- Hard to detect (X looks same)

Comparison:

| Aspect | Data Drift | Concept Drift |
|--------|-----------|---------------|
| What changed | P(X) | P(Y\|X) |
| Root cause | New users, seasonality | User behavior change |
| Detection | Statistical tests | Accuracy drop |
| Example | Younger users | Lower CTR for same actions |
| Solution | Retrain on new data | Investigate behavior change |
| Severity | Medium | High |

Real-world example:
```
COVID-19 impact on e-commerce:
- Data Drift: User demographics changed (more home delivery orders)
- Concept Drift: Purchase behavior changed (different products, frequencies)

Solution: Both retraining and domain expertise needed
```

Detection:
- Data drift: Easy (statistical tests)
- Concept drift: Hard (need actual outcomes, accuracy tracking)"

**4. Describe a complete monitoring dashboard for a production ML model.**

*Good Answer:*
"Production monitoring covers 4 layers:

Layer 1: Model Performance
```
Daily Metrics (updated once/day):
├─ Accuracy: 87.3% (target: >85%) ✓
├─ Precision: 0.89 (avoid false positives)
├─ Recall: 0.85 (avoid false negatives)
├─ F1 Score: 0.87
├─ AUC-ROC: 0.91
└─ Calibration Error: 0.02

Trends (over 30 days):
├─ Accuracy chart (trend up/down?)
├─ AUC trend (stable?)
├─ Per-segment accuracy (fairness check)
└─ Alerts: If accuracy < 85% → Alert
```

Layer 2: System Performance
```
Real-time Metrics (updated continuously):
├─ Latency
│  ├─ p50: 45ms
│  ├─ p95: 85ms
│  └─ p99: 120ms (alert if > 150ms)
├─ Throughput: 1200 RPS (peak: 5000)
├─ Error Rate: 0.5% (alert if > 1%)
└─ Uptime: 99.95% (alert if < 99.9%)

Resource Usage:
├─ CPU: 65% (alert if > 85%)
├─ Memory: 75% (alert if > 90%)
├─ GPU: 80% (if using GPU)
└─ Disk: 40%
```

Layer 3: Data Quality
```
Daily Checks:
├─ Missing Values: 0.2% (alert if > 1%)
├─ Outliers: 0.5% (alert if > 2%)
├─ New Categories: None (alert if found)
├─ Data Drift
│  ├─ Feature A: PSI = 0.08 (no drift)
│  ├─ Feature B: PSI = 0.22 (monitor)
│  ├─ Feature C: PSI = 0.31 (ALERT!)
│  └─ Overall: PSI = 0.18
└─ Concept Drift: None (monitoring)
```

Layer 4: Business Metrics
```
Daily Updates:
├─ CTR (Click-through rate): 3.2% (up from 3.0% last week)
├─ Conversion Rate: 2.1%
├─ Revenue Impact: +$10K from model
├─ User Engagement: +4.5 min average
└─ Fairness: Accuracy within 5% across all user segments
```

Dashboard Layout:
```
┌─────────────────────────────────────────────┐
│  Model: Recommendation v2.3  | Last Updated: 5m ago │
├─────────────────────────────────────────────┤
│  [Accuracy: 87.3%] [AUC: 0.91]              │
│  [Latency p99: 120ms] [Error: 0.5%]         │
├─────────────────────────────────────────────┤
│  ALERTS (3)                                 │
│  🔴 Data Drift: Feature C PSI = 0.31        │
│  🟡 Latency: p99 trending up (120ms)        │
│  🟢 No critical issues                      │
├─────────────────────────────────────────────┤
│  30-Day Trends                              │
│  Accuracy: ↗ (improving) from 84% to 87%    │
│  Latency:  ↗ (degrading) from 100 to 120ms  │
│  Drift:    ↗ (increasing) PSI rising        │
├─────────────────────────────────────────────┤
│  Segment Performance                        │
│  Premium Users: 89% accuracy (↑)            │
│  Free Users: 85% accuracy (stable)          │
│  New Users: 78% accuracy (↓ concern)        │
└─────────────────────────────────────────────┘
```

Alert Rules:
```
CRITICAL ALERTS:
- Accuracy < 80% → Page on-call
- Error rate > 5% → Page on-call
- Data drift PSI > 0.35 → Alert data scientist
- Latency p99 > 200ms → Alert ops

WARNING ALERTS:
- Accuracy 80-85% → Notify data scientists
- Error rate 1-5% → Notify ops
- Data drift PSI 0.25-0.35 → Monitor
- Latency p99 > 150ms → Monitor

Actions:
- Critical: Immediate investigation
- Warning: Scheduled investigation
- Monitor: Trend tracking
```

Alert Routing:
```
Accuracy degraded → Data Scientists
  → Investigate root cause
  → Check for data drift
  → Retrain if needed

Latency increased → ML Engineers
  → Check resource usage
  → Optimize model
  → Scale if needed

Data drift → Data Scientists + Data Engineers
  → Investigate cause
  → Collect more data
  → Retrain pipeline

Errors increased → On-call + ML Engineers
  → Check logs
  → Rollback if bad deploy
  → Fix immediately
```"

### Implementation Questions

**5. Implement daily accuracy monitoring with alerting.**

*Good Answer:*
```python
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import json

class ModelMonitor:
    def __init__(self, model_name, accuracy_threshold=0.85):
        self.model_name = model_name
        self.accuracy_threshold = accuracy_threshold
        self.metrics_history = []
    
    def compute_daily_metrics(self, date='yesterday'):
        """Compute accuracy metrics for a specific date"""
        
        # Get predictions and outcomes
        predictions = self.get_predictions(date)
        actual = self.get_actual_outcomes(date)
        
        if len(predictions) == 0:
            print(f'No predictions found for {date}')
            return None
        
        # Compute metrics
        metrics = {
            'date': date,
            'timestamp': datetime.now().isoformat(),
            'sample_size': len(predictions),
            'accuracy': accuracy_score(actual, predictions),
            'precision': precision_score(actual, predictions, average='weighted'),
            'recall': recall_score(actual, predictions, average='weighted'),
            'f1': f1_score(actual, predictions, average='weighted'),
        }
        
        # Store history
        self.metrics_history.append(metrics)
        
        return metrics
    
    def check_alerts(self, metrics):
        """Check if metrics violated thresholds"""
        
        alerts = []
        
        # Accuracy check
        if metrics['accuracy'] < self.accuracy_threshold:
            alerts.append({
                'severity': 'critical' if metrics['accuracy'] < 0.80 else 'warning',
                'metric': 'accuracy',
                'value': metrics['accuracy'],
                'threshold': self.accuracy_threshold,
                'message': f"Accuracy {metrics['accuracy']:.3f} below threshold {self.accuracy_threshold}"
            })
        
        # Check degradation (compare to previous day)
        if len(self.metrics_history) > 1:
            prev_accuracy = self.metrics_history[-2]['accuracy']
            accuracy_drop = prev_accuracy - metrics['accuracy']
            
            if accuracy_drop > 0.05:  # 5% drop
                alerts.append({
                    'severity': 'warning',
                    'metric': 'accuracy_trend',
                    'value': accuracy_drop,
                    'message': f'Accuracy dropped {accuracy_drop:.3f} from previous day'
                })
        
        return alerts
    
    def generate_report(self, metrics, alerts):
        """Generate monitoring report"""
        
        report = f"""
═══════════════════════════════════════════════════════
Model Monitoring Report: {self.model_name}
Date: {metrics['date']}
═══════════════════════════════════════════════════════

Metrics:
├─ Sample Size: {metrics['sample_size']:,} predictions
├─ Accuracy: {metrics['accuracy']:.4f} (target: {self.accuracy_threshold})
├─ Precision: {metrics['precision']:.4f}
├─ Recall: {metrics['recall']:.4f}
└─ F1 Score: {metrics['f1']:.4f}

Alerts: {len(alerts)} {'🔴' if alerts else '🟢'}
"""
        
        for alert in alerts:
            severity_icon = '🔴' if alert['severity'] == 'critical' else '🟡'
            report += f"\n{severity_icon} [{alert['severity'].upper()}] {alert['message']}"
        
        if alerts:
            report += "\n\nRecommended Actions:"
            report += "\n- Investigate root cause of degradation"
            report += "\n- Check for data drift"
            report += "\n- Trigger retraining if needed"
        
        return report
    
    def send_alert(self, alerts):
        """Send alerts to monitoring system"""
        
        if not alerts:
            return
        
        # Slack notification
        critical_alerts = [a for a in alerts if a['severity'] == 'critical']
        warning_alerts = [a for a in alerts if a['severity'] == 'warning']
        
        if critical_alerts:
            self.notify_slack(f'🔴 CRITICAL: {len(critical_alerts)} alert(s) for {self.model_name}')
            self.page_on_call()
        
        if warning_alerts:
            self.notify_slack(f'🟡 WARNING: {len(warning_alerts)} alert(s) for {self.model_name}')
            self.notify_data_scientists()
    
    def run_daily_check(self, date='yesterday'):
        """Run complete daily monitoring"""
        
        print(f'Running daily check for {date}...')
        
        # Compute metrics
        metrics = self.compute_daily_metrics(date)
        if metrics is None:
            return
        
        # Check thresholds
        alerts = self.check_alerts(metrics)
        
        # Generate report
        report = self.generate_report(metrics, alerts)
        print(report)
        
        # Send alerts
        self.send_alert(alerts)
        
        # Log to monitoring system
        self.log_metrics(metrics)
        
        return metrics, alerts
    
    def get_predictions(self, date):
        """Get predictions from database"""
        query = f"""
            SELECT prediction, actual_outcome
            FROM predictions
            WHERE DATE(timestamp) = DATE('{date}')
        """
        # Execute query, return results
        pass
    
    def get_actual_outcomes(self, date):
        """Get actual outcomes (ground truth)"""
        pass
    
    def notify_slack(self, message):
        """Send Slack notification"""
        pass
    
    def page_on_call(self):
        """Page on-call engineer"""
        pass
    
    def notify_data_scientists(self):
        """Notify data science team"""
        pass
    
    def log_metrics(self, metrics):
        """Log metrics to monitoring system"""
        pass

# Usage
monitor = ModelMonitor('recommendation_model', accuracy_threshold=0.85)

# Run daily (scheduled via cron/airflow)
metrics, alerts = monitor.run_daily_check(date='yesterday')

# Example output:
# ═══════════════════════════════════════════════════════
# Model Monitoring Report: recommendation_model
# Date: 2024-01-15
# ═══════════════════════════════════════════════════════
# 
# Metrics:
# ├─ Sample Size: 1,234,567 predictions
# ├─ Accuracy: 0.8623 (target: 0.85)
# ├─ Precision: 0.8701
# ├─ Recall: 0.8545
# └─ F1 Score: 0.8622
# 
# Alerts: 0 🟢
```

**6. Implement data drift detection with PSI.**

*Good Answer:*
```python
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
import matplotlib.pyplot as plt

class DriftDetector:
    def __init__(self, psi_threshold=0.25):
        self.psi_threshold = psi_threshold
        self.training_data = None
    
    def compute_psi(self, expected, current, buckets=10):
        """
        Compute Population Stability Index
        
        PSI < 0.1: No change
        PSI 0.1-0.25: Small shift
        PSI > 0.25: Significant shift (retrain!)
        """
        
        # Handle edge cases
        expected = np.asarray(expected).flatten()
        current = np.asarray(current).flatten()
        
        # Define breakpoints
        breakpoints = np.percentile(expected, np.linspace(0, 100, buckets + 1))
        breakpoints[0] = expected.min() - 1
        breakpoints[-1] = expected.max() + 1
        
        # Compute histograms
        expected_counts = np.histogram(expected, breakpoints)[0]
        current_counts = np.histogram(current, breakpoints)[0]
        
        # Convert to percentages
        expected_pcts = expected_counts / expected_counts.sum()
        current_pcts = current_counts / current_counts.sum()
        
        # Compute PSI
        psi = 0
        for exp_pct, curr_pct in zip(expected_pcts, current_pcts):
            if exp_pct > 0 and curr_pct > 0:
                psi += (curr_pct - exp_pct) * np.log(curr_pct / exp_pct)
        
        return abs(psi)
    
    def detect_drift_statistical(self, feature_train, feature_current):
        """Kolmogorov-Smirnov test"""
        
        statistic, p_value = ks_2samp(feature_train, feature_current)
        
        return {
            'test': 'KS',
            'statistic': statistic,
            'p_value': p_value,
            'drift_detected': p_value < 0.05
        }
    
    def detect_drift_all_features(self, training_data, current_data):
        """Detect drift for all features"""
        
        drift_results = {}
        
        for feature in training_data.columns:
            if feature not in current_data.columns:
                continue
            
            train_feature = training_data[feature].dropna()
            current_feature = current_data[feature].dropna()
            
            # Compute PSI
            psi = self.compute_psi(train_feature, current_feature)
            
            # KS test
            ks_result = self.detect_drift_statistical(train_feature, current_feature)
            
            drift_results[feature] = {
                'psi': psi,
                'psi_drift': psi > self.psi_threshold,
                'ks_test': ks_result['drift_detected'],
                'severity': self._classify_severity(psi)
            }
        
        return drift_results
    
    def _classify_severity(self, psi):
        """Classify drift severity"""
        if psi < 0.1:
            return 'none'
        elif psi < 0.25:
            return 'small'
        elif psi < 0.35:
            return 'moderate'
        else:
            return 'large'
    
    def visualize_drift(self, feature_train, feature_current, feature_name):
        """Visualize feature distributions"""
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # Histogram
        axes[0, 0].hist(feature_train, bins=30, alpha=0.5, label='Training')
        axes[0, 0].hist(feature_current, bins=30, alpha=0.5, label='Current')
        axes[0, 0].set_xlabel(feature_name)
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].legend()
        axes[0, 0].set_title('Distribution Comparison')
        
        # CDF
        train_sorted = np.sort(feature_train)
        current_sorted = np.sort(feature_current)
        
        axes[0, 1].plot(train_sorted, np.linspace(0, 1, len(train_sorted)), label='Training')
        axes[0, 1].plot(current_sorted, np.linspace(0, 1, len(current_sorted)), label='Current')
        axes[0, 1].set_xlabel(feature_name)
        axes[0, 1].set_ylabel('CDF')
        axes[0, 1].legend()
        axes[0, 1].set_title('Cumulative Distribution')
        
        # Box plot
        axes[1, 0].boxplot([feature_train, feature_current], labels=['Training', 'Current'])
        axes[1, 0].set_ylabel(feature_name)
        axes[1, 0].set_title('Distribution Comparison')
        
        # Statistics
        axes[1, 1].axis('off')
        stats_text = f"""
Training Data:
  Mean: {feature_train.mean():.3f}
  Std: {feature_train.std():.3f}
  Min: {feature_train.min():.3f}
  Max: {feature_train.max():.3f}

Current Data:
  Mean: {feature_current.mean():.3f}
  Std: {feature_current.std():.3f}
  Min: {feature_current.min():.3f}
  Max: {feature_current.max():.3f}

Drift Analysis:
  PSI: {self.compute_psi(feature_train, feature_current):.3f}
        """
        axes[1, 1].text(0.1, 0.5, stats_text, fontfamily='monospace')
        
        plt.tight_layout()
        plt.show()
    
    def generate_drift_report(self, drift_results):
        """Generate drift monitoring report"""
        
        report = """
═══════════════════════════════════════════════════════
Data Drift Detection Report
═══════════════════════════════════════════════════════

Feature Drift Summary:
"""
        
        total_features = len(drift_results)
        drifted_features = sum(1 for r in drift_results.values() if r['psi_drift'])
        
        report += f"\nTotal Features: {total_features}"
        report += f"\nDrifted Features: {drifted_features} ({100*drifted_features/total_features:.1f}%)\n"
        
        # Group by severity
        for severity in ['large', 'moderate', 'small', 'none']:
            features = [f for f, r in drift_results.items() if r['severity'] == severity]
            if features:
                severity_icon = {'large': '🔴', 'moderate': '🟠', 'small': '🟡', 'none': '🟢'}[severity]
                report += f"\n{severity_icon} {severity.upper()}:"
                for feature in features:
                    psi = drift_results[feature]['psi']
                    report += f"\n  ├─ {feature}: PSI = {psi:.3f}"
        
        # Recommendations
        report += "\n\nRecommendations:"
        if drifted_features > 0:
            report += "\n- Investigate root cause of feature changes"
            report += "\n- Collect additional data on drifted features"
            if drifted_features > total_features * 0.5:
                report += "\n- Consider retraining model on recent data"
            report += "\n- Increase monitoring frequency"
        else:
            report += "\n- No significant drift detected"
            report += "\n- Continue regular monitoring"
        
        return report

# Usage
detector = DriftDetector(psi_threshold=0.25)

# Load data
training_data = pd.read_csv('training_data.csv')
current_data = pd.read_csv('current_data_today.csv')

# Detect drift
drift_results = detector.detect_drift_all_features(training_data, current_data)

# Generate report
report = detector.generate_drift_report(drift_results)
print(report)

# Visualize specific feature
detector.visualize_drift(
    training_data['user_age'],
    current_data['user_age'],
    'user_age'
)
```

---

## ✅ Best Practices

1. **Monitor Multiple Layers**
   - Model performance (accuracy)
   - System performance (latency, errors)
   - Data quality (drift, missing values)
   - Business impact (revenue, engagement)

2. **Automate Everything**
   - Automated metric computation
   - Automated alert generation
   - Automated report generation
   - Scheduled monitoring jobs

3. **Set Appropriate Thresholds**
   - Not too strict (false alarms)
   - Not too loose (miss real issues)
   - Different thresholds for different metrics
   - Review and adjust based on experience

4. **Alert Routing**
   - Accuracy → Data scientists
   - Latency → ML engineers
   - Errors → On-call
   - Drift → Data + Data scientists
   - Business metrics → Product team

5. **Investigate Root Cause**
   - Don't just alert, investigate
   - Check logs, metrics, data
   - Understand what changed
   - Fix the root cause, not symptom

6. **Catch Issues Early**
   - Daily checks for model accuracy
   - Weekly checks for data drift
   - Real-time monitoring for system metrics
   - Trend analysis (is metric getting worse?)

7. **Document Everything**
   - Why metrics matter
   - What threshold means
   - What action to take
   - Who to contact

8. **Continuous Improvement**
   - Review alert history
   - Were alerts actionable?
   - Were false alarms?
   - Tune thresholds over time

---

## ✨ Key Takeaways

1. **Silent Failure**: Models degrade without alerts - monitoring prevents this

2. **Multiple Layers**: Monitor performance, system, data, business metrics

3. **Data Drift**: Input distribution changes - detect with PSI, KS test

4. **Concept Drift**: Target relationship changes - detect via accuracy drop

5. **Key Metrics**: Accuracy, AUC, latency, error rate, throughput, drift

6. **Alert Thresholds**: Set appropriate, route to right team, avoid false alarms

7. **Detection Methods**: Statistical tests (KS), PSI, visualization, trend analysis

8. **Response**: Alert → Investigate → Root cause → Fix → Retrain/Deploy

9. **Tools**: Prometheus (metrics), Grafana (viz), ELK (logs), custom dashboards

10. **Automation**: Automatic metric computation, alerts, reports, scaling

11. **Drift Handling**: Monitor → Detect → Alert → Investigate → Retrain → Deploy

12. **Production Readiness**: Without monitoring, models fail silently in production

---

[← Back to MLOps](./README.md)
