# Data Management

## 📚 Overview

**Data Management** = Managing data throughout its lifecycle: collection, storage, versioning, quality, governance.

In ML, data is as important (or more important) than models.

### The Data Problem

**Research (Perfect Data):**
```python
data = load_dataset('clean_data.csv')
model = train(data)
accuracy = 0.95
```

**Production (Messy Data):**
```
Missing values: 15% of columns
Outliers: 2% of data
Schema changes: New columns appear
Data drift: Distribution shifted
Data quality: Inconsistent values
Version control: Which data version trained model v2.3?
Lineage: Where did this data come from?
Governance: Who can access sensitive data?
```

### Why Data Management Matters

**80-90% of ML project time:**
- Data collection
- Data cleaning
- Data versioning
- Data governance
- Not training models!

**Without data management:**
- ✗ Can't reproduce models (which data was used?)
- ✗ No quality assurance (bad data → bad models)
- ✗ Compliance issues (no audit trail)
- ✗ Security risks (uncontrolled access)
- ✗ Governance problems (who owns what data?)

**With data management:**
- ✓ Reproducible training (same data → same model)
- ✓ Quality assurance (validated data)
- ✓ Compliant (audit trail, access control)
- ✓ Secure (encryption, access logs)
- ✓ Governed (clear ownership, policies)

---

## 📊 Data Versioning

**Problem:** Which data version trained model v2.3?

### Git for Code, Not Data

**Why Git doesn't work for data:**
- Large files (GB) → Git slows down
- Binary files → Can't diff
- Expensive storage → Git stores all versions
- Not designed for ML workflows

**Solution:** Specialized data versioning tools.

### DVC (Data Version Control)

**Version control for data:**

```bash
# Initialize DVC in Git repo
dvc init

# Track data file
dvc add data/training_data.csv
# Creates data/training_data.csv.dvc (small text file)
# Git tracks .dvc file, not actual data

# Commit
git add data/training_data.csv.dvc
git commit -m "Add training data v1.2"

# Push data to remote storage
dvc push  # Push to S3, GCS, or local storage

# Later: Checkout specific version
git checkout main  # Switch Git branch
dvc checkout      # Download corresponding data version
```

**Workflow:**

```
┌─ Code (small) ─────────────────────────┐
│ git clone → get code                   │
└────────────────────────────────────────┘

┌─ Data (large) ─────────────────────────┐
│ dvc pull → download corresponding data │
└────────────────────────────────────────┘

Result: Code + Data version together!
```

**DVC Pipeline (Reproducible Workflows):**

```yaml
# dvc.yaml (Define data pipeline)

stages:
  prepare:
    cmd: python prepare.py
    deps:
      - prepare.py
      - data/raw.csv
    outs:
      - data/prepared.csv
  
  featurize:
    cmd: python featurize.py
    deps:
      - featurize.py
      - data/prepared.csv
    outs:
      - data/features.csv
  
  train:
    cmd: python train.py
    deps:
      - train.py
      - data/features.csv
    outs:
      - model.pkl
    metrics:
      - metrics.json:
          cache: false
```

**Run pipeline:**
```bash
# Run all stages (only recompute if dependencies changed)
dvc repro

# Output:
# Stage 'prepare': data/raw.csv changed → run
# Stage 'featurize': data/prepared.csv changed → run
# Stage 'train': data/features.csv changed → run
# Everything up to date!
```

### Delta Lake / Apache Iceberg

**Data versioning + ACID transactions:**

```python
import delta

# Write versioned data
df.write.format("delta").mode("overwrite").save("s3://data/users")

# Read specific version
df_v1 = spark.read.format("delta").option("versionAsOf", 1).load("s3://data/users")

# Time travel
df_yesterday = spark.read.format("delta").option("timestampAsOf", "2024-01-15").load("s3://data/users")

# View history
spark.sql("""
  SELECT version, timestamp, operation FROM delta.`s3://data/users` LIMIT 10
""").show()

# Rollback
spark.sql("""
  RESTORE TABLE users TO VERSION 5
""")
```

**Benefits:**
- Version history (query any past version)
- ACID transactions (consistent writes)
- Schema evolution (add/remove columns safely)
- Time travel (see data at any point in time)

---

## ✅ Data Quality

### Data Quality Framework

**What to check:**

```
┌─────────────────────────────────────────┐
│ Schema Quality                          │
├─────────────────────────────────────────┤
│ ✓ Correct columns                       │
│ ✓ Correct data types                    │
│ ✓ No extra columns                      │
└─────────────────────────────────────────┘

┌─────────────────────────────────────────┐
│ Completeness                            │
├─────────────────────────────────────────┤
│ ✓ Missing values < 5%                   │
│ ✓ All required fields present           │
│ ✓ No entirely empty rows                │
└─────────────────────────────────────────┘

┌─────────────────────────────────────────┐
│ Consistency                             │
├─────────────────────────────────────────┤
│ ✓ Values in expected range              │
│ ✓ No duplicate records                  │
│ ✓ Matching primary keys                 │
│ ✓ Referential integrity                 │
└─────────────────────────────────────────┘

┌─────────────────────────────────────────┐
│ Accuracy                                │
├─────────────────────────────────────────┤
│ ✓ Data matches source system            │
│ ✓ Correct calculations/transformations  │
│ ✓ Outliers identified                   │
└─────────────────────────────────────────┘

┌─────────────────────────────────────────┐
│ Timeliness                              │
├─────────────────────────────────────────┤
│ ✓ Data freshness < 1 day                │
│ ✓ Updates on schedule                   │
│ ✓ No stale data                         │
└─────────────────────────────────────────┘
```

### Data Quality Checks

```python
def validate_data_quality(df):
    """Comprehensive data quality validation"""
    
    # 1. Schema check
    expected_cols = ['user_id', 'age', 'income', 'purchase_amount']
    assert set(df.columns) == set(expected_cols), 'Column mismatch'
    
    assert df['age'].dtype in [int, float], 'Age must be numeric'
    assert df['income'].dtype in [int, float], 'Income must be numeric'
    
    # 2. Completeness
    missing_pct = df.isnull().sum() / len(df)
    assert all(missing_pct < 0.05), f'Missing values > 5%: {missing_pct}'
    
    # 3. Consistency - Value ranges
    assert (df['age'] >= 18).all() and (df['age'] <= 120).all(), 'Invalid age range'
    assert (df['income'] >= 0).all(), 'Negative income'
    assert (df['purchase_amount'] >= 0).all(), 'Negative purchase amount'
    
    # 4. Duplicates
    duplicates_pct = df.duplicated().sum() / len(df)
    assert duplicates_pct < 0.01, f'Duplicates > 1%: {duplicates_pct}'
    
    # 5. Outlier detection
    outliers = detect_outliers(df['income'])
    outlier_pct = len(outliers) / len(df)
    assert outlier_pct < 0.05, f'Outliers > 5%: {outlier_pct}'
    
    # 6. Distribution check (data drift)
    psi = compute_psi(df['age'], historical_mean=35)
    assert psi < 0.25, f'Potential data drift: PSI={psi}'
    
    # 7. Freshness
    latest_date = pd.to_datetime(df['date']).max()
    age_days = (datetime.now() - latest_date).days
    assert age_days < 1, f'Data stale: {age_days} days old'
    
    print('✓ All data quality checks passed')
    return True

# Example test
try:
    validate_data_quality(training_data)
except AssertionError as e:
    print(f'✗ Data quality issue: {e}')
    alert_data_engineers()
```

### Great Expectations

**Data quality testing framework:**

```python
from great_expectations import validation_engine_to_pandas
import great_expectations as ge

# Create expectation suite
context = ge.get_context()
validator = context.get_validator(
    batch_request=batch_request,
    expectation_suite_name='my_suite'
)

# Define expectations (quality rules)
validator.expect_column_to_exist('user_id')
validator.expect_column_values_to_not_be_null('user_id')
validator.expect_column_values_to_be_between('age', min_value=18, max_value=120)
validator.expect_column_values_to_be_in_set('country', ['US', 'UK', 'CA', 'AU'])
validator.expect_table_row_count_to_be_between(min_value=1000, max_value=1000000)

# Run validation
results = validator.validate()

if results['success']:
    print('✓ Data passed all quality checks')
else:
    print('✗ Data quality issues:')
    for result in results['results']:
        if not result['success']:
            print(f"  - {result['expectation_config']['expectation_type']}")
```

---

## 🔒 Data Governance

**Who can access what data, and why?**

### Access Control

```
┌─────────────────────────────────────────┐
│ Data Governance Framework                │
├─────────────────────────────────────────┤
│ 1. Data Classification                  │
│    ├─ Public (no restrictions)          │
│    ├─ Internal (employees only)         │
│    ├─ Confidential (specific teams)     │
│    └─ Restricted (executives only)      │
│                                          │
│ 2. Role-Based Access Control (RBAC)    │
│    ├─ Data Engineer: Read, Write       │
│    ├─ Data Scientist: Read only        │
│    ├─ ML Ops: Read, Deploy             │
│    └─ Analyst: Read (aggregated only)  │
│                                          │
│ 3. Attribute-Based Access (ABAC)       │
│    ├─ Can access US data if in US team │
│    ├─ Can access 2024 data if approved │
│    └─ Can access if signed contract    │
└─────────────────────────────────────────┘
```

**Implementation (SQL example):**

```sql
-- Create roles
CREATE ROLE data_scientist;
CREATE ROLE ml_engineer;

-- Grant permissions
GRANT SELECT ON database.public_data TO data_scientist;
GRANT SELECT, UPDATE ON database.features TO ml_engineer;

-- Row-level security (GDPR compliance)
CREATE ROW FILTER users_us FOR data_scientist USING (country = 'US');

-- Column-level masking (PII protection)
CREATE MASKING RULE mask_email FOR email USING (SUBSTRING(email, 1, 3) + '***');

-- User assignment
GRANT data_scientist TO user1@company.com;
GRANT ml_engineer TO user2@company.com;
```

### Data Lineage

**Track data origin and transformations:**

```
Raw Data (Production DB)
    ↓
Data Warehouse (daily ETL)
    ↓
Feature Store
    ├─ User Features (age, income)
    ├─ Product Features (category, price)
    └─ Interaction Features (clicks, purchases)
    ↓
Training Dataset (for model v2.3)
    ↓
Model Predictions
    ↓
Monitoring Dashboard
```

**Tracking:**

```python
import logging

class DataLineageTracker:
    def track_transformation(self, input_data, transformation, output_data):
        """Log data transformation for audit trail"""
        
        log_entry = {
            'timestamp': datetime.now(),
            'input_dataset': input_data.name,
            'transformation': transformation.__name__,
            'input_rows': len(input_data),
            'output_rows': len(output_data),
            'user': get_current_user(),
            'status': 'success'
        }
        
        self.log_to_db(log_entry)
        
        # Can query later: Which transformations created this dataset?
        # Which datasets were used to train model v2.3?
        # Who modified user data?

tracker = DataLineageTracker()
tracker.track_transformation(raw_data, preprocess, clean_data)
tracker.track_transformation(clean_data, feature_engineering, features)
tracker.track_transformation(features, training_split, training_data)
```

### Metadata Management

**Track data attributes:**

```python
class DataMetadata:
    """Store and manage data metadata"""
    
    def __init__(self, dataset_name):
        self.metadata = {
            'name': dataset_name,
            'created_at': datetime.now(),
            'owner': 'data_team@company.com',
            'description': 'User purchase behavior dataset',
            
            # Schema
            'schema': {
                'user_id': {'type': 'int', 'nullable': False},
                'age': {'type': 'int', 'range': [18, 120]},
                'income': {'type': 'float', 'range': [0, 1000000]},
            },
            
            # Lineage
            'lineage': {
                'source': 'production_database',
                'transformations': ['clean_nulls', 'remove_outliers'],
                'last_updated': '2024-01-15'
            },
            
            # Governance
            'governance': {
                'classification': 'confidential',
                'retention_days': 365,
                'pii_columns': ['user_id'],
                'requires_encryption': True,
                'compliance': ['GDPR', 'CCPA']
            },
            
            # Quality
            'quality': {
                'row_count': 1000000,
                'missing_values_pct': 0.3,
                'last_quality_check': '2024-01-15',
                'quality_score': 95
            }
        }
    
    def get_metadata(self):
        """Retrieve all metadata"""
        return self.metadata
    
    def update_owner(self, new_owner):
        """Transfer ownership"""
        self.metadata['owner'] = new_owner
        self.log_change('owner', new_owner)

# Usage
dataset = DataMetadata('user_purchases')
print(dataset.get_metadata())
```

---

## 🏗️ Data Architecture

### Data Warehouse vs Data Lake

| Aspect | Data Warehouse | Data Lake |
|--------|---|---|
| **Structure** | Schema-on-write (organized) | Schema-on-read (raw) |
| **Data** | Structured, clean | Structured + unstructured |
| **Latency** | Minutes to hours | Real-time possible |
| **Cost** | Higher (organized) | Lower (raw storage) |
| **Access** | SQL, BI tools | Any tool |
| **Use case** | Analytics, BI | ML, exploration |
| **Examples** | Snowflake, BigQuery | S3 + Hadoop, ADLS |

**Hybrid (Modern):**
```
┌─────────────────┐
│  Raw Data       │
│  (Data Lake)    │
│  S3, ADLS       │
└────────┬────────┘
         │
         ↓ ETL
┌─────────────────┐
│  Feature Store  │
│  Cleaned data   │
│  Ready for ML   │
└────────┬────────┘
         │
    ┌────┴────┐
    ↓         ↓
Training   Serving
Dataset    (Batch/Real-time)
```

### Feature Store

**Centralized features for consistency:**

```python
from feast import FeatureStore

fs = FeatureStore(repo_path='.')

# Define features
user_features = {
    'user_id': int,
    'avg_purchase': float,
    'days_since_signup': int,
    'num_purchases': int
}

# Training: Get historical features
training_features = fs.get_historical_features(
    entity_df=user_df,
    features=[
        'user_features:avg_purchase',
        'user_features:days_since_signup'
    ]
)

# Serving: Get real-time features
online_features = fs.get_online_features(
    features=['user_features:avg_purchase'],
    entity_rows=[{'user_id': 123}]
)

# Benefit: Training and serving use SAME features
# No feature discrepancy → consistent model behavior
```

---

## 🔄 Data Pipelines

### ETL vs ELT

**ETL (Extract, Transform, Load):**
```
Extract data from source
    ↓
Transform (clean, aggregate)
    ↓
Load to warehouse

Advantages: Data is clean before storage
Disadvantages: Transformation logic centralized, slow
```

**ELT (Extract, Load, Transform):**
```
Extract data from source
    ↓
Load to data lake (raw)
    ↓
Transform (each user transforms as needed)

Advantages: Flexible, fast load, explorable
Disadvantages: Raw data stored, duplicate transformation
```

**Modern Approach (dbt):**

```yaml
# models/staging/stg_users.sql
{{ config(materialized='table') }}

SELECT
    user_id,
    CAST(age AS INT) AS age,
    CAST(income AS FLOAT) AS income,
    UPPER(country) AS country,
    CURRENT_TIMESTAMP() AS loaded_at
FROM {{ source('raw', 'users') }}
WHERE age IS NOT NULL
```

```bash
# Run transformations
dbt run

# Test data quality
dbt test

# Generate documentation
dbt docs generate
```

---

## 💡 Interview Questions

### Conceptual Questions

**1. Why is data management important in ML?**

*Good Answer:*
"Data management is foundational to ML success. 80-90% of ML work is data-related.

Why important:

1. **Reproducibility:**
   - Which data trained model v2.3?
   - Can I reproduce same model?
   - Audit trail for compliance

Without versioning: Can't answer
With versioning: Full history, easy reproduction

2. **Quality Assurance:**
   - Bad data → Bad model
   - No QA → Silent failures

Example:
```
Training data: 1M clean records
   ↓ (Bad QA)
Production data: 1.2M records with 20% missing values
   ↓
Model accuracy drops from 92% → 78%
   ↓
Problem: Data quality, not model
```

With QA:
```
Production data arrives
    ↓
Automated validation:
- Schema check ✓
- Missing values check ✓
- Outlier detection ✓
- Data drift check ✓
    ↓
Either reject bad data or alert team

3. **Governance & Compliance:**
   - GDPR: Who accessed personal data?
   - CCPA: Can user request data deletion?
   - Audit: Track who modified what

Without governance: No audit trail, compliance violations
With governance: Full control, compliant

4. **Efficiency:**
   - Data versioning → Fast iteration
   - Feature store → No duplicate work
   - Data pipeline → Reproducible

Without: Manual recomputation, slow iteration
With: Automated, fast experiments

5. **Collaboration:**
   - Data scientist: Needs clean data
   - Data engineer: Builds pipelines
   - ML engineer: Deploys models
   - Business: Trusts data quality

Without management: Miscommunication, disputes
With management: Clear policies, coordination

Real-world impact:
- Uber: Built feature store to ensure consistency between training and serving
  → Improved model accuracy 5-10%
- Netflix: Data governance prevented GDPR violations
  → Avoided €50M fines
- Google: Data versioning enables fast ML iteration
  → 10x faster model deployment"

**2. Explain the difference between data versioning and model versioning.**

*Good Answer:*
"Both important, but serve different purposes:

**Model Versioning:**
- What: Track trained models
- Why: Know which model deployed, easy rollback
- Scope: Model artifacts only
- Change: Retraining, hyperparameter tuning

Example:
```
model_v1.pkl: Trained on 2024-01-01 data, accuracy 92%
model_v2.pkl: Trained on 2024-01-08 data, accuracy 94%
model_v3.pkl: Same data, different hyperparams, accuracy 93%

Currently deployed: model_v2.pkl
Rollback to: model_v1.pkl if v2 has issues
```

**Data Versioning:**
- What: Track data snapshots
- Why: Reproduce training, track lineage
- Scope: Data + transformations
- Change: New data, transformations, cleanup

Example:
```
data_v1.csv: Jan 1-7 data, 1M rows
data_v2.csv: Jan 8-14 data, 1.1M rows, 5% more missing values
data_v3.csv: data_v2 after cleaning, 0.5% missing values

Model v2 trained on: data_v2
Can query: model_v2 used which data version?
```

**Relationship:**

```
Model training pipeline:
    Raw data
        ↓ (DVC)
    data_v1.csv
        ↓
    Feature engineering
        ↓ (DVC)
    features_v1.csv
        ↓
    Train model
        ↓ (MLflow)
    model_v1.pkl
        ↓
    Registered in model registry
        ↓
    Deployed to production

Can trace: model_v1 ← features_v1 ← data_v1
           commit abc → deployment 123
```

**Why Both Needed:**

Without data versioning:
- Can't reproduce training
- 'Which data trained this model?' → Unknown
- Feature drift undetected

Without model versioning:
- Can't rollback bad model
- 'Which model was deployed?' → Unknown
- Deployment history lost

With both:
- Full reproducibility (data + model)
- Easy debugging (trace issue to data or code)
- Audit trail (complete lineage)

**Best Practice:**
```
Every model version associated with:
├─ Data version(s) used
├─ Feature version(s) computed
├─ Code commit SHA
├─ Hyperparameters
├─ Metrics
└─ Deployment history
```"

**3. How do you handle sensitive data (PII, GDPR)?**

*Good Answer:*
"Handling sensitive data requires governance, encryption, and compliance:

Types of sensitive data:
- PII (Personally Identifiable): email, phone, SSN, user ID
- Financial: credit card, bank account
- Health: medical records
- Location: precise geolocation

Strategies:

1. **Minimize Collection:**
   - Collect only what needed
   - Delete when no longer needed
   - Reduces risk

2. **Anonymization & Pseudonymization:**
   - Remove directly identifying info
   - Replace with pseudonyms
   - Example: user_id instead of email

```python
# Before: Identifiable
df = pd.DataFrame({
    'name': ['John', 'Jane'],
    'email': ['john@example.com', 'jane@example.com']
})

# After: Anonymized
df_anon = pd.DataFrame({
    'user_id': [1, 2],
    'age_group': ['30-40', '40-50']
})
```

3. **Encryption:**
   - At rest: Data on disk encrypted
   - In transit: Data over network encrypted
   - In use: Encrypt sensitive columns

```python
from cryptography.fernet import Fernet

key = Fernet.generate_key()
cipher = Fernet(key)

# Encrypt sensitive column
df['email_encrypted'] = df['email'].apply(
    lambda x: cipher.encrypt(x.encode())
)

# Store: Only encrypted values, secret key in vault
```

4. **Access Control:**
   - Role-based: Who can access?
   - Column-level: Hide sensitive columns
   - Row-level: Filter by region/team

```sql
-- Only PII team can access personal emails
CREATE ROLE pii_team;
GRANT SELECT ON users(email) TO pii_team;

-- Other teams only see pseudonymized IDs
GRANT SELECT ON users(user_id, age, region) TO analysts;
```

5. **Data Minimization:**
   - Train models without PII
   - Use aggregated features
   - Example: 'avg income by region' not 'individual income'

6. **Audit Logging:**
   - Who accessed what data?
   - When? Why?
   - Compliance requirement

```python
class DataAccessLogger:
    def log_access(self, user, table, columns):
        log = {
            'user': user,
            'table': table,
            'columns': columns,
            'timestamp': datetime.now(),
            'purpose': get_purpose()
        }
        # Store in audit table (immutable)
        save_to_audit_log(log)
```

7. **Right to be Forgotten (GDPR):**
   - User can request deletion
   - Delete all personal data
   - Keep models but forget user

```python
def delete_user(user_id):
    """GDPR right to be forgotten"""
    # Remove from all systems
    delete_from_db(user_id)
    
    # Remove from feature store
    delete_from_features(user_id)
    
    # Keep trained models (learn from aggregate)
    # But remove individual from training data
    
    # Log deletion
    log_deletion(user_id)
```

Example: Apple's differential privacy
- Train models on user data
- Add noise to gradient updates
- Prevents identifying individual users
- Maintains model quality"

**4. How do you detect and handle data quality issues?**

*Good Answer:*
"Multi-layer approach to data quality:

1. **Detection (Automated Tests):**

```python
# Schema validation
def check_schema(df):
    expected = {'age': int, 'income': float, 'country': str}
    actual = {col: df[col].dtype for col in df.columns}
    assert actual == expected, 'Schema mismatch'

# Completeness
missing_pct = df.isnull().sum() / len(df)
assert all(missing_pct < 0.05), 'Too many missing values'

# Consistency
assert (df['age'] >= 18).all(), 'Invalid age'
assert (df['income'] >= 0).all(), 'Negative income'

# Uniqueness
assert df.duplicated().sum() == 0, 'Duplicate records'

# Freshness
latest = df['date'].max()
assert (datetime.now() - latest).days < 1, 'Stale data'
```

2. **Stages to Check:**

```
Raw data → Validation ✓
    ↓
Ingestion → Check schema ✓
    ↓
Transformation → Check logic ✓
    ↓
Loading → Check count ✓
    ↓
Feature engineering → Check distributions ✓
```

3. **Response Strategy:**

```
Issue detected
    ├─ CRITICAL (blocks training)
    │  └─ Pause pipeline, alert engineers
    ├─ HIGH (affects quality)
    │  └─ Notify and proceed with caution
    └─ LOW (monitor)
       └─ Log and continue
```

4. **Root Cause Analysis:**

```python
def investigate_data_issue(metric_degradation):
    # What changed?
    current_data = get_data(date='today')
    historical = get_data(date='7_days_ago')
    
    # Find differences
    for feature in features:
        drift = compare_distributions(
            current_data[feature],
            historical[feature]
        )
        if drift > threshold:
            print(f'{feature} drifted: {drift}')
    
    # Check source systems
    source_row_count = query_source_db()
    warehouse_row_count = query_warehouse()
    
    if source_row_count != warehouse_row_count:
        print('ETL issue: Rows lost in pipeline')
```

5. **Prevention (Proactive):**

```
Data governance policy:
├─ SLA for data freshness (< 4 hours)
├─ Quality metrics tracked
├─ Ownership assigned
├─ Escalation procedures
└─ Regular audits

Regular monitoring:
├─ Daily quality score
├─ Weekly trend analysis
├─ Monthly governance review
└─ Quarterly security audit
```"

### Implementation Questions

**5. Implement data quality validation with Great Expectations.**

*Good Answer:*
```python
from great_expectations import context
from great_expectations.core.batch import RuntimeBatchRequest

# Setup context
context = context.FileDataContext()

# Create expectation suite
suite = context.create_expectation_suite(expectation_suite_name='user_data')

# Define expectations
validator = context.get_validator(
    batch_request=RuntimeBatchRequest(
        datasource_name='pandas_datasource',
        data_connector_name='default_pandas_data_connector',
        data_asset_name='users_df'
    ),
    expectation_suite_name='user_data'
)

# Schema expectations
validator.expect_table_columns_to_match_ordered_list(
    column_list=['user_id', 'age', 'income', 'country', 'purchase_date']
)

# Completeness expectations
validator.expect_column_values_to_not_be_null('user_id')
validator.expect_column_values_to_not_be_null('age')

# Range expectations
validator.expect_column_values_to_be_between('age', min_value=18, max_value=120)
validator.expect_column_values_to_be_between('income', min_value=0)

# Type expectations
validator.expect_column_values_to_be_of_type('age', type_='int')
validator.expect_column_values_to_be_of_type('income', type_='float')

# Set membership
validator.expect_column_values_to_be_in_set(
    'country',
    value_set=['US', 'UK', 'CA', 'AU', 'DE', 'FR']
)

# Pattern matching
validator.expect_column_values_to_match_regex(
    'email',
    regex=r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
)

# Aggregate expectations
validator.expect_table_row_count_to_be_between(
    min_value=100000,
    max_value=10000000
)

validator.expect_column_proportion_of_unique_values_to_be_between(
    'user_id',
    min_value=0.95,  # At least 95% unique
    max_value=1.0    # At most 100% unique
)

# Duplicate expectations
validator.expect_column_values_to_be_unique('user_id')

# Custom metric
validator.expect_column_values_to_not_be_nan('income')

# Save expectation suite
context.save_expectation_suite(validator.get_expectation_suite())

# Validation in pipeline
def validate_before_training(data):
    batch_request = RuntimeBatchRequest(
        datasource_name='pandas_datasource',
        data_connector_name='default_pandas_data_connector',
        data_asset_name='training_data'
    )
    
    validator = context.get_validator(
        batch_request=batch_request,
        expectation_suite_name='user_data'
    )
    
    results = validator.validate()
    
    if not results['success']:
        failed_expectations = [
            r for r in results['results'] if not r['success']
        ]
        
        print(f'Validation failed: {len(failed_expectations)} issues')
        for exp in failed_expectations:
            print(f"  - {exp['expectation_config']['expectation_type']}")
            print(f"    {exp['result']}")
        
        raise DataValidationError('Data quality validation failed')
    
    print('✓ All data quality checks passed')
    return data

# Usage
data = load_data()
validated_data = validate_before_training(data)
```

**6. Design a feature store architecture.**

*Good Answer:*
```python
from feast import (
    FeatureView, Entity, Field, FeatureStore,
    FileSource, PushSource
)
from feast.infra.offline_stores.file import FileOfflineStore
from feast.infra.online_stores.sqlite import SqliteOnlineStore
from feast.types import Float32, Int32

# Define entities
user = Entity(name='user_id', join_keys=['user_id'])
product = Entity(name='product_id', join_keys=['product_id'])

# Define feature views (collections of features)

# User features
user_features_source = FileSource(
    path='s3://data/user_features.parquet',
    timestamp_field='event_timestamp'
)

user_features_view = FeatureView(
    name='user_features',
    entities=[user],
    features=[
        Field(name='avg_purchase_amount', dtype=Float32),
        Field(name='days_since_signup', dtype=Int32),
        Field(name='num_purchases', dtype=Int32),
        Field(name='last_purchase_date', dtype=Int32),
    ],
    source=user_features_source,
    ttl=3600 * 24  # Cache for 24 hours
)

# Product features
product_features_source = FileSource(
    path='s3://data/product_features.parquet',
    timestamp_field='event_timestamp'
)

product_features_view = FeatureView(
    name='product_features',
    entities=[product],
    features=[
        Field(name='category', dtype=str),
        Field(name='price', dtype=Float32),
        Field(name='rating', dtype=Float32),
        Field(name='num_reviews', dtype=Int32),
    ],
    source=product_features_source
)

# Real-time feature push (for online serving)
realtime_push_source = PushSource(
    name='user_interaction_push'
)

interaction_features_view = FeatureView(
    name='user_interactions',
    entities=[user],
    features=[
        Field(name='current_session_clicks', dtype=Int32),
        Field(name='time_on_site_minutes', dtype=Float32),
    ],
    source=realtime_push_source
)

# Feature store configuration
fs = FeatureStore(
    config_path='feature_store.yaml',
    repo_path='.'
)

# Training: Get historical features
def get_training_features():
    from datetime import datetime, timedelta
    
    # Entity dataframe (which user_ids, which dates)
    entity_df = pd.DataFrame({
        'user_id': [1, 2, 3, 4, 5],
        'event_timestamp': [datetime.now()] * 5
    })
    
    # Get historical features
    training_features = fs.get_historical_features(
        entity_df=entity_df,
        features=[
            'user_features:avg_purchase_amount',
            'user_features:days_since_signup',
            'product_features:price',
            'product_features:category',
            'user_interactions:current_session_clicks'
        ]
    )
    
    return training_features.to_df()

# Serving: Get real-time features
def predict_for_user(user_id):
    # Get online features (from cache/database)
    feature_dict = fs.get_online_features(
        features=[
            'user_features:avg_purchase_amount',
            'product_features:price',
            'user_interactions:current_session_clicks'
        ],
        entity_rows=[{'user_id': user_id}]
    ).to_dict()
    
    # Get predictions
    model = load_model()
    prediction = model.predict([feature_dict])
    
    return prediction

# Push real-time features
def on_user_click(user_id, session_clicks, time_on_site):
    fs.push(
        push_source_name='user_interaction_push',
        df=pd.DataFrame({
            'user_id': [user_id],
            'current_session_clicks': [session_clicks],
            'time_on_site_minutes': [time_on_site],
            'event_timestamp': [datetime.now()]
        })
    )

# Materialization (pre-compute and cache)
fs.materialize_incremental(
    end_date=datetime.now()  # Materialize recent data to online store
)

# Benefits:
# 1. Consistency: Training and serving use same features
# 2. Efficiency: Pre-computed features, fast retrieval
# 3. Scalability: Handles millions of entities
# 4. Monitoring: Track feature freshness, drift
```

---

## ✅ Best Practices

1. **Version Everything**
   - Data versions (DVC, Delta Lake)
   - Feature versions
   - Model versions
   - Track lineage

2. **Validate Quality**
   - Automated checks
   - Multiple layers (schema, completeness, consistency)
   - Early detection

3. **Govern Access**
   - Role-based control
   - Audit logging
   - PII protection
   - Compliance compliance

4. **Document Metadata**
   - What: Dataset description
   - Why: Purpose, use cases
   - How: Transformations applied
   - Who: Owner, contact
   - When: Freshness, update frequency

5. **Automate Pipelines**
   - ETL/ELT repeatable
   - Version-controlled
   - Monitored
   - Debuggable

6. **Ensure Consistency**
   - Feature store for shared features
   - No train-serve skew
   - Reproducible transformations

7. **Monitor Health**
   - Data quality metrics
   - Freshness checks
   - Drift detection
   - Alerts on issues

8. **Minimize Risk**
   - Incremental changes
   - Backward compatibility
   - Easy rollback
   - Testing before deployment

---

## ✨ Key Takeaways

1. **Data Foundation**: 80-90% of ML work is data-related, not modeling

2. **Versioning**: Track data versions with DVC/Delta Lake for reproducibility

3. **Quality**: Multi-layer validation (schema, completeness, consistency, freshness)

4. **Governance**: Access control, audit logging, PII protection for compliance

5. **Lineage**: Track data origin, transformations, dependencies

6. **Metadata**: Document what, why, how, who, when for every dataset

7. **Feature Store**: Centralized features ensure consistency between training and serving

8. **Pipelines**: Automated, reproducible ETL/ELT prevents manual errors

9. **Monitoring**: Continuous quality checks, drift detection, alerting

10. **Architecture**: Modern approach combines warehouse + lake + feature store

11. **Compliance**: Handle sensitive data carefully (encryption, access control, deletion rights)

12. **Collaboration**: Clear ownership, documentation, communication between teams

---

[← Back to MLOps](./README.md)
