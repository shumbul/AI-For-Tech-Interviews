# Case Studies

## 📚 Overview

Case studies in ML/AI interviews present real-world problems where you must:
1. **Understand the Problem**: Ask clarifying questions
2. **Define Objectives**: Identify success metrics
3. **Design Solution**: Architecture and approach
4. **Implementation**: Technical considerations
5. **Evaluation**: Metrics and monitoring
6. **Optimization**: Improvements and trade-offs

**Why Case Studies?**
- Assess practical thinking (not just theory)
- Evaluate problem-solving methodology
- Test communication skills
- Understand how you approach ambiguous problems
- Gauge systems thinking ability

**Key Difference from Coding Problems:**
- Coding: Implement specific algorithm
- Case Study: Design complete solution end-to-end
- Less focus on code, more on design decisions

## 🎯 Case Study Framework

### 1. Clarify the Problem (2-3 minutes)

**Ask Questions:**
- **Scope**: What exactly are we building?
- **Users**: Who will use this system?
- **Volume**: Scale of data and traffic?
- **Constraints**: Latency, cost, accuracy requirements?
- **Success Metrics**: How do we measure success?
- **Timeline**: Is this urgent?

**Example Questions for Recommendation System:**
- What are we recommending? (products, videos, content)
- Who are the users? (individual users, businesses)
- Scale: How many users? Items? Requests per second?
- Constraints: Response time limit? Budget?
- Success metrics: CTR, conversion, engagement?

**Never Start Coding Without Understanding!**

### 2. Define Success Metrics (1-2 minutes)

**Categories:**

**Business Metrics:**
- Revenue, conversion rate, engagement, retention
- User satisfaction, NPS score
- Market share growth

**Technical Metrics:**
- Accuracy (precision, recall, F1, AUC)
- Latency (p50, p95, p99)
- Throughput (requests/sec)
- Cost (infrastructure)

**Trade-offs:**
- Accuracy vs Latency
- Accuracy vs Cost
- Coverage vs Precision

**Example (Recommendation System):**
- Primary: Click-through rate (CTR) increase 5%
- Secondary: Conversion rate increase 2%
- Constraint: Latency < 100ms (p99)
- Cost: < $X per recommendation

### 3. High-Level Architecture (5-7 minutes)

**Draw System Components:**
```
Users → API Server → ML Model → Database
                    ↓
                  Logs → Analytics
```

**Key Components:**
1. **Data Collection**: How we gather training data
2. **Feature Engineering**: Features for the model
3. **Model**: ML algorithm choice
4. **Serving**: How model predictions are delivered
5. **Monitoring**: Track system performance
6. **Feedback Loop**: Improve over time

### 4. Data Strategy (3-4 minutes)

**Data Sources:**
- What data do we have?
- Where is it stored?
- How do we access it?

**Data Collection:**
- User interactions (clicks, views, purchases)
- Item features (metadata, embeddings)
- Context (time, location, device)

**Privacy & Ethics:**
- User data handling
- Compliance (GDPR, CCPA)
- Bias considerations

### 5. Model Selection (4-5 minutes)

**Think Through Options:**

**1. Collaborative Filtering**
- Uses user-item interaction history
- Good with implicit feedback
- Scalability challenges at large scale

**2. Content-Based Filtering**
- Uses item features
- Addresses cold-start problem
- May lack serendipity

**3. Hybrid Approaches**
- Combine CF and content-based
- Better coverage and diversity
- More complex

**4. Deep Learning**
- Neural networks (embeddings, RNNs)
- Better capture of complex patterns
- High computational cost
- Requires large labeled data

**5. Ranking Models**
- Learn-to-rank algorithms
- LambdaMART, XGBoost
- Good for combining multiple signals

**Your Recommendation:**
State clearly why chosen model fits the problem

### 6. Training & Evaluation (3-4 minutes)

**Training Strategy:**
- Data split (train/val/test)
- How often to retrain?
- Online learning vs batch?

**Evaluation Approach:**
- Offline metrics
- Online A/B testing
- Offline evaluation may not correlate with online

**Validation Strategy:**
- How to evaluate recommendations quality?
- Diversity metrics
- Serendipity metrics

### 7. Serving Architecture (3-4 minutes)

**Latency Constraints:**
- Batch vs real-time serving
- Caching strategies
- Model compression

**Scalability:**
- How to serve millions of users?
- Distributed systems
- Load balancing

**Updated Recommendations:**
- How frequently to update?
- Online learning opportunities
- Incremental updates vs full retraining

### 8. Monitoring & Iteration (2-3 minutes)

**What to Monitor:**
- Business metrics (CTR, conversion)
- Model metrics (accuracy, coverage)
- System metrics (latency, errors)
- Data drift detection

**Feedback Loop:**
- User feedback collection
- Continuous improvement process
- A/B testing framework

**Alerting:**
- What metrics trigger alerts?
- Who gets notified?
- What's the response process?

## 🔍 Detailed Case Study Examples

### Case Study 1: YouTube Video Recommendation

#### Problem Statement
Design the recommendation system for YouTube that suggests videos users might want to watch.

#### Clarification Questions & Assumptions
- **Scale**: 2 billion users, 800 million videos, 1 billion requests/day
- **Users**: Individual logged-in users (ignore anonymous for now)
- **Constraints**: 
  - Response time: < 100ms (p99)
  - Must handle new videos/users
- **Metrics**: 
  - Primary: Watch time increase 5%
  - Secondary: Session length increase
  - Precision: Users should find videos interesting

#### Success Metrics
**Business Metrics:**
- Watch time per session
- Session length
- Return frequency
- User engagement

**Technical Metrics:**
- Coverage: % of videos recommended
- Diversity: Distribution across video types
- Novelty: % of new videos
- Latency: < 100ms response time
- Model accuracy: AUC > 0.85

#### Architecture

```
User Request
    ↓
API Gateway (load balance)
    ↓
Candidate Generation (retrieve millions → ~1000 candidates)
    ↓
Ranking (rank 1000 candidates → ~20 videos)
    ↓
Filtering (remove watched, private, etc.)
    ↓
Return Top 20 Videos
```

#### Candidate Generation Phase

**Methods:**
1. **Collaborative Filtering**
   - Find similar users (embedding-based)
   - Return items they watched
   - Fast, scalable

2. **Content-Based**
   - Video embeddings (topics, quality)
   - Return similar videos to watched

3. **Trending Videos**
   - Hot videos globally or by region
   - Quick diversity

**Complexity:** Need efficient retrieval (e.g., HNSW index)

#### Ranking Phase

**Features:**
- User features: History, watch time, categories liked
- Video features: Quality, age, category, creator
- Context features: Time, device, location
- Cross features: User-video similarity

**Model:** 
- Gradient boosting (XGBoost, LightGBM)
- Or deep neural networks
- Outputs: Watch time prediction or engagement score

**Optimization:**
- Diversity in ranking (avoid monopoly of one category)
- Freshness boost (encourage new videos)
- Creator fairness (avoid suppressing certain creators)

#### Implementation Considerations

**Offline Training:**
- Daily batch job on historical data
- Compute user and item embeddings
- Train ranking model

**Online Serving:**
- Retrieve candidates (< 20ms)
- Rank candidates (< 50ms)
- Filtering and personalization (< 30ms)
- Return results (< 100ms total)

**Caching:**
- Cache popular embeddings
- Pre-compute trending videos
- Cache user preferences

**Cold-Start Problem:**
- New users: Return trending/popular videos
- New videos: No watch history yet
  - Use content-based similarity
  - Fresh content boost
  - Creator reputation

#### Monitoring

**Metrics to Track:**
- Click-through rate (CTR)
- Watch time per recommendation
- Average session length
- Return user ratio
- Model latency (p50, p95, p99)

**Alerts:**
- CTR drops > 5%
- Latency p99 > 200ms
- Coverage drops below 80%
- Data quality issues

#### Improvements Over Time

**Short-term:**
- A/B test candidate generation methods
- Test different ranking models
- Optimize diversity weighting

**Medium-term:**
- Incorporate user feedback (skips, thumbs down)
- Multi-objective optimization (watch time + diversity)
- Temporal dynamics (seasonal content)

**Long-term:**
- Personalized diversity (some users want similarity, others novelty)
- Cross-platform recommendations
- Creator-viewer relationship modeling

---

### Case Study 2: Fraud Detection in Payment Systems

#### Problem Statement
Design a fraud detection system for an online payment platform to prevent fraudulent transactions.

#### Clarification & Assumptions
- **Scale**: 10 million users, 100 million transactions/day
- **Types**: Credit card, wallet, bank transfer
- **Constraints**:
  - Real-time decision (< 100ms)
  - False positive rate < 1% (avoid blocking legitimate users)
  - False negative rate < 0.5% (catch most fraud)
- **Metrics**:
  - Precision: Only fraud when predicted
  - Recall: Catch as much fraud as possible

#### Success Metrics

**Business:**
- Fraud loss reduction (dollar amount)
- Customer satisfaction (minimize friction)
- Recovery rate (identify fraud quickly)

**Technical:**
- Precision > 95% (avoid false positives)
- Recall > 80% (catch fraud)
- Latency < 100ms
- ROI: Cost savings > infrastructure cost

#### Architecture

```
Transaction Request
    ↓
Real-time Scorer
├─ Sync Features (user/merchant profile)
├─ Async Features (historical behavior)
├─ Run Model
└─ Make Decision (approve/deny/challenge)
    ↓
Log Decision → Feedback Loop
```

#### Feature Engineering

**User Features:**
- Account age
- Transaction history
- Total spend
- Typical transaction time/location
- Device fingerprint
- Payment method history

**Transaction Features:**
- Amount (unusual for user?)
- Merchant (high-risk category?)
- Location (travel pattern unusual?)
- Time of day
- Device used
- Velocity (frequency of recent transactions)

**Aggregated Features:**
- Transactions in last 1 hour
- Transactions in last 24 hours
- Same merchant transactions
- Geographic velocity (impossible travel)

**Example:**
- If typical transaction is $50, suddenly $5000 → high risk
- If user in NYC at 2pm, then London at 3pm → impossible
- Too many transactions in short time → velocity fraud

#### Model Selection

**Challenge:**
- Highly imbalanced (99.95% legitimate)
- Real-time prediction required
- Need explainability (why denied?)

**Approaches:**

1. **Logistic Regression**
   - Fast, interpretable
   - Good baseline
   - Can't capture complex patterns

2. **Gradient Boosting (XGBoost)**
   - Good performance
   - Feature importance interpretable
   - Slightly slower but still < 100ms
   - Industry standard

3. **Neural Networks**
   - Better for complex patterns
   - Slower inference
   - Less interpretable

**Recommendation:** Start with XGBoost, move to neural network if needed

#### Decision Rules

**Not Just Model Score:**

```
if score > 0.95:
    return "DENY"
elif score > 0.8:
    return "CHALLENGE" (ask for 2FA, OTP)
elif high_velocity:
    return "REVIEW" (analyst investigation)
else:
    return "APPROVE"
```

**Business Logic:**
- High-value transactions → higher threshold
- Trusted merchants → lower threshold
- User verification status → affects risk tolerance

#### Handling False Positives

**Problem:** Legitimate users blocked = bad experience

**Solutions:**
1. **Tiered Response:**
   - Don't always deny, sometimes challenge
   - Ask for additional verification
   - Send to manual review

2. **Adaptive Thresholds:**
   - Adjust based on user's history
   - Trusted users: lower threshold
   - New users: higher threshold

3. **Feedback Loop:**
   - User reports false fraud detection
   - Use feedback to retrain model

#### Serving Architecture

**Real-time Serving:**
- Sync features: Database lookups (milliseconds)
- Model inference: Cached in memory
- Redis for frequently accessed features

**Asynchronous Components:**
- Feature engineering: Batch jobs
- Model training: Daily/weekly
- Feedback collection: Continuous

**Latency Budget:**
- Feature retrieval: 50ms
- Model inference: 30ms
- Overhead: 20ms
- Total: < 100ms

#### Monitoring

**Metrics:**
- False positive rate (% of legitimate denied)
- False negative rate (% of fraud missed)
- Fraud loss dollar amount
- Model latency
- Coverage (% of transactions scored)

**Alerts:**
- Fraud rate spike > 2%
- Latency p99 > 200ms
- Feature quality issues
- Model performance degradation

#### Data Quality

**Challenges:**
- Labeling (how to know if transaction fraud?)
- Delay in feedback (fraud detected days later)
- Class imbalance (0.05% fraud)

**Solutions:**
- Manual review for suspicious transactions
- Chargeback analysis (disputes = fraud)
- User reports
- Weighted loss (fraud more important than legitimate)

#### Improvements

**Short-term:**
- Tune model thresholds
- Add velocity features
- Improve real-time feature computation

**Medium-term:**
- Incorporate merchant network graph
- User behavior change detection
- Geographic pattern analysis

**Long-term:**
- Graph neural networks (merchant-user relationships)
- Transfer learning from similar domains
- Federated learning (privacy-preserving)

---

### Case Study 3: Search Ranking System

#### Problem Statement
Design the ranking algorithm for an e-commerce search engine that ranks products for search queries.

#### Key Clarifications
- **Scale**: 1 million products, 10 million searches/day
- **Queries**: "laptop under $500", "wireless headphones"
- **Constraints**:
  - Latency: < 200ms
  - Relevance: Users find what they want
  - Diversity: Mix of options
  - Business: Promote profitable items fairly
- **Success Metrics**:
  - Click-through rate on first result
  - Revenue per search
  - User satisfaction

#### Solution Architecture

```
Query
  ↓
Query Understanding (what does user want?)
  ↓
Candidate Retrieval (match query to products)
  ↓
Feature Extraction (compute features)
  ↓
Ranking Model (score each product)
  ↓
Diversity & Business Logic
  ↓
Return Top 10 Results
```

#### Query Understanding

**Goal:** What is the user searching for?

**Components:**
1. **Query Parsing**
   - Extract keywords: "laptop" "under $500"
   - Identify intent: Looking for laptop under budget
   - Recognize entities: "under $500" → price constraint

2. **Query Expansion**
   - Synonyms: "laptop" = "notebook"
   - Spelling correction: "lapto" → "laptop"
   - Query variations: "best laptop" = "laptop"

3. **Semantic Understanding**
   - Use embeddings/NLP
   - Understand intent (informational vs transactional)
   - Entity linking (brand, category)

#### Candidate Retrieval

**Goal:** Get all potentially relevant products (fast, broad)

**Methods:**
1. **Inverted Index**
   - Traditional IR approach
   - Keyword matching: Product title/description contains keywords
   - Fast: Milliseconds
   - Scalable: Works with millions

2. **Dense Retrieval**
   - Query embedding vs product embeddings
   - Semantic similarity (not just keywords)
   - Requires embedding space
   - Slower but more effective

3. **Hybrid**
   - Keyword matching + semantic
   - Best of both worlds

**Candidate Set:** Retrieve 1000-10000 candidates for ranking

#### Ranking Model

**Features:**

**Relevance:**
- Query-document similarity
- Text relevance (TF-IDF, BM25)
- Semantic similarity (embedding-based)
- Exact match bonus (title contains full query)

**Quality:**
- Product rating (higher is better)
- Number of reviews (popularity)
- Sales velocity (recent sales)
- Return rate (quality proxy)

**User Behavior:**
- Click history (has user clicked similar items?)
- Purchase history
- Browse history

**Business:**
- Seller reputation
- Shipping speed
- Price (margin/profit)
- Inventory level

**Contextual:**
- User location
- Device type
- Time of day
- Seasonality

**Example:** 
Query: "laptop" → 
- Relevance score: 0.9
- Quality score: 4.5/5 rating, 1000 reviews → 0.8
- Business score: 30% profit margin → 0.7
- Final score = 0.9 × 0.8 × 0.7 = 0.504

#### Model Choice

**Options:**
1. **Learning to Rank (LTR)**
   - LambdaMART, gradient boosting
   - Optimizes ranking metrics directly
   - Best practice in industry

2. **Neural Ranking Model**
   - Deep neural networks
   - Capture complex patterns
   - Slower inference

3. **Heuristic Rules**
   - Simple combination of scores
   - Fast, interpretable
   - Less optimal

**Recommendation:** Start with gradient boosting, iterate to neural if needed

#### Implementation

**Training:**
- Label data: User clicked on product → relevance
- Implicit feedback: Product at position 1 more relevant than position 10
- Offline training: Daily/weekly

**Serving:**
- Retrieve 1000 candidates
- Compute features for each
- Score with model
- Re-rank with business logic
- Return top 10

**Optimization:**
- Cache common query results
- Pre-compute popular features
- Model serving with batching

#### Handling Trade-offs

**Relevance vs Business Goals:**
- Pure relevance: Users happiest
- Business: Promote high-margin items
- Balance: Slightly promote profitable items if relevant

**Relevance vs Diversity:**
- Same brand domination
- Add diversity: Ensure different brands in top 10
- Usually slight loss in relevance for better user experience

#### Monitoring

**Metrics:**
- Click-through rate (CTR)
- Conversion rate
- Average rating of clicked products
- Revenue per search
- Search success (user found what wanted?)

**Quality Assurance:**
- Manual annotation of search results
- User surveys on relevance
- A/B testing of ranking changes

#### Continuous Improvement

**Feedback Loop:**
- User clicks → feedback signal
- Product ratings → quality feedback
- Returns/disputes → quality issues

**Model Updates:**
- Retrain weekly/daily
- Online learning for trending products
- Adapt to seasonal patterns

---

## 💡 General Framework for Any Case Study

### Step-by-Step (20 minutes total)

1. **Clarify (3 min)**: Ask 5-7 key questions
2. **Metrics (2 min)**: Define success metrics
3. **Architecture (5 min)**: High-level system design
4. **Model (4 min)**: Data, model choice, features
5. **Serving (3 min)**: How to scale and serve
6. **Monitoring (2 min)**: Metrics and feedback loops
7. **Trade-offs (1 min)**: Discuss limitations

### What Interviewers Look For

**Positive Signals:**
- ✓ Ask clarifying questions
- ✓ Define clear metrics
- ✓ Think about scale and latency
- ✓ Consider user experience
- ✓ Discuss trade-offs
- ✓ Think about edge cases
- ✓ Address monitoring and iteration
- ✓ Explain reasoning clearly

**Negative Signals:**
- ✗ Jump to coding immediately
- ✗ Ignore scale constraints
- ✗ No metrics discussion
- ✗ Oversimplified solution
- ✗ Inflexible thinking
- ✗ Can't explain trade-offs
- ✗ Ignore data quality

## 🎓 Practice Tips

### 1. Structure Your Response
- State assumptions clearly
- Walk through your reasoning
- Draw diagrams
- Use concrete numbers

### 2. Be Specific
- Not: "Use a ML model"
- But: "Use gradient boosting (XGBoost) because fast inference and interpretable"

### 3. Handle Challenges
- Interviewer: "What if we need real-time?"
  - Be flexible: "We could use caching, approximate solutions..."
  - Don't get defensive

### 4. Discuss Trade-offs
- Not: "This is perfect"
- But: "This approach trades latency for accuracy, which is fine because..."

### 5. Go Deeper on Interest
- Interviewer: "How do you handle new products?"
  - Elaborate on cold-start solutions
  - Discuss hybrid approaches
  - Show deep understanding

## 🔗 Additional Case Study Topics

**E-Commerce:**
- Search ranking
- Recommendation systems
- Pricing optimization
- Inventory management
- Customer churn prediction

**Social Media:**
- Feed ranking (Facebook, Twitter, TikTok)
- Friend recommendation
- Content moderation
- Trending detection
- Hashtag prediction

**Finance:**
- Fraud detection
- Credit risk assessment
- Algorithmic trading
- Default prediction
- AML (Anti-Money Laundering)

**Healthcare:**
- Disease prediction
- Drug discovery
- Patient risk scoring
- Treatment recommendation
- Medical image analysis

**Ads:**
- Click-through rate prediction
- Bid optimization
- Ad ranking
- Audience targeting
- Budget allocation

## ✅ Key Takeaways

1. **Always clarify** before solving
2. **Define metrics** upfront
3. **Think about scale** (how many users, data, QPS?)
4. **Design end-to-end** (not just model, but serving, monitoring)
5. **Trade-offs** are everywhere (accuracy vs latency, precision vs recall)
6. **Data is critical** (quality, labeling, bias)
7. **Monitoring matters** (how do you know if it's working?)
8. **Be pragmatic** (not always need latest tech)
9. **Iterate** (improvements over time)
10. **Communicate clearly** (explain your thinking)

---

[← Back to Interview Preparation](./README.md)
