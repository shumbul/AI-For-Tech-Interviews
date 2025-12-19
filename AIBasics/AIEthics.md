# AI Ethics and Safety

## Overview

AI Ethics and Safety addresses the moral, social, and technical challenges posed by artificial intelligence systems. As AI becomes increasingly powerful and integrated into critical decision-making processes, ensuring ethical development and safe deployment is paramount. This field examines how to build AI systems that are beneficial, fair, transparent, and aligned with human values.

## Table of Contents
1. [Fundamental Concepts](#fundamental-concepts)
2. [Key Ethical Principles](#key-ethical-principles)
3. [Bias and Fairness](#bias-and-fairness)
4. [Transparency and Explainability](#transparency-and-explainability)
5. [Safety and Robustness](#safety-and-robustness)
6. [Privacy and Security](#privacy-and-security)
7. [Accountability and Governance](#accountability-and-governance)
8. [Specific AI Ethics Issues](#specific-ai-ethics-issues)
9. [Frameworks and Guidelines](#frameworks-and-guidelines)
10. [Case Studies](#case-studies)
11. [Practice Problems](#practice-problems)

---

## Fundamental Concepts

### What is AI Ethics?

**AI Ethics** is an interdisciplinary field that studies:
- Moral principles for AI development and deployment
- Societal impacts of AI systems
- Rights and responsibilities of stakeholders
- Alignment of AI with human values and laws

### Key Stakeholders

1. **AI Developers and Researchers**
   - Responsibility for creating safe, fair systems
   - Publishing limitations and risks
   - Following research ethics guidelines

2. **Organizations and Companies**
   - Deploying AI systems responsibly
   - Ensuring regulatory compliance
   - Addressing negative impacts

3. **Policymakers and Regulators**
   - Creating appropriate legislation
   - Setting industry standards
   - Balancing innovation and protection

4. **End Users and Affected Populations**
   - Understanding how AI affects them
   - Having voice in system design
   - Access to recourse and redress

5. **Society and the Public**
   - Understanding AI capabilities and limitations
   - Engaging in democratic governance
   - Advocating for ethical practices

### Why AI Ethics Matters

**High-Stakes Domains**:
- Healthcare: AI diagnoses affecting treatment decisions
- Criminal Justice: Algorithms influence sentencing and parole
- Finance: Credit scoring determines loan approval
- Employment: Hiring algorithms screen candidates
- Autonomous Vehicles: Life-or-death decision algorithms

**Scale and Speed**:
- AI decisions affect millions at scale
- Errors propagate rapidly
- Corrections difficult once deployed

**Opacity**:
- Complex models difficult to understand
- Decision-making process unclear
- Hard to assign responsibility

---

## Key Ethical Principles

### 1. Beneficence (Do Good)

**Principle**: AI systems should benefit humanity and individuals.

**Implementation**:
```
✓ Design systems to improve human welfare
✓ Maximize positive impacts on users
✓ Consider broader societal benefits
✓ Help vulnerable populations

✗ Create systems purely for profit
✗ Ignore potential harms
✗ Neglect impact on disadvantaged groups
```

**Examples**:
- Medical AI that improves diagnosis accuracy
- Educational AI helping students learn
- Environmental AI reducing carbon footprint

### 2. Non-Maleficence (Do No Harm)

**Principle**: AI systems should minimize harm and avoid causing injury.

**Implementation**:
```
✓ Identify and mitigate potential harms
✓ Implement safety mechanisms
✓ Test thoroughly before deployment
✓ Monitor for unintended consequences
✓ Have response plans for failures

✗ Ignore known risks
✗ Deploy untested systems
✗ Lack contingency plans
```

**Examples of Harms**:
- Incorrect medical diagnosis causing wrong treatment
- Biased hiring discrimination
- Autonomous vehicle accidents
- Privacy violations
- Psychological manipulation through recommendation systems

### 3. Autonomy and Agency

**Principle**: Respect human autonomy and preserve meaningful human control.

**Implementation**:
```
✓ Preserve human decision-making in critical areas
✓ Allow users to understand and challenge AI decisions
✓ Give informed consent options
✓ Enable human override of AI recommendations
✓ Explain reasoning transparently

✗ Replace human judgment entirely
✗ Hide decision-making processes
✗ Make critical decisions without consent
✗ Lock users into predetermined paths
```

**Meaningful Human Control Levels**:
- **Human-in-the-loop**: Human involved in every decision
- **Human-on-the-loop**: Human can intervene if needed
- **Human-in-command**: Humans set objectives, AI executes
- **Full autonomy**: AI makes decisions independently (risky)

### 4. Justice and Fairness

**Principle**: AI systems should treat individuals equitably and not discriminate.

**Implementation**:
```
✓ Design for equitable treatment across groups
✓ Monitor for disparate impact
✓ Address historical biases
✓ Provide equal access and benefits
✓ Transparent allocation processes

✗ Allow discrimination
✗ Perpetuate historical injustices
✗ Create unequal access
✗ Hide allocation criteria
```

**Types of Justice**:
- **Distributive Justice**: Fair allocation of benefits and burdens
- **Procedural Justice**: Fair processes and decision-making
- **Recognition Justice**: Respecting dignity and worth of all people

### 5. Transparency and Accountability

**Principle**: AI systems should be understandable and creators should be accountable.

**Implementation**:
```
✓ Explain how systems work
✓ Disclose training data and limitations
✓ Publish model cards and documentation
✓ Take responsibility for failures
✓ Enable external audits

✗ Hide system internals
✗ Deny responsibility
✗ Resist scrutiny
✗ Lack documentation
```

**Accountability Chain**:
```
Developer → Deployer → Regulator → Public
   (creates)   (uses)   (oversees)  (affected)
```

### 6. Privacy

**Principle**: Respect and protect individual privacy and data.

**Implementation**:
```
✓ Minimize data collection
✓ Obtain informed consent
✓ Implement strong security
✓ Enable data deletion
✓ Transparent data usage

✗ Excessive data collection
✗ Hidden data practices
✗ Poor security
✗ Permanent data retention
✗ Unauthorized use
```

---

## Bias and Fairness

### Types of Bias

#### 1. Data Bias

**Definition**: Training data doesn't represent the real-world population or reflects historical prejudices.

**Example: Hiring Algorithm**
```
Training Data: Historical hiring decisions
Problem: Past discrimination encoded in data
Result: AI perpetuates historical biases
        More likely to reject women in tech roles
```

**Causes**:
- Underrepresentation of minorities in training data
- Historical discrimination in collected data
- Sampling bias (collecting from biased sources)
- Missing data for minority groups

#### 2. Algorithmic Bias

**Definition**: Model or algorithm introduces or amplifies bias.

**Example: Proxy Variables**
```
Loan Approval Algorithm:
Variables: Income, Credit Score, Address
Problem: Address can proxy for race/ethnicity
Result: Discrimination through seemingly neutral variable
```

**Common Issues**:
- Using correlated variables as proxies for protected attributes
- Feature interactions creating unexpected discrimination
- Optimization toward majority class harming minorities
- Different model performance across demographic groups

#### 3. Measurement Bias

**Definition**: What we measure doesn't actually capture the intended concept.

**Example: School Performance**
```
Metric: Test scores
Problem: Doesn't measure actual learning/intelligence
         Correlates with socioeconomic status
Result: Reinforces educational inequality
```

#### 4. Aggregation Bias

**Definition**: Treating diverse groups uniformly when they need different approaches.

**Example: One-Size-Fits-All Healthcare**
```
Treatment based on average patient demographics
Problem: Doesn't account for genetic variation
Result: Treatment ineffective for some populations
```

#### 5. Evaluation Bias

**Definition**: Using biased metrics or incomplete evaluation.

**Example: Facial Recognition**
```
Only tested on light-skinned faces
Poor performance on dark-skinned faces
But system deployed globally
```

### Fairness Definitions

Different fairness notions sometimes conflict:

#### Demographic Parity (Statistical Parity)

$$P(\hat{Y}=1|A=0) = P(\hat{Y}=1|A=1)$$

**Definition**: Model makes positive predictions equally often across groups

**Example**: Loan approval rate same for all races

**Issue**: Ignores qualifications; may require rejecting qualified individuals

#### Equal Opportunity

$$P(\hat{Y}=1|Y=1, A=0) = P(\hat{Y}=1|Y=1, A=1)$$

**Definition**: Model has equal true positive rate across groups

**Example**: Given qualified applicants, equal approval rate

**Issue**: May result in different false positive rates

#### Equalized Odds

$$P(\hat{Y}=1|Y=y, A=a)$$ same for all combinations of y, a

**Definition**: Equal true positive and false positive rates

**Example**: Equal accuracy for both approving and rejecting qualified/unqualified applicants

**Issue**: Most restrictive, hardest to achieve

#### Calibration

$$P(Y=1|\hat{Y}=1, A=0) = P(Y=1|\hat{Y}=1, A=1)$$

**Definition**: Predictions equally accurate across groups

**Example**: When AI predicts 70% loan approval, it's actually 70% for all races

**Issue**: May allow different rates if base rates differ

#### Individual Fairness

Similar individuals treated similarly by the system

**Definition**: If two people are similar on relevant attributes, predictions should be similar

**Issue**: Defining "similar" and "relevant" is subjective

### Addressing Bias

#### 1. Pre-Processing (Data Level)

```
Techniques:
- Balanced sampling across groups
- Oversampling underrepresented groups
- Synthetic data generation for minorities
- Remove or replace biased features
- Collect more diverse training data

Pros: Works with any model
Cons: May lose information, computational cost
```

#### 2. In-Processing (Algorithm Level)

```
Techniques:
- Fairness constraints in optimization
- Fairness-aware feature selection
- Multi-objective optimization (accuracy vs. fairness)
- Adversarial debiasing

Pros: Direct control over fairness
Cons: May hurt model accuracy
```

#### 3. Post-Processing (Prediction Level)

```
Techniques:
- Threshold adjustment per group
- Outcome adjustment
- Equalized odds adjustment

Pros: Can apply to existing models
Cons: Artificial, doesn't address root causes
```

#### 4. Fairness Monitoring

```
Continuous Monitoring:
- Track disparate impact over time
- Monitor for performance drift across groups
- Regular bias audits
- Trigger alerts for fairness violations

Action:
- Retrain model if bias increases
- Adjust thresholds
- Escalate to human review
```

---

## Transparency and Explainability

### Key Concepts

#### Transparency
**Definition**: Information about AI system is openly available and understandable.

```
What should be transparent?
- Training data and sources
- Model architecture and parameters
- Performance metrics
- Limitations and failure modes
- Decision-making process
```

#### Explainability (Interpretability)
**Definition**: Humans can understand why the AI made a specific decision.

```
Explainable AI (XAI) answers:
- What factors influenced this decision?
- Why was this prediction made?
- What would change the outcome?
- How confident is the system?
```

### Types of Models

#### Inherently Interpretable Models

**Decision Trees**
```
Easy to understand decision rules
IF age < 30 AND income > $50k THEN approved
Problem: May have high error rate
```

**Linear Models**
```
Explicit coefficients show feature importance
Loan = -100 + 2×income - 1×debt_ratio
Increase income by $1k → increase approval by 2%
```

**Rule-Based Systems**
```
Explicit if-then rules
IF credit_score > 700 AND income > threshold THEN approve
```

**Pros**: Transparent, human-auditable, trusted
**Cons**: Often less accurate than complex models

#### Black-Box Models

**Neural Networks, Random Forests, SVMs**
```
Complex internal mechanisms
Can't easily explain individual decisions
```

**Pros**: Higher accuracy, better performance
**Cons**: Hard to understand, difficult to debug, less trustworthy

### Explainability Methods

#### 1. Feature Importance

**Global**: Which features matter most for model?
```
Feature Importance Scores:
1. Income: 0.35
2. Credit Score: 0.30
3. Employment Years: 0.20
4. Debt Ratio: 0.15
```

**Local**: Which features drove this prediction?
```
This loan was REJECTED because:
- Income too low (weight: 0.4)
- High debt ratio (weight: 0.3)
- Young employment history (weight: 0.3)
```

#### 2. LIME (Local Interpretable Model-agnostic Explanations)

```
Algorithm:
1. Take prediction you want to explain
2. Perturb input slightly
3. Generate predictions on perturbations
4. Train interpretable model on perturbations
5. Use interpretable model to explain prediction

Example:
For image classification:
- Identify important pixels for prediction
- Highlight which image regions influenced decision
- Generate human-understandable explanation
```

#### 3. SHAP (SHapley Additive exPlanations)

```
Based on game theory (Shapley values)
Contribution of each feature to prediction:

For loan decision:
- Income: +$50 approval score
- Debt ratio: -$80 approval score
- Credit score: +$30 approval score
- Net decision based on cumulative effect
```

#### 4. Attention Mechanisms

```
Particularly in neural networks
Show which inputs the model is "paying attention to"

Example in NLP:
Question: "What is the capital of France?"
Attention highlights:
- "capital" (high weight)
- "France" (high weight)
```

#### 5. Counterfactual Explanations

```
"Why was I rejected?"
Answer: "If your credit score were 50 points higher, you'd be approved"

Actionable: Tells person what to change
Intuitive: Easy to understand "what if" scenario
```

### Explainability Trade-offs

```
Accuracy vs. Interpretability
    ↑
    │     Neural Networks
    │         /
Accuracy  /
    │   /
    │ /
    └─────────────────→ Interpretability
        Decision Trees
```

**Challenge**: Achieve both high accuracy AND good explainability

### Transparency Standards

#### Model Cards
```
Document including:
- Model details (architecture, training procedure)
- Intended use and users
- Performance metrics (overall and per-group)
- Training data description
- Limitations and failure modes
- Ethical considerations
```

#### Data Sheets for Datasets
```
Document describing:
- Data creation process
- Data composition
- Recommended uses
- Known biases and limitations
- Collection methodology
- Privacy and security considerations
```

#### Fairness/Impact Statements
```
Analysis of:
- Who could be affected?
- What are potential harms?
- What safeguards exist?
- How to report problems?
```

---

## Safety and Robustness

### Adversarial Examples

**Definition**: Inputs designed to fool AI systems, often imperceptibly different from normal inputs.

**Example: Image Classification**
```
Original Image: Panda (99% confident)
Add imperceptible noise
Modified Image: Gibbon (99% confident)
Humans see: Still looks like panda
```

**Why They Matter**:
- Could fool autonomous vehicles
- Security vulnerability
- Raises questions about robustness

**Defenses**:
```
1. Adversarial Training
   - Train on adversarial examples
   - Model learns to be robust

2. Input Validation
   - Detect unusual inputs
   - Reject suspicious examples

3. Ensemble Methods
   - Use multiple models
   - Less likely all fooled same way

4. Certified Defenses
   - Mathematically guarantee robustness
   - Within certain perturbation bounds
```

### Distribution Shift

**Definition**: Real-world data differs from training distribution.

**Example: Medical AI Trained in US, Deployed in India**
```
Training: US hospital data
            - Particular imaging equipment
            - Specific patient demographics
            - Certain disease prevalence

Real-world: Indian hospital
            - Different equipment
            - Different population genetics
            - Different disease patterns

Result: Model performance drops significantly
```

**Types of Distribution Shift**:
- **Covariate shift**: P(X) changes, P(Y|X) stays same
- **Label shift**: P(Y) changes, P(X|Y) stays same
- **Concept drift**: P(Y|X) changes over time

**Mitigation**:
```
1. Monitor Performance
   - Detect performance degradation
   - Alert when model drifts

2. Retraining
   - Periodically retrain on new data
   - Adapt to distribution changes

3. Domain Adaptation
   - Use transfer learning
   - Adapt from training to deployment domain

4. Robust Models
   - Train on diverse datasets
   - Handle variations better
```

### Out-of-Distribution Detection

```
System should recognize when input is outside training distribution

Example:
Facial recognition trained on adult faces
Given: Baby's face
Should: Flag as out-of-distribution
Not: Make confident wrong prediction
```

### Failure Modes and Testing

#### Common Failure Modes

```
1. Edge Cases
   - Unusual inputs not well represented
   - Example: Facial recognition with masks, sunglasses

2. Rare Events
   - Infrequent in training data
   - System unprepared
   - Example: Autonomous vehicle in extreme weather

3. Boundary Cases
   - At decision boundaries
   - Model uncertain
   - Example: Borderline medical diagnosis

4. Cascading Failures
   - Error in one component affects others
   - Multiplies impact
```

#### Testing Approaches

```
1. Comprehensive Testing
   - Normal cases
   - Edge cases
   - Adversarial examples
   - Out-of-distribution inputs
   - Rare scenarios

2. Stress Testing
   - Performance under load
   - With limited resources
   - In adverse conditions

3. Sensitivity Analysis
   - How sensitive to input changes?
   - How robust are decisions?
   - What breaks the system?

4. Long-term Testing
   - Does model drift over time?
   - Performance degradation?
   - New failure modes emerge?
```

### Safety by Design

```
From start of development:

1. Hazard Analysis
   - Identify potential harms
   - Assess severity and likelihood

2. Risk Mitigation
   - Design controls into system
   - Implement safeguards early
   - Not bolted-on afterwards

3. Redundancy
   - Backup systems
   - Multiple decision pathways
   - Fail-safe defaults

4. Monitoring and Response
   - Continuous monitoring
   - Detection of anomalies
   - Quick response protocols
```

---

## Privacy and Security

### Privacy Concerns with AI

#### 1. Data Collection

```
Privacy Violation:
- Collecting more data than necessary
- Hidden data collection
- No informed consent

Solution:
- Data minimization
- Transparent collection
- Explicit consent
- Opt-in rather than opt-out
```

#### 2. Inference Attacks

```
Extracting information indirectly:

Example: Membership Inference
- Is person X in training dataset?
- Use model behavior to infer

Example: Model Inversion
- Reconstruct training data from model
- Can violate privacy of individuals

Mitigation:
- Differential privacy
- Formal privacy guarantees
- Limit model queries
```

#### 3. Re-identification

```
Supposedly anonymized data can be de-anonymized

Example:
Anonymized medical records (names removed)
Combined with public records
Individuals re-identified

Solution:
- Differential privacy
- K-anonymity (indistinguishable from K-1 others)
- L-diversity (diverse sensitive values)
- Strong anonymization techniques
```

### Differential Privacy

**Concept**: Add noise to protect individual privacy while maintaining data utility.

$$\epsilon \text{-differential privacy}: $$
$$P(\text{algorithm}(D) \in S) \leq e^\epsilon \times P(\text{algorithm}(D') \in S)$$

Where D and D' differ by one record.

**Interpretation**:
- Smaller ε = stronger privacy
- ε = 0: Perfect privacy (no information)
- ε = 1: Reasonable privacy (typical threshold)
- ε > 10: Very weak privacy

**Example**:
```
Query: "What's the average age?"
Mechanism: Compute average, add Laplace noise
Result: Privacy guarantee for each individual
```

**Techniques**:
```
1. Laplace Mechanism
   - Add Laplace noise proportional to sensitivity
   
2. Exponential Mechanism
   - For non-numeric outputs
   - Weight options by utility
   
3. Composition
   - Multiple queries
   - Privacy budget depletes
   - Total privacy guaranteed
```

### Federated Learning

**Concept**: Train models without centralizing data.

```
Traditional ML:
Data → Central Server → Train Model → Use Model
Privacy Risk: All data in one place

Federated Learning:
Device 1: Data → Train locally
Device 2: Data → Train locally
Device N: Data → Train locally
         ↓
    Aggregate updates → Global Model

Privacy Benefit: Raw data never leaves device
```

**Trade-offs**:
```
Pros:
- Strong privacy guarantees
- Data remains on device
- Decentralized control
- User trust

Cons:
- More complex training
- Communication overhead
- Harder to debug
- Model quality may suffer
```

### Security Threats

#### Model Extraction

```
Attacker queries model
Learns model behavior
Recreates functionality without authorization

Mitigation:
- Rate limiting
- Anomaly detection
- Query logging
- Legal protections
```

#### Poisoning Attacks

```
Attacker adds malicious training data
Model learns wrong behavior
Influences predictions

Example:
Inject biased data in training
Model learns discrimination

Mitigation:
- Data validation
- Anomaly detection
- Robust training methods
- Data provenance tracking
```

#### Trojan/Backdoor Attacks

```
Model trained with hidden malicious behavior
Triggers on specific input pattern

Example:
Facial recognition trained to fail for specific person
Or Autonomous vehicle responds to specific signal

Mitigation:
- Model transparency
- Testing with diverse inputs
- Behavioral verification
- Source code review
```

---

## Accountability and Governance

### Responsibility Assignment

**Challenge**: When AI causes harm, who is responsible?

```
Stakeholder Chain:
1. Researcher: Created the model/algorithm
2. Developer: Built the system
3. Deployer: Deployed the system
4. Operator: Used the system
5. Affected Party: Experienced harm

Different models for assigning responsibility:
- Strict liability: Deployer always responsible
- Negligence: Responsible if failed duty of care
- Shared responsibility: Multiple parties share liability
```

### Regulatory Frameworks

#### EU AI Act

```
Risk-based approach:

Prohibited AI:
- Social scoring
- Real-time biometric identification (mostly)
- Other high-risk applications

High-Risk AI:
- Biometric systems
- Hiring systems
- Educational placement
- Credit assessment
- Employment management
- Asylum and immigration
- Critical infrastructure
- Law enforcement

Requirements:
- Risk assessments
- Documentation
- Human oversight
- Transparency
- Regular testing and monitoring
```

#### GDPR (General Data Protection Regulation)

```
Applies to AI systems using personal data:

Rights:
- Right to access (know what data collected)
- Right to deletion ("right to be forgotten")
- Right to explanation (for automated decisions)
- Right to rectification (correct errors)

Requirements:
- Data minimization
- Purpose limitation
- Storage limitation
- Security measures
- Breach notification
```

#### Algorithmic Accountability Laws

```
Singapore:
- Fairness, Ethics, Accountability, Transparency framework

New York City:
- Bias audit requirements for hiring algorithms

US:
- NIST AI Risk Management Framework
- Various sector-specific guidelines
```

### Ethical Review Boards

**Similar to Research Ethics Committees**:
```
Review AI systems before deployment
Assess:
- Potential harms and benefits
- Fairness and bias
- Privacy and security
- Transparency and explainability
- Compliance with regulations

Decision: Approve, request modifications, or reject
```

### Audit and Compliance

```
Internal:
- Regular audits by internal teams
- Performance monitoring
- Bias assessments
- Security reviews

External:
- Third-party audits
- Academic research
- Government inspection
- Public certification

Documentation:
- Model cards
- Data sheets
- Impact assessments
- Audit trails
```

---

## Specific AI Ethics Issues

### 1. Autonomous Weapons Systems

**Issue**: Machines making kill decisions without human control

```
Concerns:
- Lack of accountability
- Difficulty targeting civilians vs. combatants
- Proliferation and arms race
- Lowered threshold for armed conflict

Positions:
- Supporters: Can be more precise, reduce civilian casualties
- Critics: Unacceptable, call for international ban
- Middle: Allow defensive only, maintain human control
```

### 2. Deepfakes and Synthetic Media

**Issue**: AI-generated fake videos and audio

```
Harms:
- Misinformation and propaganda
- Identity theft
- Non-consensual synthetic pornography
- Political manipulation
- Harassment

Mitigation:
- Detection technology
- Media literacy
- Watermarking and authentication
- Legal penalties
- Platform responsibility
```

### 3. Surveillance and Social Control

**Issue**: AI-powered mass surveillance systems

```
Risks:
- Chilling effects on free speech
- Political repression
- Discrimination in policing
- Loss of anonymity
- Psychological impact

Examples:
- Facial recognition in public spaces
- Predictive policing
- Social credit systems
- Location tracking

Safeguards:
- Legal limitations
- Warrant requirements
- Transparency
- Public oversight
- Data minimization
```

### 4. Autonomous Vehicles

**Issue**: Safety and ethical decisions

```
Questions:
- When should self-driving cars be deployed?
- How to handle unavoidable accidents?
- Who is responsible for harm?
- Transparency about safety limitations

Ethical Dilemmas:
Trolley Problem: Choose whose lives to spare?
- Hit group on left?
- Hit group on right?
- Make random choice?
- All equally bad?

Industry response:
- Can't ethically program choices
- Minimize accidents through safe design
- Let humans (manually driving) make choices
```

### 5. AI and Employment

**Issue**: Job displacement and changing labor market

```
Harms:
- Unemployment from automation
- Wage pressure
- Deskilling
- Reduced worker bargaining power

Benefits:
- Safer working conditions
- More productive economy
- New job creation
- Human focus on creative work

Concerns:
- Unequal distribution of benefits
- Transition challenges
- Retraining difficulties
- Wealth concentration

Solutions:
- Education and retraining programs
- Progressive taxation
- Portable benefits
- Universal basic income debates
- Worker participation in decisions
```

### 6. AI in Healthcare

**Issue**: Medical decisions and patient care

```
Ethical Considerations:
- Accuracy and safety
- Transparency and trust
- Patient autonomy
- Equity in medical access
- Bias in treatment
- Privacy of health data

Regulations:
- FDA approval for medical devices
- Clinical validation required
- Post-market surveillance
- Adverse event reporting

Best Practices:
- Human doctors retain final decision
- Explain reasoning to patients
- Address biases in training data
- Protect patient privacy
- Obtain informed consent
```

### 7. AI and Criminal Justice

**Issue**: Risk assessment and sentencing algorithms

```
Concerns:
- Perpetuating historical discrimination
- Black box decisions affecting freedom
- No transparency for defendants
- Can't challenge algorithmic evidence

Examples:
- COMPAS algorithm: Recidivism prediction
  Studies show racial bias in predictions
  Yet used in sentencing decisions

- Predictive policing:
  Increases patrols in biased-identified areas
  Creates self-fulfilling prophecy
  Perpetuates discrimination

Requirements:
- Transparency of algorithms
- Right to challenge
- Explainability of decisions
- Regular bias audits
- Human oversight
```

---

## Frameworks and Guidelines

### IEEE's Ethically Aligned Design

```
Principles:
1. Human Rights: Respect rights and dignity
2. Well-being: Benefit human flourishing
3. Data Agency: Support data agency and governance
4. Effectiveness: Optimize AI effectiveness with human wellbeing
5. Accountability: Maintain accountability and governance
```

### Google's AI Principles

```
Beneficial: Should be socially beneficial
Accountable: Should uphold high standards
Aware of Limitations: Honest about capabilities and limitations
Fair: Should avoid creating or reinforcing bias
Safe: Should be safe and secure
```

### Microsoft's AI Ethics Principles

```
Accountability: AI systems should have clear accountability
Transparency: AI systems should be transparent
Fairness: AI systems should be fair
Reliability and Safety: AI systems should be reliable and safe
Privacy and Security: AI systems should respect privacy
```

### NIST AI Risk Management Framework

```
Map:
- Identify risks relevant to AI system
- Understand risk landscape

Measure:
- Assess magnitude of risks
- Quantify impact and likelihood

Manage:
- Develop risk management strategies
- Implement controls

Monitor:
- Ongoing risk monitoring
- Update as conditions change
```

---

## Case Studies

### Case Study 1: COMPAS Recidivism Algorithm

**Background**:
- Risk assessment tool used in criminal justice
- Predicts likelihood of defendant reoffending
- Used in sentencing and parole decisions

**Controversy**:
- ProPublica investigation found racial bias
- Black defendants rated higher risk than white defendants
- Even when they reoffended at similar rates

**Impact**:
- Widespread criticism of algorithmic bias
- Sparked research on fairness in ML
- Highlighted need for transparency in criminal justice
- Raised questions about accountability

**Lessons**:
- Fairness metrics matter and can conflict
- Bias in training data propagates
- Transparency crucial in high-stakes decisions
- Need for external audits
- Human review necessary

### Case Study 2: Amazon's Biased Hiring Algorithm

**Background**:
- Amazon built AI system to screen job applications
- Particularly for technical roles
- Used historical hiring decisions as training data

**Problem**:
- System penalized female applicants
- Tech industry historically male-dominated
- AI learned this historical bias
- Discriminated against qualified women

**Discovery**:
- Researchers found bias during auditing
- Amazon acknowledged the problem
- Disabled the system

**Lessons**:
- Historical data encodes past discrimination
- Bias testing essential before deployment
- Need for diverse development teams
- Audits prevent harm
- Sometimes best to use fair alternatives

### Case Study 3: Facial Recognition Bias

**Background**:
- Study of major facial recognition systems
- Tested on diverse face images

**Findings**:
- Higher error rates on darker-skinned faces
- Particularly women with darker skin
- Up to 34% error vs. 1% for white males
- Used by law enforcement

**Consequences**:
- Wrongful arrests based on misidentification
- Disproportionate impact on minorities
- Prompted calls for regulation
- Led to policy changes in some jurisdictions

**Lessons**:
- Test on diverse populations
- Don't deploy unequal systems
- Underrepresented groups need attention
- Bias has real-world consequences
- Fairness can't be afterthought

### Case Study 4: YouTube's Recommendation Algorithm

**Background**:
- YouTube's algorithm recommends videos
- Optimizes for engagement
- Radicalizing effect suspected

**Problem**:
- Algorithm recommended extremist content
- Particularly to young, vulnerable users
- Fueled radicalization
- Concerns about content spread

**Issues**:
- Optimizing only for engagement harmful
- No consideration of content quality
- Lack of transparency
- Difficult to combat false information

**Response**:
- YouTube adjusted recommendation algorithm
- Reduced recommendations of borderline content
- Increased authoritative sources
- Better transparency
- Still ongoing issues

**Lessons**:
- Engagement not only objective
- Broader social impact matters
- Transparency important
- Recommendation systems have power
- Need safety measures in place

---

## Practice Problems

### Problem 1: Bias Identification and Mitigation

**Scenario**: Credit lending AI system

```
Data: 5 years of historical loan decisions
Target: Predict loan approval

Issues to address:
1. Identify potential biases in data
2. Identify demographic disparities
3. Propose pre-processing, in-processing, post-processing fixes
4. Design fairness monitoring system
5. Document trade-offs between accuracy and fairness
```

### Problem 2: Explainability Requirements

**Scenario**: Medical diagnosis AI for rare disease

```
Requirements:
1. Explain decision for patient "Alice"
   - Why did system recommend treatment X?
   - What would need to change for different recommendation?
   
2. Create documentation:
   - Model card
   - Limitations and failure modes
   - Performance across demographic groups
   
3. Design explanation interface for doctors
   - Should highlight important features
   - Should show confidence level
   - Should allow challenge/override
```

### Problem 3: Safety and Robustness

**Scenario**: Autonomous vehicle perception system

```
Tasks:
1. Identify failure modes
   - Adverse weather
   - Pedestrians with unconventional shapes
   - Rare scenarios
   
2. Design testing regime
   - Normal conditions
   - Edge cases
   - Adversarial inputs
   
3. Create contingency plans
   - How to handle sensor failures?
   - What happens with unexpected objects?
   - Fallback to human control?
```

### Problem 4: Privacy Design

**Scenario**: Personalized recommendation system with user data

```
Design Privacy-Preserving System:
1. Minimize data collection
   - What data is truly needed?
   - Remove unnecessary fields
   
2. Implement privacy techniques
   - Differential privacy for recommendations?
   - Federated learning options?
   - Anonymization techniques?
   
3. Create governance
   - Consent mechanisms
   - Data retention policies
   - Deletion procedures
   - Breach response
```

### Problem 5: Accountability Framework

**Scenario**: Deploying employment screening AI

```
Design accountability system:
1. Responsibility assignment
   - Who is accountable for harms?
   - What are liability limits?
   
2. Regulatory compliance
   - Which laws apply?
   - What documentation needed?
   
3. Governance structure
   - Ethical review board requirements
   - Audit procedures
   - Monitoring systems
   
4. Redress mechanisms
   - How do impacted people complain?
   - How are grievances resolved?
   - What recourse available?
```

### Problem 6: Ethical Dilemma Analysis

**Scenario**: Develop AI for online content moderation

```
Tensions to address:
1. Free speech vs. Safety
   - How much content removal justified?
   - Who decides?
   
2. Transparency vs. Gaming
   - Explain moderation decisions transparently?
   - Risk people gaming the system?
   
3. Global Applicability
   - Different laws in different countries
   - Different cultural norms
   - Whose values should the system reflect?
   
4. Scale vs. Accuracy
   - AI faster but makes mistakes
   - Humans more accurate but can't scale
   - What's acceptable error rate?
```

---

## Key Takeaways

1. **Ethics is not optional**
   - Must consider from start of development
   - Not bolt-on afterwards
   - Central to successful AI systems

2. **Multiple stakeholders involved**
   - Developers, deployers, users, affected populations
   - All deserve consideration
   - Need inclusive processes

3. **Fairness is complex**
   - No single definition
   - Different fairness metrics conflict
   - Context-dependent choices needed
   - Transparency about trade-offs important

4. **Transparency enables accountability**
   - Model cards and data sheets
   - Explainability of decisions
   - Audit capabilities
   - Public disclosure appropriate

5. **Safety requires design**
   - Testing and monitoring
   - Graceful failure modes
   - Human oversight
   - Continuous improvement

6. **Privacy matters**
   - Data minimization
   - Strong protections
   - Informed consent
   - User control

7. **Regulation is emerging**
   - EU AI Act
   - GDPR
   - Sector-specific rules
   - International efforts ongoing

8. **Business case for ethics**
   - User trust
   - Regulatory compliance
   - Risk reduction
   - Reputation protection
   - Sustainability

---

## Interview Tips

1. **Discuss real trade-offs** not simplistic answers
   - Fairness vs. accuracy tensions
   - Transparency vs. complexity
   - Privacy vs. functionality

2. **Know practical examples** of AI ethics issues
   - COMPAS, Amazon hiring, facial recognition
   - What went wrong and why
   - What solutions could help

3. **Understand technical mitigations**
   - How to address bias
   - Privacy-preserving techniques
   - Safety testing approaches

4. **Recognize limitations of solutions**
   - No perfect fairness definition
   - Trade-offs unavoidable
   - Continuous monitoring needed

5. **Take ethics seriously**
   - Not just compliance checkbox
   - Central to good AI systems
   - Interconnected with technical excellence

6. **Consider context**
   - Different domains have different concerns
   - High-stakes applications need more scrutiny
   - One-size-fits-all approaches insufficient

---

## References and Further Reading

- Russell & Norvig: "Artificial Intelligence: A Modern Approach" (Chapter 27)
- Vallor & van de Poel: "Ethics and AI"
- Selbst & Barocas: "The Watered Down Ethics of Artificial Intelligence"
- Pearl: "The Book of Why" (causality and responsibility)
- Goodman & Flaxman: "European Union Regulations on Algorithmic Decision-making"
- NIST AI Risk Management Framework
- Partnership on AI resources
- AI Now Institute reports
- Brookings Institution AI governance reports

---

[← Back to AI Basics](./README.md) | [Previous: Knowledge Representation](./KnowledgeRepresentation.md) | [Next: Machine Learning →](../MachineLearning/README.md)
