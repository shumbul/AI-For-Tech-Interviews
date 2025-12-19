# Text Classification

## 📚 Overview

**Text Classification** = Assigning predefined categories to text documents.

**Goal:** Learn mapping from text → label

```
Input: "This movie was absolutely amazing! I loved it!"
Task: Sentiment classification
Output: POSITIVE

Input: "Your transaction has been processed successfully"
Task: Spam/Ham classification
Output: HAM

Input: "New breakthrough in quantum computing announced"
Task: Topic classification
Output: SCIENCE
```

### Common Applications

```
Sentiment Analysis:
├─ Product reviews → positive/negative/neutral
├─ Social media posts → sentiment
├─ Customer feedback → satisfaction level
└─ Movie reviews → rating (1-5 stars)

Document Classification:
├─ Email → spam/ham
├─ News → topic (sports, politics, tech, etc.)
├─ Medical records → disease category
└─ Job applications → relevant/irrelevant

Intent Classification:
├─ Chatbots → user intent
├─ Search queries → intent (informational vs transactional)
└─ Customer support → problem category

Toxicity/Safety:
├─ Toxic comments → toxic/non-toxic
├─ NSFW content detection
└─ Hate speech detection
```

### Challenge Complexity

```
Simple (2-class):
Spam/Ham
Positive/Negative

Medium (multi-class):
Sentiment: positive, negative, neutral
News topic: sports, politics, tech, entertainment, health

Hard (multi-label):
Email: [urgent, important, work, follow-up]
Product: [electronics, discounted, new-arrival, black-friday]
Can have multiple labels per document

Very hard (imbalanced):
Fraud detection: 99.9% normal, 0.1% fraud
Rare disease detection: 99% healthy, 1% disease
```

---

## 🔧 Traditional Approaches

### Bag of Words + Naive Bayes

**Approach:** Count word frequencies, use Bayes' theorem.

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# Training data
texts = [
    "This movie was amazing! I loved it.",
    "Terrible film, waste of time",
    "Great story, terrible acting",
    "Worst movie ever made"
]
labels = ['positive', 'negative', 'mixed', 'negative']

# Pipeline
pipeline = Pipeline([
    ('vectorizer', CountVectorizer(max_features=1000)),
    ('classifier', MultinomialNB())
])

# Train
pipeline.fit(texts, labels)

# Predict
predictions = pipeline.predict(['Great film!'])  # ['positive']

# Probabilities
probs = pipeline.predict_proba(['Great film!'])
# [[0.1, 0.85, 0.05]]  (12% positive, 85% negative, 5% mixed)
```

**How it works:**

```
Step 1: Vectorization (Bag of Words)
"This movie was amazing" → [0, 1, 0, 0, 1, 0, 0, 1, 0, ...]
                              │  │     │     │  │
                            amazing  movie  this was

Text becomes sparse vector (word counts)

Step 2: Naive Bayes Training
Count words in each class:

Positive documents:
- "amazing": appears in 5 docs → P(amazing|positive) = 5/100
- "terrible": appears in 0 docs → P(terrible|positive) ≈ 0.001
- "great": appears in 4 docs → P(great|positive) = 4/100

Negative documents:
- "terrible": appears in 8 docs → P(terrible|negative) = 8/50
- "amazing": appears in 1 doc → P(amazing|negative) = 1/50
- "great": appears in 0 docs → P(great|negative) ≈ 0.001

Step 3: Prediction (Bayes' rule)
Text: "amazing and great"

P(positive|text) ∝ P(text|positive) × P(positive)
                 = P(amazing|positive) × P(great|positive) × P(positive)
                 = 0.05 × 0.04 × 0.5
                 = 0.001

P(negative|text) ∝ P(text|negative) × P(negative)
                 = P(amazing|negative) × P(great|negative) × P(negative)
                 = 0.02 × 0.001 × 0.5
                 = 0.00001

Result: P(positive|text) > P(negative|text) → POSITIVE
```

**Pros & Cons:**

| Aspect | Rating |
|--------|--------|
| **Speed** | ⭐⭐⭐⭐⭐ Very fast |
| **Simplicity** | ⭐⭐⭐⭐⭐ Very simple |
| **Accuracy** | ⭐⭐⭐ Moderate |
| **Interpretability** | ⭐⭐⭐⭐⭐ Can see weights |
| **Data requirement** | ⭐⭐⭐ Small data OK |
| **Context handling** | ⭐⭐ Ignores word order |
| **Negation handling** | ⭐⭐ Fails ("not good" = "good") |

### TF-IDF + SVM

**Approach:** Weight words by importance, use SVM for classification.

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline

# TF-IDF: Weight words by rarity
# Common words (the, a) → low weight
# Rare words (quantum, breakthrough) → high weight

pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
    ('svm', LinearSVC(C=1.0))
])

pipeline.fit(texts, labels)
predictions = pipeline.predict(['Quantum computing breakthrough'])

# TF-IDF helps: "quantum computing" rare and informative
# → High weight in vector
# → Better classification
```

**TF-IDF formula:**

```
TF-IDF(term, doc) = TF(term, doc) × IDF(term)

TF (Term Frequency):
- How often term appears in doc
- TF = count(term, doc) / total_words_in_doc

IDF (Inverse Document Frequency):
- How rare term is across corpus
- IDF = log(total_docs / docs_containing_term)

Example:
Corpus: 1000 documents
"quantum" in 10 docs → IDF = log(1000/10) = log(100) ≈ 4.6
"the" in 980 docs → IDF = log(1000/980) ≈ 0.02

Document: "quantum computing quantum breakthrough"
TF("quantum") = 2/4 = 0.5
TF("the") = 0/4 = 0
TF-IDF("quantum") = 0.5 × 4.6 = 2.3 (high weight!)
TF-IDF("the") = 0 × 0.02 = 0 (zero weight)
```

**SVM (Support Vector Machine):**

```
Finds hyperplane maximally separating classes

2D example (for visualization):
Positive class: ■■■
Negative class: ●●●

SVM finds line best separating them:
■ ■ ■ │ ● ● ●
       │
       ▼ Hyperplane

Margin (space from line to nearest points) maximized
Fewer misclassifications

For text:
Dimensions = vocabulary size (5000)
Points = documents (TF-IDF vectors)
Classes = sentiment, topic, etc.

Hyperplane is (almost) impossible to visualize, but same idea
```

**Pros & Cons:**

| Aspect | Rating |
|--------|--------|
| **Speed** | ⭐⭐⭐⭐ Fast |
| **Accuracy** | ⭐⭐⭐⭐ Good |
| **Interpretability** | ⭐⭐⭐ Can see weights |
| **Data requirement** | ⭐⭐⭐⭐ Medium data OK |
| **Handles high dimensions** | ⭐⭐⭐⭐ Designed for it |
| **Negation handling** | ⭐⭐ Still struggles |
| **Context handling** | ⭐⭐⭐ Bigrams help |

---

## 🧠 Deep Learning Approaches

### CNN for Text Classification

**Idea:** Use convolutional filters to extract n-gram features.

```
Input text: "This movie is great"
Embeddings: [w1, w2, w3, w4] (each word → vector)

1D Convolution with filter size 2 (bigrams):
[w1, w2] → conv → f1
[w2, w3] → conv → f2
[w3, w4] → conv → f3

Filters learn patterns:
- Filter 1: Learns positive sentiment phrases
- Filter 2: Learns negative sentiment phrases
- Filter 3: Learns intensifiers ("very", "extremely")

Max pooling: Take maximum activation
→ [max(f1, f2, f3), max(...), max(...)]

Dense layers learn classification

Result:
Multiple filters capture different n-gram patterns
Parallel processing (faster than RNN)
Good for short-medium texts
```

**Implementation:**

```python
import torch
import torch.nn as nn

class CNNTextClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, num_filters, filter_sizes, num_classes):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        # Multiple convolutional layers (different filter sizes)
        self.convs = nn.ModuleList([
            nn.Conv1d(embedding_dim, num_filters, size)
            for size in filter_sizes
        ])
        
        self.fc = nn.Linear(num_filters * len(filter_sizes), num_classes)
        self.dropout = nn.Dropout(0.3)
    
    def forward(self, text):
        # Embedding
        embedded = self.embedding(text)  # (batch, seq_len, embedding_dim)
        embedded = embedded.permute(0, 2, 1)  # (batch, embedding_dim, seq_len)
        
        # Convolutions
        conv_outputs = []
        for conv in self.convs:
            # Conv → ReLU → MaxPool
            conv_out = torch.relu(conv(embedded))  # (batch, num_filters, seq_len-filter_size+1)
            pooled = torch.max_pool1d(conv_out, conv_out.size(2))  # (batch, num_filters, 1)
            conv_outputs.append(pooled.squeeze(2))
        
        # Concatenate all filter outputs
        cat = torch.cat(conv_outputs, dim=1)  # (batch, num_filters*len(filters))
        
        # Classification
        out = self.dropout(cat)
        logits = self.fc(out)
        
        return logits

# Usage
model = CNNTextClassifier(
    vocab_size=10000,
    embedding_dim=100,
    num_filters=100,
    filter_sizes=[2, 3, 4, 5],  # Different n-gram sizes
    num_classes=2  # positive/negative
)
```

### RNN/LSTM for Text Classification

**Idea:** Process words sequentially, maintain context.

```
Input: "This movie is absolutely terrible"

Embedding:
"This" → [0.1, -0.2, 0.5, ...]
"movie" → [0.3, 0.1, -0.1, ...]
...

LSTM processing:
h_0 = zeros
h_1 = LSTM("This", h_0)
h_2 = LSTM("movie", h_1)  ← Knows about "This"
h_3 = LSTM("is", h_2)     ← Knows about "This" and "movie"
h_4 = LSTM("absolutely", h_3)
h_5 = LSTM("terrible", h_4)  ← Full context!

Final hidden state h_5 contains:
- Entire sequence information
- "This is about a movie"
- "terrible is the negative opinion"

Classification:
logits = FC(h_5)
prediction = softmax(logits)
```

**Implementation:**

```python
class RNNTextClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes, num_layers=2):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim, num_layers,
            batch_first=True, dropout=0.3
        )
        
        self.fc = nn.Linear(hidden_dim, num_classes)
        self.dropout = nn.Dropout(0.3)
    
    def forward(self, text):
        # Embedding
        embedded = self.embedding(text)  # (batch, seq_len, embedding_dim)
        
        # LSTM
        _, (hidden, _) = self.lstm(embedded)  # hidden: (num_layers, batch, hidden_dim)
        
        # Take last layer's hidden state
        last_hidden = hidden[-1]  # (batch, hidden_dim)
        
        # Classification
        out = self.dropout(last_hidden)
        logits = self.fc(out)
        
        return logits
```

### Transformer-based Classification

**Idea:** Use pre-trained BERT/GPT for state-of-the-art performance.

```python
from transformers import AutoTokenizer, AutoModel
import torch.nn as nn

class BertTextClassifier(nn.Module):
    def __init__(self, model_name='bert-base-uncased', num_classes=2):
        super().__init__()
        
        # Pre-trained BERT
        self.bert = AutoModel.from_pretrained(model_name)
        
        # Classification head
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(768, num_classes)  # BERT hidden size = 768
    
    def forward(self, input_ids, attention_mask):
        # BERT forward
        outputs = self.bert(input_ids, attention_mask)
        
        # Take [CLS] token (first token)
        cls_output = outputs.last_hidden_state[:, 0]  # (batch, 768)
        
        # Classification
        out = self.dropout(cls_output)
        logits = self.fc(out)
        
        return logits

# Usage
tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
model = BertTextClassifier(num_classes=2)

text = "This movie is absolutely amazing!"
inputs = tokenizer(text, return_tensors='pt', max_length=512, truncation=True)
logits = model(**inputs)
prediction = torch.argmax(logits, dim=1)  # [1] = positive
```

**Why transformers better:**

| Aspect | RNN | Transformer |
|--------|-----|-------------|
| **Parallel processing** | Sequential | Parallel (fast) |
| **Long-range context** | ⭐⭐⭐ (vanishing gradient) | ⭐⭐⭐⭐⭐ (attention) |
| **Pre-training benefit** | Limited | Huge (transfer learning) |
| **Training time** | Medium | Can be slow (but pre-trained) |
| **Fine-tuning** | Need more data | Works with little data |
| **Performance** | ⭐⭐⭐ Good | ⭐⭐⭐⭐⭐ Excellent |

---

## 😊 Sentiment Analysis

**Specialized text classification for emotions/opinions.**

### Aspect-Based Sentiment

Sentiment can differ by aspect:

```
Text: "The food was delicious but service was terrible"

Overall sentiment: MIXED or NEGATIVE

Aspect-based:
- Food: POSITIVE (delicious)
- Service: NEGATIVE (terrible)
- Ambiance: NEUTRAL (not mentioned)
- Price: NEUTRAL (not mentioned)

Structure:
Aspect → Target
Service → terrible
Food → delicious

Sentiment analysis per aspect allows detailed feedback
Useful for: Restaurant reviews, product feedback, etc.
```

### Emotion Detection

Multi-class sentiment with fine-grained emotions:

```
Classes (from Plutchik's wheel of emotions):
1. Joy
2. Sadness
3. Anger
4. Fear
5. Surprise
6. Disgust
7. Trust
8. Anticipation

Text: "I'm so excited about the new product release!"
Emotion: JOY + ANTICIPATION

Text: "The accident was terrible, I hope everyone is okay"
Emotion: FEAR + SADNESS + TRUST (hope)
```

### Sarcasm Detection

Harder variant where literal text contradicts sentiment:

```
Text: "Oh great, another delay. Just what I needed."
Literal: Positive words ("great", "needed")
Actual sentiment: NEGATIVE (sarcasm)

Challenge: Models often miss sarcasm

Solution:
1. Larger context (previous tweets)
2. User profile (known for sarcasm?)
3. Special tokens or punctuation (!!)
4. Pre-trained models on sarcasm data
```

---

## ⚙️ Classification Techniques

### Hierarchical Classification

Classify documents in stages:

```
Level 1: Coarse categories
├─ Sports
├─ Politics
├─ Technology
└─ Entertainment

Level 2: Fine-grained subcategories
Technology:
├─ Hardware
├─ Software
├─ AI/ML
└─ Cybersecurity

Process:
1. Classify into main category (high accuracy, simple)
2. Classify into subcategory (lower accuracy, but helps)
3. Can use error recovery (if Level 1 wrong, Level 2 harder)

Advantage:
- Faster inference (stop at Level 1 if confidence high)
- Better accuracy (specialized models per category)
- Handles imbalance (rare categories get own classifier)
```

### Multi-label Classification

Document can belong to multiple classes:

```
Example: Email categorization
["urgent", "important", "work"]
["spam", "promotional"]
["archived", "star"]

Different from multi-class:
- Multi-class: One label per document
  Email is either spam or not spam
  
- Multi-label: Multiple labels per document
  Email can be both urgent AND important

Implementation:
- Standard: Predict P(class_i | text) independently
- Each class: Binary classification
- Threshold (e.g., 0.5): If P > 0.5, include label

Code:
```python
# Multi-label approach
model = BertTextClassifier(num_classes=5)  # 5 labels

logits = model(input_ids, attention_mask)  # (batch, 5)
probs = torch.sigmoid(logits)  # [0.2, 0.8, 0.6, 0.1, 0.9]

# Apply threshold
predictions = probs > 0.5  # [False, True, True, False, True]
# → Labels: class_1, class_2, class_4
```

---

## 📊 Imbalanced Data

**Challenge:** Classes have very different frequencies.

```
Example: Fraud detection
Total transactions: 1,000,000
Fraudulent: 1,000 (0.1%)
Legitimate: 999,000 (99.9%)

Naive classifier: "Always predict legitimate"
Accuracy: 99.9% (but useless!)
```

### Solutions

**1. Resampling:**

```python
# Oversampling minority class
from imblearn.over_sampling import RandomOverSampler

oversampler = RandomOverSampler()
X_resampled, y_resampled = oversampler.fit_resample(X, y)

# Result:
# Fraudulent: 1,000 → 999,000 (duplicated)
# Legitimate: 999,000 → 999,000
# Balanced, but risk of overfitting

# Undersampling majority class
from imblearn.under_sampling import RandomUnderSampler

undersampler = RandomUnderSampler()
X_resampled, y_resampled = undersampler.fit_resample(X, y)

# Result:
# Fraudulent: 1,000 → 1,000
# Legitimate: 999,000 → 1,000
# Balanced, but lose data
```

**2. Class weights:**

```python
# Give minority class higher weight in loss
class_weights = {
    0: 1.0,      # Legitimate
    1: 999.0     # Fraudulent (1000x rarer)
}

criterion = nn.CrossEntropyLoss(weight=torch.tensor(list(class_weights.values())))

# During training:
# Loss_fraud = 999 × loss_for_fraud
# Loss_legit = 1 × loss_for_legit
# Model learns to focus on rare class
```

**3. Evaluation metrics:**

```
Accuracy: Bad for imbalanced data
├─ 99.9% accurate by always predicting negative!

Better metrics:
├─ Precision: TP / (TP + FP)
│  → Of predicted fraud, how many true?
├─ Recall: TP / (TP + FN)
│  → Of actual fraud, how many caught?
├─ F1 Score: 2 × (Precision × Recall) / (Precision + Recall)
│  → Harmonic mean, good for imbalance
└─ AUC-ROC: Probability of correct ranking
   → How well does model separate classes?

Example:
Fraud detector (1000 frauds, 999,000 legitimate):

Model A (always predict negative):
  Accuracy: 99.9%
  Precision: N/A (no predictions)
  Recall: 0% (catches 0 frauds)
  F1: 0%

Model B (reasonable detector):
  Accuracy: 99%
  Precision: 80% (of 100 predicted fraud, 80 correct)
  Recall: 95% (of 1000 frauds, 950 caught)
  F1: 87% (good balance!)
```

---

## 💡 Interview Questions

### Conceptual Questions

**1. What's the difference between text classification, sentiment analysis, and emotion detection?**

*Good Answer:*
"These are related but distinct NLP tasks:

**Text Classification:**
- Generic task: Assign predefined labels to text
- Any categorical output
- Scope: Broad

Examples:
- Spam detection (spam/ham)
- News topic (sports/politics/tech)
- Intent classification (confirm order/change password)

Loss function: CrossEntropyLoss (multi-class)

**Sentiment Analysis:**
- Specialized text classification for opinions
- Detects positive/negative/neutral attitude
- Scope: Specific to emotional content

Examples:
- Movie reviews (1-5 stars)
- Product reviews (satisfied/unsatisfied)
- Customer feedback (happy/unhappy)

Nuances:
- Can be aspect-based (different sentiment per aspect)
- Handles negation ("not good" → negative)
- Sarcasm challenging

Loss function: CrossEntropyLoss (3 classes)

**Emotion Detection:**
- Even more specialized sentiment analysis
- Detects specific emotions
- Finer-grained than positive/negative
- Scope: Very specific (emotions)

Examples:
- 8 basic emotions (joy, sadness, anger, fear, surprise, disgust, trust, anticipation)
- 27-dimensional emotion wheel
- Emoji prediction from text

Nuances:
- Multi-label (text can express multiple emotions)
- Requires emotion-labeled training data
- Harder than sentiment

Loss function: BCEWithLogitsLoss (multi-label)

**Comparison Table:**

| Aspect | Text Classification | Sentiment Analysis | Emotion Detection |
|--------|---|---|---|
| **Labels** | Any categories | Positive/Negative/Neutral | 8+ emotions |
| **Focus** | Any content | Opinions only | Emotional state |
| **Scope** | Broad | Medium | Narrow |
| **Data needed** | Moderate | Moderate | High (specific) |
| **Difficulty** | Easy-Medium | Medium | Hard |
| **Use cases** | Email routing, topic detection | Review aggregation, monitoring | User experience, chatbots |

**Implementation example:**

```python
# Text classification (arbitrary labels)
class TextClassifier(nn.Module):
    def forward(self, x):
        logits = self.model(x)  # (batch, num_classes)
        return logits

# Loss: CrossEntropyLoss
criterion = nn.CrossEntropyLoss()
loss = criterion(logits, labels)

# Sentiment analysis (3 classes)
class SentimentAnalyzer(nn.Module):
    def forward(self, x):
        logits = self.model(x)  # (batch, 3)
        return logits

# Loss: Still CrossEntropyLoss
criterion = nn.CrossEntropyLoss()

# Emotion detection (multiple emotions)
class EmotionDetector(nn.Module):
    def forward(self, x):
        logits = self.model(x)  # (batch, 8) - multiple emotions
        return logits

# Loss: BCEWithLogitsLoss (each emotion independently)
criterion = nn.BCEWithLogitsLoss()
loss = criterion(logits, labels)  # labels: (batch, 8) binary
```

**When to use each:**

Use Text Classification:
- Routing tasks (which department should handle?)
- Topic detection (what is document about?)
- Intent classification (what does user want?)

Use Sentiment Analysis:
- Opinion mining (do people like this?)
- Brand monitoring (are people happy?)
- Quality feedback (is service good?)

Use Emotion Detection:
- Empathetic chatbots (understand user feelings)
- Content recommendation (match user mood)
- Mental health monitoring (detect depression signs)
"

**2. How would you handle class imbalance in a classification task?**

*Good Answer:*
"Class imbalance is when classes have very different frequencies. Here's a comprehensive approach:

**Problem:**
Fraud detection: 0.1% fraud, 99.9% legitimate
Disease detection: 1% positive, 99% negative
Rare disease: 0.01% sick, 99.99% healthy

Naive classifier always predicts majority class:
- Accuracy: 99%+ (but useless!)
- Recall: 0% (catches no rare cases)

**Solutions (in priority order):**

**1. Use better evaluation metrics:**

```python
# Wrong metrics for imbalance:
accuracy = (TP + TN) / (TP + TN + FP + FN)
# Always high for majority class

# Right metrics:
precision = TP / (TP + FP)  # Of predicted positive, how many correct?
recall = TP / (TP + FN)     # Of actual positive, how many caught?
f1 = 2 × (precision × recall) / (precision + recall)

# Best: ROC-AUC
# Measures ability to rank positive higher than negative
# Independent of class distribution

Code:
```python
from sklearn.metrics import f1_score, roc_auc_score

y_true = [0, 0, 0, 1, 1]
y_pred_probs = [0.1, 0.2, 0.15, 0.8, 0.9]

f1 = f1_score(y_true, y_pred > 0.5)  # 0.67
auc = roc_auc_score(y_true, y_pred_probs)  # 0.95
```

**2. Class weights:**

```python
# Make rare class loss higher
class_weight = total_samples / (num_classes × class_frequency)

For fraud:
- Legitimate: weight = 1,000,000 / (2 × 999,000) ≈ 0.5
- Fraud: weight = 1,000,000 / (2 × 1,000) = 500

During training, fraud loss is 500× more important

Code:
```python
from sklearn.utils.class_weight import compute_class_weight

class_weights = compute_class_weight(
    'balanced',
    classes=np.unique(y),
    y=y
)

# class_weights: [0.5, 500]
# Apply in loss:
criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights))
```

**3. Resampling:**

```python
# Oversampling (duplicate minority)
from imblearn.over_sampling import RandomOverSampler, SMOTE

# Random oversampling: duplicate minority examples
oversampler = RandomOverSampler(random_state=42)
X_over, y_over = oversampler.fit_resample(X, y)

# SMOTE: Synthesize new minority examples
# (interpolate between existing examples)
smote = SMOTE(random_state=42)
X_smote, y_smote = smote.fit_resample(X, y)

Result: Balanced dataset (but risk overfitting)

# Undersampling (remove majority)
from imblearn.under_sampling import RandomUnderSampler

undersampler = RandomUnderSampler(random_state=42)
X_under, y_under = undersampler.fit_resample(X, y)

Result: Smaller but balanced dataset
```

**4. Threshold tuning:**

```python
# Default threshold: 0.5
# For imbalanced, adjust:

# More conservative (higher threshold)
predictions = probs > 0.7  # Predict positive only if very confident
# Higher precision, lower recall

# More aggressive (lower threshold)
predictions = probs > 0.3  # Predict positive more often
# Lower precision, higher recall

Find threshold that optimizes F1 or business metric

Code:
```python
from sklearn.metrics import precision_recall_curve

precisions, recalls, thresholds = precision_recall_curve(y_true, y_scores)
f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
best_threshold = thresholds[np.argmax(f1_scores)]
```

**5. Ensemble methods:**

```python
# Combine multiple models
# Each trained on different data samples

from sklearn.ensemble import RandomForestClassifier

# Random forest automatically handles imbalance
# (constructs different trees on different samples)

rf = RandomForestClassifier(
    n_estimators=100,
    class_weight='balanced'
)
```

**Complete strategy:**

```python
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix
import torch
import torch.nn as nn

class ImbalancedClassifier:
    def __init__(self, model, y_train):
        self.model = model
        
        # 1. Compute class weights
        self.class_weights = compute_class_weight(
            'balanced',
            classes=np.unique(y_train),
            y=y_train
        )
        
        # 2. Loss with weights
        self.criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(self.class_weights, dtype=torch.float32)
        )
        
        # 3. Track best metrics
        self.best_f1 = 0
        self.best_threshold = 0.5
    
    def train_epoch(self, train_loader):
        for X_batch, y_batch in train_loader:
            logits = self.model(X_batch)
            loss = self.criterion(logits, y_batch)
            
            loss.backward()
            # ... optimizer step
    
    def find_best_threshold(self, val_loader):
        '''Find threshold that maximizes F1'''
        all_probs = []
        all_labels = []
        
        for X_batch, y_batch in val_loader:
            probs = torch.softmax(self.model(X_batch), dim=1)[:, 1]
            all_probs.append(probs.detach().numpy())
            all_labels.append(y_batch.numpy())
        
        all_probs = np.concatenate(all_probs)
        all_labels = np.concatenate(all_labels)
        
        # Try different thresholds
        best_f1 = 0
        for threshold in np.arange(0.1, 0.9, 0.05):
            preds = all_probs > threshold
            f1 = f1_score(all_labels, preds)
            
            if f1 > best_f1:
                best_f1 = f1
                self.best_threshold = threshold
    
    def evaluate(self, test_loader):
        '''Evaluate with best threshold'''
        all_probs = []
        all_labels = []
        
        for X_batch, y_batch in test_loader:
            probs = torch.softmax(self.model(X_batch), dim=1)[:, 1]
            all_probs.append(probs.detach().numpy())
            all_labels.append(y_batch.numpy())
        
        all_probs = np.concatenate(all_probs)
        all_labels = np.concatenate(all_labels)
        
        # Metrics
        f1 = f1_score(all_labels, all_probs > self.best_threshold)
        auc = roc_auc_score(all_labels, all_probs)
        tn, fp, fn, tp = confusion_matrix(all_labels, all_probs > self.best_threshold).ravel()
        
        return {
            'f1': f1,
            'auc': auc,
            'precision': tp / (tp + fp),
            'recall': tp / (tp + fn)
        }
```

**Recommendation:**

1. Always use F1-score, not accuracy
2. Use class weights (simplest)
3. Find best threshold on validation set
4. Monitor AUC-ROC as secondary metric
5. If still imbalanced, use SMOTE
6. Report precision/recall separately (not one metric)
"

### Implementation Questions

**3. Implement a sentiment analyzer using a pre-trained model.**

*Good Answer:*
```python
import torch
from transformers import AutoTokenizer, AutoModel
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

class SentimentAnalyzer(nn.Module):
    def __init__(self, model_name='bert-base-uncased', num_classes=3):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(768, num_classes)
    
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids, attention_mask)
        cls_output = outputs.last_hidden_state[:, 0]  # [CLS] token
        out = self.dropout(cls_output)
        logits = self.fc(out)
        return logits

class SentimentAnalyzerPipeline:
    def __init__(self, model_name='bert-base-uncased', num_classes=3, device='cuda'):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = SentimentAnalyzer(model_name, num_classes)
        self.model = self.model.to(device)
        
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=2e-5)
        self.criterion = nn.CrossEntropyLoss()
        
        self.class_names = ['negative', 'neutral', 'positive']
    
    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0
        
        for batch_texts, batch_labels in train_loader:
            # Tokenize
            encoded = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors='pt'
            )
            
            input_ids = encoded['input_ids'].to(self.device)
            attention_mask = encoded['attention_mask'].to(self.device)
            labels = batch_labels.to(self.device)
            
            # Forward
            logits = self.model(input_ids, attention_mask)
            loss = self.criterion(logits, labels)
            
            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    def evaluate(self, test_loader):
        self.model.eval()
        total_correct = 0
        total_samples = 0
        
        with torch.no_grad():
            for batch_texts, batch_labels in test_loader:
                encoded = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors='pt'
                )
                
                input_ids = encoded['input_ids'].to(self.device)
                attention_mask = encoded['attention_mask'].to(self.device)
                labels = batch_labels.to(self.device)
                
                logits = self.model(input_ids, attention_mask)
                predictions = torch.argmax(logits, dim=1)
                
                total_correct += (predictions == labels).sum().item()
                total_samples += labels.size(0)
        
        return total_correct / total_samples
    
    def predict(self, texts):
        '''Predict sentiment for texts'''
        self.model.eval()
        
        if isinstance(texts, str):
            texts = [texts]
        
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors='pt'
        )
        
        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)
        
        with torch.no_grad():
            logits = self.model(input_ids, attention_mask)
            probs = torch.softmax(logits, dim=1)
            predictions = torch.argmax(probs, dim=1)
        
        results = []
        for i, text in enumerate(texts):
            results.append({
                'text': text,
                'sentiment': self.class_names[predictions[i].item()],
                'confidence': probs[i].max().item(),
                'scores': {
                    name: score.item()
                    for name, score in zip(self.class_names, probs[i])
                }
            })
        
        return results if len(texts) > 1 else results[0]

# Usage
analyzer = SentimentAnalyzerPipeline(num_classes=3, device='cuda')

# Train
train_texts = [
    "This movie is amazing!",
    "Terrible film, waste of time",
    "It was okay, nothing special"
]
train_labels = torch.tensor([2, 0, 1])  # positive, negative, neutral

train_dataset = TensorDataset(train_texts, train_labels)
train_loader = DataLoader(train_dataset, batch_size=2)

for epoch in range(3):
    loss = analyzer.train_epoch(train_loader)
    print(f"Epoch {epoch+1}, Loss: {loss:.4f}")

# Predict
result = analyzer.predict("This is fantastic!")
print(result)
# Output:
# {
#     'text': 'This is fantastic!',
#     'sentiment': 'positive',
#     'confidence': 0.95,
#     'scores': {'negative': 0.01, 'neutral': 0.04, 'positive': 0.95}
# }
```

**4. Implement multi-label text classification.**

*Good Answer:*
```python
import torch
import torch.nn as nn

class MultiLabelClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim=100, hidden_dim=256, num_labels=5):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim, num_layers=2,
            batch_first=True, dropout=0.3
        )
        
        # Output layer for each label (independent)
        self.fc = nn.Linear(hidden_dim, num_labels)
    
    def forward(self, input_ids):
        embedded = self.embedding(input_ids)
        _, (hidden, _) = self.lstm(embedded)
        last_hidden = hidden[-1]
        logits = self.fc(last_hidden)
        return logits

class MultiLabelTrainer:
    def __init__(self, model, num_labels, device='cuda'):
        self.model = model.to(device)
        self.device = device
        self.num_labels = num_labels
        
        self.optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        # Binary cross-entropy for each label independently
        self.criterion = nn.BCEWithLogitsLoss()
    
    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0
        
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)
            
            # Forward
            logits = self.model(batch_x)  # (batch, num_labels)
            
            # Each label is independent binary classification
            loss = self.criterion(logits, batch_y.float())
            
            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    def predict(self, input_ids, threshold=0.5):
        '''Predict labels'''
        self.model.eval()
        
        with torch.no_grad():
            logits = self.model(input_ids)
            probs = torch.sigmoid(logits)  # Convert to probabilities
            predictions = probs > threshold  # Apply threshold
        
        return predictions, probs
    
    def evaluate(self, test_loader, threshold=0.5):
        '''Evaluate multi-label classifier'''
        self.model.eval()
        
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x = batch_x.to(self.device)
                preds, _ = self.predict(batch_x, threshold)
                
                all_preds.append(preds.cpu())
                all_targets.append(batch_y)
        
        all_preds = torch.cat(all_preds)
        all_targets = torch.cat(all_targets)
        
        # Compute metrics
        tp = (all_preds & all_targets).sum(dim=0)  # True positives per label
        fp = (all_preds & ~all_targets).sum(dim=0)  # False positives per label
        fn = (~all_preds & all_targets).sum(dim=0)  # False negatives per label
        
        precision = tp / (tp + fp + 1e-10)
        recall = tp / (tp + fn + 1e-10)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-10)
        
        return {
            'micro_f1': f1.mean().item(),
            'per_label_f1': f1.tolist()
        }

# Usage
model = MultiLabelClassifier(vocab_size=10000, num_labels=5)
trainer = MultiLabelTrainer(model, num_labels=5)

# Train data: each document has multiple labels
# Example: [1, 1, 0, 1, 0] means labels 0, 1, 3 are present

batch_x = torch.tensor([[1, 2, 3, 4, 5], [2, 3, 4, 5, 6]])
batch_y = torch.tensor([
    [1, 0, 1, 0, 1],  # Document 1: labels 0, 2, 4
    [0, 1, 1, 1, 0]   # Document 2: labels 1, 2, 3
])

# Training loop
loss = trainer.train_epoch([(batch_x, batch_y)])

# Prediction
preds, probs = trainer.predict(batch_x)
# preds shape: (batch, 5) - binary predictions for each label
# probs shape: (batch, 5) - probabilities for each label
```

---

## ✅ Best Practices

1. **Data preparation:**
   - Clean text (remove HTML, extra spaces)
   - Handle class imbalance
   - Use stratified splits (maintain class distribution)
   - Consistent preprocessing

2. **Model selection:**
   - Start simple (Naive Bayes, SVM)
   - Move to deep learning if needed
   - Use pre-trained models (BERT) when possible
   - Consider computational budget

3. **Training:**
   - Use appropriate loss functions (CE for multi-class, BCE for multi-label)
   - Apply class weights for imbalance
   - Monitor both accuracy and F1/AUC
   - Use early stopping
   - Gradient clipping for stability

4. **Evaluation:**
   - Never use accuracy alone (especially imbalanced)
   - Track precision/recall separately
   - Use F1-score for balanced view
   - Confusion matrix for detailed analysis
   - Cross-validation for small datasets

5. **Hyperparameter tuning:**
   - Learning rate: Start 1e-5 to 1e-3
   - Batch size: 16-64 for BERT, larger for simpler models
   - Epochs: Early stopping to prevent overfitting
   - Threshold tuning: Optimize for business metric

6. **Production considerations:**
   - Quantize models for faster inference
   - Batch predictions for efficiency
   - Monitor performance drift
   - Implement fallback strategies
   - Track prediction confidence

---

## ✨ Key Takeaways

1. **Text Classification** = Assigning categories to documents

2. **Sentiment Analysis** = Specialized classification for opinions

3. **N-gram + Naive Bayes** = Fast baseline

4. **TF-IDF + SVM** = Good traditional approach

5. **CNN** = Parallel n-gram extraction

6. **RNN/LSTM** = Sequential processing

7. **BERT/Transformers** = State-of-the-art performance

8. **Class imbalance** = Use F1, AUC, class weights, threshold tuning

9. **Aspect-based** = Different sentiment per aspect

10. **Emotion detection** = Multi-label fine-grained sentiment

11. **Multi-label** = Document has multiple labels

12. **Pre-trained models** = Transfer learning, fine-tune on task data

---

[← Back to NLP](./README.md)
