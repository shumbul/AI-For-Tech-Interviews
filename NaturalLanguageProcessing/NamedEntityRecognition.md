# Named Entity Recognition

## 📚 Overview

**Named Entity Recognition (NER)** = Identifying and classifying named entities in text.

**Goal:** Extract people, organizations, locations, dates, etc. from unstructured text.

```
Input text:
"Apple Inc. was founded by Steve Jobs on April 1, 1976 in Los Altos, California."

NER output:
[ORGANIZATION: Apple Inc.] was founded by [PERSON: Steve Jobs] 
on [DATE: April 1, 1976] in [LOCATION: Los Altos, California].

Entity types:
├─ PERSON: Steve Jobs
├─ ORGANIZATION: Apple Inc.
├─ LOCATION: Los Altos, California
├─ DATE: April 1, 1976
└─ (possibly more: PRODUCT, MONEY, PERCENT, etc.)
```

### Applications

```
Information Extraction:
├─ Resume parsing (names, companies, dates)
├─ News summarization (who, where, when)
├─ Knowledge graph construction (entities and relations)
└─ Document indexing

Business Applications:
├─ Customer support (identify company, product names)
├─ Social media monitoring (brand, competitor mentions)
├─ Recruitment (extract job titles, companies)
└─ Financial analysis (company mentions, stock tickers)

Medical/Legal:
├─ Medical records (diseases, drugs, symptoms)
├─ Legal documents (parties, jurisdictions, dates)
└─ Scientific papers (proteins, genes, chemicals)

Search & Information Retrieval:
├─ Query understanding ("Who is Bill Gates?")
├─ Entity-centric search results
└─ Knowledge base population
```

### Challenge: Entity Boundaries & Ambiguity

```
Boundary recognition:
"New York" = 1 location entity (not "New" + "York")
"Steve Jobs" = 1 person entity (not "Steve" + "Jobs")
"United States of America" = 1 location (not "United" + "States" + "America")

Type ambiguity:
"Apple" = ORGANIZATION (company) OR FRUIT
"George Washington" = PERSON or LOCATION (George Washington bridge)?
"Java" = LOCATION (island) or PRODUCT (programming language)?

Context needed:
"I'm going to Java" → LOCATION
"I'm learning Java" → PRODUCT

Context confusion:
"Paris Hilton" = PERSON (celebrity) not LOCATION (Paris) + PERSON (Hilton)
"New York Times" = ORGANIZATION not LOCATION (New York) + (Times entity)
```

---

## 🏷️ BIO Tagging Scheme

**BIO** = Begin-Inside-Outside notation for sequence labeling.

```
Standard approach: Tag each token as B, I, or O

B-tag: Beginning of entity
I-tag: Inside/continuation of entity
O-tag: Outside entity (no entity)

Example:
"Steve Jobs founded Apple in California"

Tokens:  Steve  Jobs  founded  Apple  in  California
Tags:    B-PER  I-PER  O        B-ORG  O   B-LOC

Meaning:
- "Steve": Beginning of PERSON entity
- "Jobs": Continuation of PERSON entity
- "founded": Outside any entity
- "Apple": Beginning of ORGANIZATION entity
- "in": Outside
- "California": Beginning of LOCATION entity

Result:
- PERSON: Steve Jobs
- ORGANIZATION: Apple
- LOCATION: California

Variants:
BIOES = Begin-Inside-Outside-End-Single
- B: Beginning (multi-token entity)
- I: Inside (continuation)
- O: Outside
- E: End (multi-token entity)
- S: Single (single-token entity)

Example:
Tokens:  Steve  Jobs  founded  Apple  in  California
Tags:    B-PER  E-PER  O       S-ORG  O  S-LOC

(B-E for multi-token, S for single-token)

Advantages:
✓ Cleaner distinction
✓ Can detect boundary errors

But more complex to implement
```

### Why BIO?

```
Alternative: Just B or O (no I)
"New York Times"

Without I-tag:
New: B-LOC
York: B-LOC (wrong! suggests separate entity)
Times: B-ORG

Model thinks "New", "York", "Times" are 3 separate entities!

With I-tag:
New: B-LOC
York: I-LOC (continuation)
Times: B-ORG

Model correctly identifies "New York" as one entity
```

---

## 🔧 Traditional Approaches

### Rule-Based / Regex

Simplest but limited:

```python
import re

def extract_entities_regex(text):
    entities = []
    
    # People (Title + Name)
    person_pattern = r'(Mr|Mrs|Ms|Dr|Prof)\s+([A-Z][a-z]+\s+[A-Z][a-z]+)'
    for match in re.finditer(person_pattern, text):
        entities.append(('PERSON', match.group(2)))
    
    # Dates
    date_pattern = r'([A-Z][a-z]+\s+\d{1,2},?\s+\d{4})'
    for match in re.finditer(date_pattern, text):
        entities.append(('DATE', match.group(1)))
    
    # Locations (all caps)
    loc_pattern = r'\b[A-Z][A-Z]+\b'
    for match in re.finditer(loc_pattern, text):
        entities.append(('LOCATION', match.group(0)))
    
    return entities

text = "Dr. Steve Jobs founded Apple in California on April 1, 1976"
entities = extract_entities_regex(text)
# Result: [('PERSON', 'Steve Jobs'), ('DATE', 'April 1, 1976'), ...]

Pros:
✓ Fast
✓ No training data needed
✓ Works for simple patterns

Cons:
✗ Many false positives/negatives
✗ Can't handle ambiguity
✗ Hard to maintain (many rules)
✗ Language specific
✗ Fails on variations
```

### Dictionary-Based

Use lists of known entities:

```python
class DictionaryNER:
    def __init__(self):
        self.people = {'Steve Jobs', 'Bill Gates', 'Elon Musk'}
        self.organizations = {'Apple', 'Microsoft', 'Tesla'}
        self.locations = {'California', 'New York', 'London'}
    
    def extract(self, text):
        entities = []
        words = text.split()
        
        i = 0
        while i < len(words):
            # Check multi-word entities first (longer match priority)
            for length in range(3, 0, -1):
                phrase = ' '.join(words[i:i+length])
                
                if phrase in self.people:
                    entities.append(('PERSON', phrase))
                    i += length
                    break
                elif phrase in self.organizations:
                    entities.append(('ORGANIZATION', phrase))
                    i += length
                    break
                elif phrase in self.locations:
                    entities.append(('LOCATION', phrase))
                    i += length
                    break
            else:
                i += 1
        
        return entities

ner = DictionaryNER()
entities = ner.extract("Apple was founded by Steve Jobs in California")
# Result: [('ORGANIZATION', 'Apple'), ('PERSON', 'Steve Jobs'), ('LOCATION', 'California')]

Pros:
✓ Simple to implement
✓ No training needed
✓ Can handle multi-word entities

Cons:
✗ Can't recognize unknown entities
✗ OOV (out-of-vocabulary) problem
✗ Doesn't handle variations
✗ Hard to maintain large dictionaries
✗ No context understanding
```

---

## 🤖 Machine Learning Approaches

### Conditional Random Fields (CRF)

**Sequence labeling with structured prediction.**

```
Problem with independent classification:
Each token classified independently
- "New" → LOCATION
- "York" → LOCATION
- "Times" → ORGANIZATION

But no consistency! Multiple "NEW YORK"s become separate entities.

CRF solution:
Label entire sequence considering:
- Token features (word, POS, shape)
- Transition probabilities (B-LOC → I-LOC likely, B-ORG → I-LOC unlikely)

CRF learns:
1. Emission scores: P(tag | word)
   - P(B-PERSON | "Steve") = 0.8 (high)
   - P(B-ORG | "Steve") = 0.1 (low)

2. Transition scores: P(tag_t | tag_{t-1})
   - P(I-PERSON | B-PERSON) = 0.9 (likely continuation)
   - P(B-ORG | B-PERSON) = 0.05 (unlikely transition)

Inference: Find sequence maximizing total score
```

**Implementation:**

```python
from sklearn_crfsuite import CRF
import sklearn_crfsuite

def word2features(tokens, i):
    """Extract features for token at position i"""
    word = tokens[i]
    
    features = {
        'bias': 1.0,
        'word.lower()': word.lower(),
        'word[-3:]': word[-3:],  # Last 3 chars
        'word[-2:]': word[-2:],  # Last 2 chars
        'word.isupper()': word.isupper(),
        'word.istitle()': word.istitle(),
        'word.isdigit()': word.isdigit(),
    }
    
    # Previous word features
    if i > 0:
        word_prev = tokens[i-1]
        features.update({
            'word-1.lower()': word_prev.lower(),
            'word-1.isupper()': word_prev.isupper(),
            'word-1.istitle()': word_prev.istitle(),
            'word-1.isdigit()': word_prev.isdigit(),
        })
    
    # Next word features
    if i < len(tokens) - 1:
        word_next = tokens[i+1]
        features.update({
            'word+1.lower()': word_next.lower(),
            'word+1.isupper()': word_next.isupper(),
            'word+1.istitle()': word_next.istitle(),
            'word+1.isdigit()': word_next.isdigit(),
        })
    
    return features

def sent2features(tokens):
    """Extract features for entire sentence"""
    return [word2features(tokens, i) for i in range(len(tokens))]

def sent2labels(tags):
    """Extract labels"""
    return tags

# Training data
train_sents = [
    (['Steve', 'Jobs', 'founded', 'Apple'], 
     ['B-PERSON', 'I-PERSON', 'O', 'B-ORGANIZATION']),
    (['Apple', 'is', 'in', 'California'],
     ['B-ORGANIZATION', 'O', 'O', 'B-LOCATION']),
]

X_train = [sent2features(sent) for sent, _ in train_sents]
y_train = [sent2labels(tags) for _, tags in train_sents]

# Train CRF
crf = CRF(
    algorithm='lbfgs',
    c1=0.1,
    c2=0.1,
    max_iterations=100,
    all_possible_transitions=True
)

crf.fit(X_train, y_train)

# Predict
test_tokens = ['Steve', 'Jobs', 'left', 'Apple']
test_features = sent2features(test_tokens)
predictions = crf.predict([test_features])[0]

# Result: ['B-PERSON', 'I-PERSON', 'O', 'B-ORGANIZATION']

Pros:
✓ Considers sequence structure
✓ Handles context
✓ Transition probabilities
✓ Good for small-medium datasets

Cons:
✗ Requires hand-engineered features
✗ Slower than deep learning
✗ Limited context (local features)
```

---

## 🧠 Deep Learning Approaches

### BiLSTM-CRF

**Combines LSTM with CRF for best results.**

```
Architecture:

Input: "Steve Jobs founded Apple"
        │     │      │      │
Embeddings: [e1]   [e2]     [e3]    [e4]
        │     │      │      │
BiLSTM forward:  → → → →
BiLSTM backward: ← ← ← ←
        │     │      │      │
Concatenate: [f1,b1] [f2,b2] [f3,b3] [f4,b4]
        │     │      │      │
Dense layer: h1    h2    h3     h4
        │     │      │      │
CRF layer: Assigns tags considering transitions

Advantages:
- LSTM learns context (forward and backward)
- CRF ensures valid tag sequences
- BiLSTM captures words from both directions
```

**Implementation:**

```python
import torch
import torch.nn as nn

class BiLSTM_CRF(nn.Module):
    def __init__(self, vocab_size, embedding_dim=100, hidden_dim=256, num_tags=9, num_layers=2):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        self.bilstm = nn.LSTM(
            embedding_dim, hidden_dim, num_layers,
            bidirectional=True, batch_first=True, dropout=0.3
        )
        
        # Dense layer to emission scores
        self.fc = nn.Linear(hidden_dim * 2, num_tags)
        
        # CRF transition scores
        self.crf_transitions = nn.Parameter(torch.randn(num_tags, num_tags))
        
        self.num_tags = num_tags
        self.tag2idx = {'O': 0, 'B-PERSON': 1, 'I-PERSON': 2, 'B-ORG': 3, ...}
        self.idx2tag = {v: k for k, v in self.tag2idx.items()}
    
    def forward(self, x, tags=None):
        """
        x: input token IDs, shape (batch, seq_len)
        tags: gold tags for training, shape (batch, seq_len)
        """
        # Embedding
        embedded = self.embedding(x)  # (batch, seq_len, embedding_dim)
        
        # BiLSTM
        lstm_out, _ = self.bilstm(embedded)  # (batch, seq_len, hidden_dim*2)
        
        # Emission scores
        emissions = self.fc(lstm_out)  # (batch, seq_len, num_tags)
        
        if tags is not None:
            # Training: compute loss
            return self.crf_loss(emissions, tags)
        else:
            # Inference: Viterbi decoding
            return self.viterbi_decode(emissions)
    
    def crf_loss(self, emissions, tags):
        """Compute CRF loss"""
        seq_len = emissions.size(1)
        
        # Score of gold path
        gold_score = 0
        for t in range(seq_len):
            gold_score += emissions[0, t, tags[0, t]]  # Emission score
            if t > 0:
                # Transition score
                gold_score += self.crf_transitions[tags[0, t-1], tags[0, t]]
        
        # Partition (sum of all paths) - approximated by dynamic programming
        # (simplified, actual implementation more complex)
        
        return -gold_score  # Negative log likelihood
    
    def viterbi_decode(self, emissions):
        """Find best tag sequence using Viterbi algorithm"""
        seq_len = emissions.size(1)
        
        # Initialize
        viterbi = emissions[0, 0, :]  # First emission scores
        backpointers = []
        
        # Forward pass
        for t in range(1, seq_len):
            next_tag_var = emissions[0, t, :].unsqueeze(0) + \
                           self.crf_transitions.t().unsqueeze(0) + \
                           viterbi.unsqueeze(0)
            
            viterbi, best_tag_id = torch.max(next_tag_var, dim=1)
            backpointers.append(best_tag_id)
        
        # Backtrack
        best_path = [torch.argmax(viterbi).item()]
        for bp in reversed(backpointers):
            best_path.append(bp[best_path[0]].item())
        
        return list(reversed(best_path))
```

### Transformer-Based (BERT-CRF)

**State-of-the-art approach using pre-trained transformers.**

```python
from transformers import AutoTokenizer, AutoModel
import torch.nn as nn

class BertCRF(nn.Module):
    def __init__(self, model_name='bert-base-uncased', num_tags=9):
        super().__init__()
        
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(768, num_tags)
        
        # CRF transitions
        self.crf_transitions = nn.Parameter(torch.randn(num_tags, num_tags))
        self.num_tags = num_tags
    
    def forward(self, input_ids, attention_mask, token_type_ids=None, tags=None):
        # BERT
        outputs = self.bert(input_ids, attention_mask, token_type_ids)
        sequence_output = outputs[0]  # (batch, seq_len, 768)
        
        # Dense layer
        sequence_output = self.dropout(sequence_output)
        emissions = self.fc(sequence_output)  # (batch, seq_len, num_tags)
        
        if tags is not None:
            return self.crf_loss(emissions, tags, attention_mask)
        else:
            return self.viterbi_decode(emissions)

# Usage
tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
model = BertCRF(num_tags=9)

text = "Steve Jobs founded Apple in California"
tokens = tokenizer(text, return_tensors='pt')

tags = model(**tokens)  # Inference
```

---

## 📊 Evaluation Metrics

### Precision, Recall, F1

```
Per entity type basis (not per token!)

Example prediction:
Gold:       [B-PERSON, I-PERSON, O, B-ORGANIZATION, O, B-LOCATION]
Predicted:  [B-PERSON, I-PERSON, O, B-ORGANIZATION, O, O]

Token-level metrics (WRONG!):
5/6 correct → Accuracy = 83%
But Location extraction completely failed!

Entity-level metrics (CORRECT):
Entities extracted:
Gold:       PERSON: "Steve Jobs", ORGANIZATION: "Apple", LOCATION: "California"
Predicted:  PERSON: "Steve Jobs", ORGANIZATION: "Apple"

Precision (of extracted entities):
- Correct: PERSON, ORGANIZATION
- Wrong: None
- Precision = 2/2 = 100%

Recall (of gold entities):
- Found: PERSON, ORGANIZATION
- Missing: LOCATION
- Recall = 2/3 = 66.7%

F1 = 2 × (100% × 66.7%) / (100% + 66.7%) = 80%

Python code:
```python
from seqeval.metrics import classification_report, f1_score

y_true = [['B-PERSON', 'I-PERSON', 'O', 'B-ORGANIZATION', 'O', 'B-LOCATION']]
y_pred = [['B-PERSON', 'I-PERSON', 'O', 'B-ORGANIZATION', 'O', 'O']]

print(classification_report(y_true, y_pred))

# Output:
#            precision   recall  f1-score   support
# B-PERSON        1.00     1.00      1.00        1
# I-PERSON        1.00     1.00      1.00        1
# B-ORG           1.00     1.00      1.00        1
# B-LOCATION      0.00     0.00      0.00        1
# avg / total     0.75     0.75      0.75        4

f1 = f1_score(y_true, y_pred)  # 0.75
```

### CoNLL Evaluation

Standard for NER (exact entity match required):

```
Entity is correct only if:
1. Type matches (PERSON vs ORGANIZATION)
2. Boundaries match (exact start and end)

Example:
Gold:       [B-PERSON, I-PERSON, O, B-ORGANIZATION]
            Steve Jobs              Apple
Predicted:  [B-PERSON, B-PERSON, O, B-ORGANIZATION]
            Steve    Jobs        Apple

Result:
- "Steve Jobs" partially recognized as two entities
- Counts as 1 false positive ("Steve") and 1 false negative (missing "Jobs")
- Not partial credit!

Strict but fair evaluation
```

---

## 💡 Interview Questions

### Conceptual Questions

**1. What is the BIO tagging scheme and why is it needed?**

*Good Answer:*
"BIO tagging is a standard annotation scheme for sequence labeling in NER.

**BIO stands for:**
- B (Begin): First token of an entity
- I (Inside): Continuation of an entity
- O (Outside): Token not part of any entity

**Example:**
Text: 'Steve Jobs founded Apple in California'

Tokens:  Steve  Jobs  founded  Apple  in  California
Tags:    B-PER  I-PER   O      B-ORG  O   B-LOC

Where:
- 'Steve' → B-PERSON (begins PERSON entity)
- 'Jobs' → I-PERSON (inside/continues PERSON)
- 'founded' → O (outside any entity)
- 'Apple' → B-ORGANIZATION (begins ORG)
- 'in' → O (outside)
- 'California' → B-LOCATION (begins LOC)

**Why needed?**

Without BIO (just classify each token independently):
Token 'New':
- Could be LOCATION independently
- In 'New York Times', would tag 'New' as LOC, 'York' as LOC, 'Times' as ORG
- Model sees 3 separate entities instead of 'New York Times' as one entity

With BIO:
- 'New' → B-LOCATION (beginning of entity)
- 'York' → I-LOCATION (continuation - same entity as 'New')
- 'Times' → B-ORGANIZATION (new entity begins)
- Parser correctly identifies 'New York' as one entity

**Boundary detection:**
BIO explicitly marks where entities start and end
- 'B-' means 'start a new entity here'
- 'I-' means 'continue previous entity'
- 'O' means 'end current entity'

Example with ambiguity:
'New York Times' could be:
1. B-LOC I-LOC B-ORG (NEW YORK = location, TIMES = organization)
2. B-LOC B-LOC B-ORG (three separate tokens - wrong!)
3. B-LOC I-LOC I-ORG (all one entity - wrong!)

BIO tags explicitly control this

**Variants:**

BIOES (Begin-Inside-Outside-End-Single):
- B: Beginning of multi-token entity
- I: Inside (continuation)
- O: Outside entity
- E: End of multi-token entity
- S: Single-token entity

Example:
'New York Times'
B-LOC I-LOC E-LOC B-ORG S-DATE

Advantages:
✓ More explicit about boundaries
✓ Can detect errors
✓ Used in some competitions

Disadvantages:
✗ More complex (5 vs 2 base tags)
✗ More classes to predict
✗ Need more data

**Implementation consideration:**

CRF (Conditional Random Fields) uses transitions:
P(tag_t | tag_{t-1})

With BIO:
- P(I-PERSON | B-PERSON) = 0.95 (likely to continue)
- P(B-ORG | I-PERSON) = 0.02 (unlikely to switch)
- P(O | I-PERSON) = 0.03 (unlikely to end)

Without I-tag, transitions are less informative

**Recommendation:**
Use BIO for most cases
- Standard in NER
- Works well
- Most tools support it
- Most datasets use it

Use BIOES if:
- Precision is critical
- Have enough training data
- Need explicit boundary detection
"

**2. Compare traditional (CRF) and deep learning (BiLSTM-CRF) approaches for NER.**

*Good Answer:*
"Both solve sequence labeling, but different tradeoffs:

**Traditional CRF (Conditional Random Fields):**

Approach:
1. Extract hand-crafted features per token
   - Word: lowercase, shape (Xxxxx), prefix/suffix
   - POS tags (noun, verb, etc.)
   - Word lists (is it a known person name?)
   - Context: previous/next words

2. CRF learns weights for features and transitions
   - Which features predict which tags
   - What tags likely follow others

Architecture:
```
Text: 'Steve Jobs founded Apple'
↓
Feature extraction (per token):
- 'Steve': [is_titlecase=1, is_capitalized=1, has_digit=0, ...]
- 'Jobs': [is_titlecase=1, is_person_name=1, ...]
- ...
↓
CRF learns:
- P(tag | features)
- P(tag_t | tag_{t-1})
↓
Inference: Viterbi algorithm
```

Pros:
✓ Interpretable: Can see what features matter
✓ Fast training (convex optimization)
✓ Works with small datasets (100-500 examples)
✓ Structured prediction (considers transition constraints)
✓ Efficient inference

Cons:
✗ Requires careful feature engineering
✗ Features hand-crafted per domain
✗ Limited context (local window)
✗ Doesn't learn representations
✗ Hard to port to new languages
✗ Performance plateaus

Typical F1 score: 85-90%

**Deep Learning BiLSTM-CRF:**

Approach:
1. Learn word embeddings automatically
2. Use BiLSTM to capture context
3. CRF layer ensures valid sequences

Architecture:
```
Text: 'Steve Jobs founded Apple'
↓
Word embeddings (learned):
'Steve' → [0.2, -0.5, 0.8, ...]
'Jobs' → [0.3, -0.4, 0.7, ...]
↓
BiLSTM (bidirectional):
Forward: → → → →
Backward: ← ← ← ←
(captures entire sequence context)
↓
Hidden states:
h_i = concat(forward_h_i, backward_h_i)
(256-dim vector per token)
↓
Dense layer:
emission_scores = W × h_i + b
(score for each possible tag)
↓
CRF:
Final tag sequence considering transitions
↓
Output: Tag sequence
```

Pros:
✓ Learns representations (word embeddings)
✓ Context from both directions
✓ No feature engineering needed
✓ Transfer learning (pre-trained embeddings)
✓ Better performance

Cons:
✗ Requires more data (1000+ examples)
✗ Slower training (GPU helpful)
✗ Less interpretable
✗ Harder to debug
✗ More hyperparameters

Typical F1 score: 90-94%

**Transformer-Based (BERT-CRF):**

Uses pre-trained language models:

Architecture:
```
Text: 'Steve Jobs founded Apple'
↓
BERT (pre-trained):
Uses 100M parameters from pre-training
Already knows:
- 'Steve Jobs' is a person name
- 'Apple' is a company name
- 'founded' indicates relationship
↓
Fine-tune on NER task:
Add CRF layer on top
Train with only 100-500 labeled examples
↓
Output: Tag sequence
```

Pros:
✓ Pre-trained knowledge (huge boost!)
✓ Works with very small datasets
✓ State-of-the-art performance
✓ Transfer to multiple languages
✓ Handles OOV naturally

Cons:
✗ Large models (hundreds of MB)
✗ Slow inference
✗ Harder to deploy
✗ Black box (less interpretable)

Typical F1 score: 93-97%

**Comparison Table:**

| Aspect | CRF | BiLSTM-CRF | BERT-CRF |
|--------|-----|-----------|----------|
| **Data needed** | 100-500 | 1000+ | 100-500 |
| **Training time** | Minutes | Hours | Hours |
| **F1 score** | 85-90% | 90-94% | 93-97% |
| **Inference speed** | Fast | Medium | Slow |
| **Interpretability** | ✓✓✓ High | ✓ Medium | ✓ Low |
| **Feature engineering** | Required | None | None |
| **Transfer learning** | Limited | Yes | Yes |
| **Deployment** | Easy | Medium | Hard |
| **GPU needed** | No | Yes | Yes |

**When to use each:**

Use CRF when:
- Very small dataset (< 500 examples)
- Interpretability critical
- Need to understand decisions
- Feature engineering time available
- Constraints on computational resources

Use BiLSTM-CRF when:
- Medium dataset (500-5000 examples)
- Good balance of performance and simplicity
- Have GPU for training
- Don't need pre-training benefits

Use BERT-CRF when:
- Small but clean dataset
- Need maximum performance
- Can afford inference latency
- Transfer learning important
- Multi-language support needed

**Real-world progression:**

```
1. Start with rule-based
   - Quick prototype
   - Establish baseline

2. If not good enough → CRF
   - Better than rules
   - Interpretable
   - Works with limited data

3. If CRF not enough → BiLSTM-CRF
   - Better performance
   - More context

4. If need state-of-the-art → BERT-CRF
   - Best performance
   - Works with little data
```

**Recommendation:**

For most cases: Start with BERT-CRF
- Easier than CRF (no feature engineering)
- Better results than BiLSTM
- Pre-trained gives huge boost
- Even with small data, works well

For constrained environments: Use CRF
- Interpretable
- Fast
- Small models
"

### Implementation Questions

**3. Implement a BiLSTM-CRF NER model.**

*Good Answer:*
```python
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import Dataset, DataLoader

class NERDataset(Dataset):
    def __init__(self, texts, tags, word2idx, tag2idx):
        self.texts = texts
        self.tags = tags
        self.word2idx = word2idx
        self.tag2idx = tag2idx
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        tag = self.tags[idx]
        
        # Convert words to indices
        word_ids = [self.word2idx.get(word, self.word2idx['<UNK>']) for word in text]
        
        # Convert tags to indices
        tag_ids = [self.tag2idx[t] for t in tag]
        
        return torch.tensor(word_ids), torch.tensor(tag_ids)

class BiLSTMCRF(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_tags, num_layers=2):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        self.bilstm = nn.LSTM(
            embedding_dim, hidden_dim // 2, num_layers,
            bidirectional=True, batch_first=True, dropout=0.3
        )
        
        self.fc = nn.Linear(hidden_dim, num_tags)
        
        # CRF transition scores
        self.transitions = nn.Parameter(torch.randn(num_tags, num_tags))
        
        self.num_tags = num_tags
        self.START_TAG_IDX = num_tags - 2
        self.STOP_TAG_IDX = num_tags - 1
    
    def forward(self, words, tags=None, lengths=None):
        """
        words: (batch_size, seq_len)
        tags: (batch_size, seq_len)
        lengths: actual lengths before padding
        """
        # Embedding
        embedded = self.embedding(words)  # (batch, seq_len, embedding_dim)
        
        # BiLSTM
        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                embedded, lengths, batch_first=True, enforce_sorted=False
            )
            lstm_out, _ = self.bilstm(packed)
            lstm_out, _ = nn.utils.rnn.pad_packed_sequence(lstm_out, batch_first=True)
        else:
            lstm_out, _ = self.bilstm(embedded)
        
        # Emission scores
        emissions = self.fc(lstm_out)  # (batch, seq_len, num_tags)
        
        if tags is not None:
            # Training: compute negative log likelihood
            return self._compute_loss(emissions, tags, lengths)
        else:
            # Inference: Viterbi decode
            return self._viterbi_decode(emissions, lengths)
    
    def _compute_loss(self, emissions, tags, lengths):
        """Compute CRF loss"""
        batch_size = emissions.size(0)
        
        total_loss = 0
        
        for i in range(batch_size):
            seq_len = lengths[i] if lengths is not None else emissions.size(1)
            seq_emissions = emissions[i, :seq_len]  # (seq_len, num_tags)
            seq_tags = tags[i, :seq_len]  # (seq_len,)
            
            # Gold path score
            gold_score = self._score_sequence(seq_emissions, seq_tags)
            
            # All paths score (partition function)
            partition = self._partition_function(seq_emissions)
            
            # Loss = -log(exp(gold_score) / partition)
            #      = partition - gold_score
            total_loss += partition - gold_score
        
        return total_loss / batch_size
    
    def _score_sequence(self, emissions, tags):
        """Score of gold sequence"""
        score = torch.tensor(0.0)
        
        # Add transition from START
        score += self.transitions[self.START_TAG_IDX, tags[0]]
        score += emissions[0, tags[0]]
        
        # Add transitions and emissions
        for i in range(1, len(tags)):
            score += self.transitions[tags[i-1], tags[i]]
            score += emissions[i, tags[i]]
        
        # Add transition to STOP
        score += self.transitions[tags[-1], self.STOP_TAG_IDX]
        
        return score
    
    def _partition_function(self, emissions):
        """Compute log of sum of all paths (using forward algorithm)"""
        seq_len = emissions.size(0)
        
        # Initialize with START transitions
        prev = torch.full((self.num_tags,), float('-inf'))
        prev[self.START_TAG_IDX] = 0
        
        for i in range(seq_len):
            curr = torch.full((self.num_tags,), float('-inf'))
            
            for next_tag in range(self.num_tags):
                for prev_tag in range(self.num_tags):
                    score = prev[prev_tag] + \
                            self.transitions[prev_tag, next_tag] + \
                            emissions[i, next_tag]
                    curr[next_tag] = torch.logsumexp(
                        torch.tensor([curr[next_tag], score]),
                        dim=0
                    )
            
            prev = curr
        
        # Add STOP transition
        return torch.logsumexp(
            prev + self.transitions[:, self.STOP_TAG_IDX],
            dim=0
        )
    
    def _viterbi_decode(self, emissions, lengths):
        """Find best tag sequence using Viterbi algorithm"""
        batch_size = emissions.size(0)
        
        all_paths = []
        
        for i in range(batch_size):
            seq_len = lengths[i] if lengths is not None else emissions.size(1)
            seq_emissions = emissions[i, :seq_len]
            
            path = self._viterbi_sequence(seq_emissions)
            all_paths.append(path)
        
        return all_paths
    
    def _viterbi_sequence(self, emissions):
        """Viterbi for single sequence"""
        seq_len = emissions.size(0)
        
        # Initialize
        viterbi = torch.full((self.num_tags,), float('-inf'))
        viterbi[self.START_TAG_IDX] = 0
        backpointers = []
        
        for i in range(seq_len):
            next_viterbi = torch.full((self.num_tags,), float('-inf'))
            best_tags = []
            
            for next_tag in range(self.num_tags):
                for prev_tag in range(self.num_tags):
                    score = viterbi[prev_tag] + \
                            self.transitions[prev_tag, next_tag] + \
                            emissions[i, next_tag]
                    
                    if score > next_viterbi[next_tag]:
                        next_viterbi[next_tag] = score
                        best_prev_tag = prev_tag
            
            viterbi = next_viterbi
            backpointers.append(best_tags)
        
        # Backtrack
        best_path = []
        best_last_tag = torch.argmax(viterbi).item()
        best_path.append(best_last_tag)
        
        for bp in reversed(backpointers):
            best_path.append(bp[best_path[0]])
        
        return list(reversed(best_path))

# Training
def collate_fn(batch):
    """Pad sequences in batch"""
    words, tags = zip(*batch)
    
    lengths = [len(w) for w in words]
    max_len = max(lengths)
    
    padded_words = torch.zeros(len(words), max_len, dtype=torch.long)
    padded_tags = torch.full((len(words), max_len), -1, dtype=torch.long)
    
    for i, (w, t) in enumerate(zip(words, tags)):
        padded_words[i, :len(w)] = w
        padded_tags[i, :len(t)] = t
    
    return padded_words, padded_tags, torch.tensor(lengths)

model = BiLSTMCRF(vocab_size=10000, embedding_dim=100, hidden_dim=256, num_tags=9)
optimizer = Adam(model.parameters(), lr=0.001)

# Training loop
for epoch in range(10):
    model.train()
    total_loss = 0
    
    for words, tags, lengths in train_loader:
        loss = model(words, tags, lengths)
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
    
    print(f"Epoch {epoch+1}, Loss: {total_loss / len(train_loader):.4f}")

# Inference
model.eval()
with torch.no_grad():
    predictions = model(test_words, lengths=test_lengths)
```

**4. Evaluate NER predictions using CoNLL metrics.**

*Good Answer:*
```python
from collections import defaultdict

def extract_entities(tokens, tags):
    """Extract entities from BIO tags"""
    entities = []
    current_entity = None
    current_type = None
    
    for token, tag in zip(tokens, tags):
        if tag == 'O':
            if current_entity:
                entities.append((current_type, ' '.join(current_entity)))
                current_entity = None
                current_type = None
        elif tag.startswith('B-'):
            # Start new entity
            if current_entity:
                entities.append((current_type, ' '.join(current_entity)))
            current_type = tag[2:]  # Remove 'B-'
            current_entity = [token]
        elif tag.startswith('I-'):
            # Continue entity
            if current_entity and tag[2:] == current_type:
                current_entity.append(token)
            else:
                # Invalid sequence, start new entity
                if current_entity:
                    entities.append((current_type, ' '.join(current_entity)))
                current_type = tag[2:]
                current_entity = [token]
    
    if current_entity:
        entities.append((current_type, ' '.join(current_entity)))
    
    return set(entities)  # Set for easy comparison

class NEREvaluator:
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.tp = defaultdict(int)  # True positives per entity type
        self.fp = defaultdict(int)  # False positives
        self.fn = defaultdict(int)  # False negatives
    
    def evaluate_batch(self, batch_tokens, batch_gold_tags, batch_pred_tags):
        """Evaluate batch of sequences"""
        for tokens, gold_tags, pred_tags in zip(batch_tokens, batch_gold_tags, batch_pred_tags):
            self.evaluate_sentence(tokens, gold_tags, pred_tags)
    
    def evaluate_sentence(self, tokens, gold_tags, pred_tags):
        """Evaluate single sentence"""
        gold_entities = extract_entities(tokens, gold_tags)
        pred_entities = extract_entities(tokens, pred_tags)
        
        # Count by entity type
        for entity_type, entity_text in pred_entities:
            if (entity_type, entity_text) in gold_entities:
                self.tp[entity_type] += 1
            else:
                self.fp[entity_type] += 1
        
        for entity_type, entity_text in gold_entities:
            if (entity_type, entity_text) not in pred_entities:
                self.fn[entity_type] += 1
    
    def precision(self, entity_type=None):
        """Compute precision"""
        if entity_type:
            tp = self.tp[entity_type]
            fp = self.fp[entity_type]
        else:
            tp = sum(self.tp.values())
            fp = sum(self.fp.values())
        
        if tp + fp == 0:
            return 0.0
        return tp / (tp + fp)
    
    def recall(self, entity_type=None):
        """Compute recall"""
        if entity_type:
            tp = self.tp[entity_type]
            fn = self.fn[entity_type]
        else:
            tp = sum(self.tp.values())
            fn = sum(self.fn.values())
        
        if tp + fn == 0:
            return 0.0
        return tp / (tp + fn)
    
    def f1(self, entity_type=None):
        """Compute F1 score"""
        p = self.precision(entity_type)
        r = self.recall(entity_type)
        
        if p + r == 0:
            return 0.0
        return 2 * p * r / (p + r)
    
    def report(self):
        """Print detailed report"""
        # Get all entity types
        all_types = set(self.tp.keys()) | set(self.fp.keys()) | set(self.fn.keys())
        
        print(f"{'Type':<15} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Support':<10}")
        print("-" * 60)
        
        total_support = 0
        total_tp = 0
        
        for entity_type in sorted(all_types):
            p = self.precision(entity_type)
            r = self.recall(entity_type)
            f = self.f1(entity_type)
            support = self.tp[entity_type] + self.fn[entity_type]
            
            print(f"{entity_type:<15} {p:<12.4f} {r:<12.4f} {f:<12.4f} {support:<10}")
            
            total_tp += self.tp[entity_type]
            total_support += support
        
        print("-" * 60)
        
        micro_p = self.precision()
        micro_r = self.recall()
        micro_f = self.f1()
        
        print(f"{'Micro avg':<15} {micro_p:<12.4f} {micro_r:<12.4f} {micro_f:<12.4f}")

# Usage
evaluator = NEREvaluator()

gold_tokens = [['Steve', 'Jobs', 'founded', 'Apple']]
gold_tags = [['B-PERSON', 'I-PERSON', 'O', 'B-ORGANIZATION']]
pred_tags = [['B-PERSON', 'I-PERSON', 'O', 'O']]

evaluator.evaluate_batch(gold_tokens, gold_tags, pred_tags)
evaluator.report()
```

---

## ✅ Best Practices

1. **Data annotation:**
   - Clear guidelines for annotators
   - Inter-annotator agreement > 90%
   - Use BIO tagging consistently
   - Handle edge cases (multi-word entities, abbreviations)

2. **Preprocessing:**
   - Consistent tokenization
   - Handle special tokens (URLs, emails, hashtags)
   - Keep case when relevant
   - Don't remove important punctuation

3. **Model selection:**
   - BERT-CRF for most cases
   - BiLSTM-CRF if inference speed critical
   - CRF if very small data

4. **Training:**
   - Use F1 as primary metric (not accuracy)
   - Monitor per-entity performance
   - Class weights if imbalanced
   - Early stopping on validation F1

5. **Evaluation:**
   - Entity-level metrics (not token-level)
   - Separate results per entity type
   - Confusion matrix (what's mis-classified)
   - Test on held-out data

6. **Post-processing:**
   - Fix impossible transitions (I without B)
   - Merge adjacent same-type entities
   - Handle special rules per domain

7. **Deployment:**
   - Batch predictions for efficiency
   - Monitor entity distribution
   - Retrain periodically
   - A/B test changes

---

## ✨ Key Takeaways

1. **NER** = Identifying and classifying named entities in text

2. **BIO tagging** = Begin-Inside-Outside annotation for sequences

3. **CRF** = Structured prediction with transitions

4. **BiLSTM-CRF** = Combines context learning with structure

5. **BERT-CRF** = Pre-trained transfer learning, best results

6. **Entity-level** evaluation metrics (not token-level)

7. **Multi-word entities** need explicit boundary handling

8. **Type ambiguity** requires context understanding

9. **Domain-specific** entities need custom training

10. **Transfer learning** from pre-trained models helps significantly

11. **Evaluation** must consider precision/recall per type

12. **Imbalance** (rare entity types) requires careful handling

---

[← Back to NLP](./README.md)
