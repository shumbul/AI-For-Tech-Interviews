# Language Models

## 📚 Overview

**Language Model** = Probability distribution over sequences of words.

**Goal:** Predict next word given previous context.

```
Input: "The quick brown fox"
Task: Predict next word
Model: P(word | "The quick brown fox")
Output: "jumps" (highest probability)

Example probabilities:
P(jumps | The quick brown fox) = 0.45
P(runs | The quick brown fox)   = 0.20
P(flies | The quick brown fox)  = 0.15
P(eats | The quick brown fox)   = 0.10
P(<other>) = 0.10
```

### Why Language Models Matter

```
Applications:
├─ Machine translation ("The man went to home" → "The man went home")
├─ Spell correction ("speling" → "spelling")
├─ Speech recognition (distinguish "right" vs "write")
├─ Text generation (GPT, Claude)
├─ Question answering
└─ Sentiment analysis (implicit)

Evaluation metric:
└─ Perplexity: How "surprised" model is by correct answer
   Lower = better (model more confident in actual words)
```

### Probability Fundamentals

```
P(w1, w2, w3) = Joint probability

Chain rule:
P(w1, w2, w3) = P(w1) × P(w2|w1) × P(w3|w1,w2)

Example: "The cat sat"
P(The, cat, sat) = P(The) × P(cat|The) × P(sat|The, cat)

                = 0.10 × 0.40 × 0.80  = 0.032

Meaning:
- P(The) = 0.10: "The" appears at sentence start 10% of time
- P(cat|The) = 0.40: Given "The", next word is "cat" 40% of time
- P(sat|The, cat) = 0.80: Given "The cat", next word is "sat" 80% of time
```

---

## 📊 N-gram Language Models

**N-gram** = Sequence of N words.

### Unigram Model

**Assumption:** Each word independent.

```
P(w1, w2, w3) ≈ P(w1) × P(w2) × P(w3)

Example: "The cat sat"
P(The, cat, sat) = P(The) × P(cat) × P(sat)
                 = 0.10 × 0.01 × 0.002  = 0.000002

Probability computed from corpus:
P(word) = count(word) / total_words

Corpus: "The cat sat. The dog ran. The cat sat."
Words: The(3), cat(2), sat(2), dog(1), ran(1)
Total: 9 words

P(The) = 3/9 = 0.33
P(cat) = 2/9 = 0.22
P(sat) = 2/9 = 0.22
P(dog) = 1/9 = 0.11
P(ran) = 1/9 = 0.11

Properties:
✓ Simple to compute
✓ Fast inference
✗ No word order information
✗ "The cat sat" = "sat cat The" (same probability)
```

### Bigram Model

**Assumption:** Current word depends only on previous word.

```
P(w1, w2, w3) ≈ P(w1) × P(w2|w1) × P(w3|w2)

Example: "The cat sat"
P(The, cat, sat) = P(The) × P(cat|The) × P(sat|cat)

Compute from corpus:
P(w2|w1) = count(w1, w2) / count(w1)

Corpus: "The cat sat. The dog ran. The cat sat."

Bigram counts:
(The, cat): 2     (The, dog): 1
(cat, sat): 2     (dog, ran): 1

P(cat|The) = count(The, cat) / count(The)
           = 2 / 3 = 0.67

P(sat|cat) = count(cat, sat) / count(cat)
           = 2 / 2 = 1.0

P(The, cat, sat) = P(The) × P(cat|The) × P(sat|cat)
                 = 0.33 × 0.67 × 1.0 = 0.22
```

### Trigram Model

**Assumption:** Current word depends on previous 2 words.

```
P(w1, w2, w3, w4) ≈ P(w1) × P(w2|w1) × P(w3|w1,w2) × P(w4|w2,w3)

Compute from corpus:
P(w3|w1,w2) = count(w1, w2, w3) / count(w1, w2)

Example: "The brown cat sat"
P(sat|brown, cat) = count(brown, cat, sat) / count(brown, cat)

Properties:
✓ Captures local context (better than bigram)
✓ Still fast to compute
✗ Data sparsity (many trigrams unseen in training)
✗ Limited context (only 2 previous words)
```

### Problem: Zero Probability

**Issue:** If trigram not in training data, probability = 0.

```
Training corpus doesn't contain:
"The beautiful elephant danced"

But contains:
"The beautiful elephant was ..."
"The beautiful elephant walked ..."

P(danced|beautiful, elephant) = 0 / 2 = 0

Result: Model assigns zero probability to valid sentence!

Solution: Smoothing
```

### Smoothing Techniques

**Laplace Smoothing (Add-One):**

```
Idea: Add 1 to all counts

Without smoothing:
P(w|context) = count(context, w) / count(context)

With Laplace:
P(w|context) = (count(context, w) + 1) / (count(context) + V)

V = vocabulary size (number of unique words)

Example (vocabulary = 100):
Without: P(danced|beautiful, elephant) = 0/2 = 0.0
With:    P(danced|beautiful, elephant) = 1/102 = 0.0098

Without: P(walked|beautiful, elephant) = 1/2 = 0.5
With:    P(walked|beautiful, elephant) = 2/102 = 0.0196

Problem:
✗ Adds too much probability mass to unseen events
✗ "danced" becomes almost as likely as "walked" (0.0098 vs 0.0196)
✗ Reduces probability of seen events
```

**Back-off (Kneser-Ney Smoothing):**

```
Idea: Use lower-order model when higher-order unreliable

P(w|w1, w2) = ?

If count(w1, w2, w) seen many times:
  Use P(w|w1, w2)

Else if count(w1, w2) small:
  Back off to P(w|w2)

Else:
  Back off to P(w)

Example:
Context: "beautiful elephant"
Want: P(danced | beautiful, elephant)

Step 1: Check count(beautiful, elephant, danced)
  count = 0 (unseen) → back off

Step 2: Check count(beautiful, elephant)
  count = 2 (small) → back off

Step 3: Use unigram
  P(danced) = 1/1000000 (rare word)

Result: Better probability than Laplace!

Kneser-Ney: Sophisticated variant with discount factors
```

### N-gram Model Implementation

```python
from collections import defaultdict, Counter
import math

class NGramModel:
    def __init__(self, n=2):
        self.n = n
        self.ngram_counts = Counter()
        self.context_counts = Counter()
        self.vocab_size = 0
    
    def train(self, sentences):
        """Train n-gram model"""
        for sentence in sentences:
            # Add special tokens
            tokens = ['<START>'] * (self.n - 1) + sentence + ['<END>']
            
            # Extract n-grams
            for i in range(len(tokens) - self.n + 1):
                ngram = tuple(tokens[i:i+self.n])
                context = ngram[:-1]
                word = ngram[-1]
                
                self.ngram_counts[ngram] += 1
                self.context_counts[context] += 1
        
        self.vocab_size = len(set(word for ngram in self.ngram_counts for word in ngram))
    
    def probability(self, word, context, smoothing='laplace'):
        """Compute P(word|context)"""
        ngram = context + (word,)
        context_count = self.context_counts[context]
        ngram_count = self.ngram_counts[ngram]
        
        if smoothing == 'laplace':
            # Add-one smoothing
            return (ngram_count + 1) / (context_count + self.vocab_size)
        
        elif smoothing == 'backoff':
            if context_count > 5:  # Threshold
                return ngram_count / max(context_count, 1)
            else:
                # Back off to lower-order model
                if len(context) > 1:
                    return self.probability(word, context[1:], smoothing)
                else:
                    # Unigram
                    return self.context_counts[(word,)] / sum(self.context_counts.values())
    
    def perplexity(self, sentences, smoothing='laplace'):
        """Compute perplexity on test set"""
        total_log_prob = 0
        total_words = 0
        
        for sentence in sentences:
            tokens = ['<START>'] * (self.n - 1) + sentence + ['<END>']
            
            for i in range(len(tokens) - self.n + 1):
                ngram = tuple(tokens[i:i+self.n])
                context = ngram[:-1]
                word = ngram[-1]
                
                prob = self.probability(word, context, smoothing)
                total_log_prob += math.log(prob)
                total_words += 1
        
        # Perplexity = exp(-log_prob / num_words)
        return math.exp(-total_log_prob / total_words)

# Usage
train_sentences = [
    ['the', 'cat', 'sat', 'on', 'the', 'mat'],
    ['the', 'dog', 'ran', 'in', 'the', 'park'],
]

test_sentences = [
    ['the', 'cat', 'ran'],
]

model = NGramModel(n=2)
model.train(train_sentences)

# Compute probability
prob = model.probability('ran', ('the',), smoothing='laplace')
print(f"P(ran|the) = {prob:.4f}")

# Compute perplexity
ppl = model.perplexity(test_sentences)
print(f"Perplexity = {ppl:.2f}")
```

---

## 🧠 Neural Language Models

**Problem with N-gram models:**
- Limited context (bigram, trigram)
- Sparse (need huge corpus for long-distance dependencies)
- Can't share information between words

**Solution:** Neural networks learn continuous representations.

### Recurrent Neural Networks (RNN)

**Architecture:**

```
Input sequence: "The cat sat"
                 │    │    │
                ↓    ↓    ↓
Hidden state progression:
h_0 = random initialization
h_1 = RNN(embedding["The"], h_0)        → encodes "The"
h_2 = RNN(embedding["cat"], h_1)        → encodes "The cat"
h_3 = RNN(embedding["sat"], h_2)        → encodes "The cat sat"

Output layer:
P(next_word | h_3) = softmax(W_out × h_3 + b_out)
                   = probability distribution over vocabulary

Prediction:
argmax P(next_word | h_3) ≈ "on" or "." (sentence end)
```

**RNN Cell:**

```
Standard RNN:
h_t = tanh(W_h × h_{t-1} + W_x × x_t + b)

Captures:
- h_{t-1}: Memory of previous words
- x_t: Current word embedding
- W_h, W_x: Learn what to remember/forget

Problem:
✗ Vanishing gradients (can't learn long-distance dependencies)
✗ "The cat ... sat" (needs to remember "cat" from many steps back)
```

**LSTM (Long Short-Term Memory):**

```
Solves vanishing gradient with cell state (C_t):

Gates:
1. Forget gate: f_t = sigmoid(W_f × [h_{t-1}, x_t] + b_f)
   → How much to forget from previous state

2. Input gate: i_t = sigmoid(W_i × [h_{t-1}, x_t] + b_i)
   → How much new information to add

3. Candidate: C̃_t = tanh(W_c × [h_{t-1}, x_t] + b_c)
   → New information candidate

4. Cell update: C_t = f_t * C_{t-1} + i_t * C̃_t
   → Combine old (f_t) and new (i_t)

5. Output gate: o_t = sigmoid(W_o × [h_{t-1}, x_t] + b_o)
   → What to output

6. Hidden state: h_t = o_t * tanh(C_t)
   → Output hidden state

Example:
Sequence: "The brown cat sat on the mat"
                                 └── C_t contains "cat" info
                                     (transmitted through gates)
LSTM can learn to pass "cat" through entire sequence!
```

### Transformer Language Models

**Problem with RNNs:**
- Sequential processing (can't parallelize)
- Still limited long-range dependencies

**Solution:** Attention mechanism (Transformer)

```
Input: "The brown cat sat"

Self-attention mechanism:
1. For each word, compute attention scores to all other words
2. Query (Q): "What am I looking for?"
3. Key (K): "What do I represent?"
4. Value (V): "What information do I have?"

Example: "sat" attending to all words
Query["sat"] = W_q × embedding["sat"]

Key["The"] = W_k × embedding["The"]
Key["brown"] = W_k × embedding["brown"]
Key["cat"] = W_k × embedding["cat"]
Key["sat"] = W_k × embedding["sat"]

Attention score = softmax(Q·K^T / √d_k)
                = softmax([Q·K_The, Q·K_brown, Q·K_cat, Q·K_sat])
                = [0.01, 0.05, 0.85, 0.09]  (90% attention to "cat"!)

Output = sum(attention × Values)
       = 0.01×V_The + 0.05×V_brown + 0.85×V_cat + 0.09×V_sat
       ≈ mostly V_cat (representation of "cat")

Result:
"sat" encoding includes:
- Its own meaning
- Strong connection to "cat" (subject)
- Weak connection to "brown", "The"
```

**Multi-head Attention:**

```
Instead of single attention, use multiple "heads"

Head 1: Attends to subjects
Head 2: Attends to verbs
Head 3: Attends to modifiers
...

Concatenate all heads → richer representation
```

### Neural Language Model Implementation

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.rnn import pad_sequence

class NeuralLanguageModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim=100, hidden_dim=128, num_layers=2):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=0.3
        )
        self.fc = nn.Linear(hidden_dim, vocab_size)
    
    def forward(self, x):
        """
        x: tensor of shape (batch_size, seq_len)
        output: tensor of shape (batch_size, seq_len, vocab_size)
        """
        # Embedding
        embedded = self.embedding(x)  # (batch, seq_len, embedding_dim)
        
        # LSTM
        lstm_out, _ = self.lstm(embedded)  # (batch, seq_len, hidden_dim)
        
        # Output layer
        logits = self.fc(lstm_out)  # (batch, seq_len, vocab_size)
        
        return logits

# Training
vocab_size = 10000
model = NeuralLanguageModel(vocab_size)
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

# Training loop
for epoch in range(10):
    for batch_x, batch_y in train_loader:
        # Forward
        logits = model(batch_x)  # (batch, seq_len, vocab_size)
        
        # Reshape for loss
        logits = logits.view(-1, vocab_size)  # (batch*seq_len, vocab_size)
        batch_y = batch_y.view(-1)  # (batch*seq_len,)
        
        # Loss
        loss = criterion(logits, batch_y)
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

# Inference
def generate(model, start_tokens, max_length=20):
    """Generate text"""
    tokens = start_tokens.copy()
    
    for _ in range(max_length):
        # Get last token
        input_tensor = torch.tensor([tokens[-1]]).unsqueeze(0)
        
        # Predict next token
        with torch.no_grad():
            logits = model(input_tensor)  # (1, 1, vocab_size)
            probs = torch.softmax(logits[0, -1], dim=0)
            next_token = torch.multinomial(probs, 1).item()
        
        tokens.append(next_token)
        
        if next_token == EOS_TOKEN:
            break
    
    return tokens
```

---

## 📈 Evaluation Metrics

### Perplexity

**Definition:** How "confused" model is by test data.

```
Perplexity = exp(-1/N × sum log P(w_i))

N = number of words
P(w_i) = probability assigned to word w_i

Example:
Test sentence: "the cat sat"
P(the) = 0.4, P(cat|the) = 0.8, P(sat|cat) = 0.9

Perplexity = exp(-(log(0.4) + log(0.8) + log(0.9)) / 3)
           = exp(-(-0.916 - 0.223 - 0.105) / 3)
           = exp(0.415)
           = 1.51

Interpretation:
- Perplexity = 1.51
- Model is "confused" as if choosing among 1.51 words
- Lower is better!

Benchmarks:
Bigram model: ~240
Language model (RNN): ~100
Language model (LSTM): ~50
Language model (Transformer): ~20
Human: ~5 (very accurate)
```

### Comparison

```python
import math

def perplexity(probabilities):
    """Compute perplexity"""
    log_prob = sum(math.log(p) for p in probabilities)
    return math.exp(-log_prob / len(probabilities))

# Model 1: Bigram
probs1 = [0.1, 0.2, 0.15]
ppl1 = perplexity(probs1)  # ~4.77

# Model 2: Neural LM
probs2 = [0.6, 0.8, 0.75]
ppl2 = perplexity(probs2)  # ~1.31

print(f"Bigram perplexity: {ppl1:.2f}")
print(f"Neural LM perplexity: {ppl2:.2f}")
# Neural LM is better (lower perplexity)
```

---

## 🔄 Decoding Strategies

**Problem:** How to generate text from language model?

### Greedy Decoding

```
At each step, choose highest probability word.

Input: "The"
P(cat|The) = 0.5
P(dog|The) = 0.3
P(bird|The) = 0.2

Greedy: Choose "cat" (0.5)

Input: "The cat"
P(sat|The cat) = 0.6
P(ran|The cat) = 0.3
P(flew|The cat) = 0.1

Greedy: Choose "sat" (0.6)

Result: "The cat sat ..."

Problems:
✗ Always chooses highest probability
✗ May miss better sequences
✗ Can lead to repetition ("the the the")
```

### Beam Search

```
Keep top-K most likely sequences at each step.

Beam width = 2 (keep top 2)

Step 0: Start
  ["The"]

Step 1: Expand
  ["The dog"] (score: log(0.3))
  ["The cat"] (score: log(0.5))
  → Keep top 2

Step 2: Expand each
  From ["The dog"]:
    ["The dog ran"] (score: log(0.3) + log(0.4))
    ["The dog sat"] (score: log(0.3) + log(0.2))
  
  From ["The cat"]:
    ["The cat sat"] (score: log(0.5) + log(0.6))
    ["The cat ran"] (score: log(0.5) + log(0.3))
  
  → Keep top 2 overall:
    ["The cat sat"] (best score)
    ["The cat ran"]

Step 3: Continue...

Result: Better than greedy, finds more likely sequence

Code:
```python
def beam_search(model, start_token, max_length=20, beam_width=3):
    """Beam search decoding"""
    
    # (sequence, log_prob)
    beams = [(start_token, 0)]
    
    for _ in range(max_length):
        next_beams = []
        
        for seq, log_prob in beams:
            last_token = seq[-1]
            
            # Get probabilities for next token
            logits = model(seq)
            probs = torch.softmax(logits[0, -1], dim=0)
            
            # Get top-K
            top_probs, top_indices = torch.topk(probs, beam_width)
            
            for prob, idx in zip(top_probs, top_indices):
                new_seq = seq + [idx]
                new_log_prob = log_prob + torch.log(prob).item()
                next_beams.append((new_seq, new_log_prob))
        
        # Keep best beam_width sequences
        next_beams.sort(key=lambda x: x[1], reverse=True)
        beams = next_beams[:beam_width]
    
    return beams[0][0]  # Best sequence
```

### Temperature Sampling

```
Add randomness with temperature parameter.

P(w|context) = softmax(logits / T)

T = 1.0 (default): softmax(logits)
T > 1.0 (higher): More uniform (more random)
T < 1.0 (lower): More peaked (more deterministic)

Example:
Logits: [1.0, 0.5, 0.0]

T = 0.5 (cool):
  softmax([2.0, 1.0, 0.0]) = [0.73, 0.20, 0.07]
  Very confident in first token

T = 1.0 (neutral):
  softmax([1.0, 0.5, 0.0]) = [0.59, 0.30, 0.11]
  Moderately confident

T = 2.0 (hot):
  softmax([0.5, 0.25, 0.0]) = [0.38, 0.31, 0.31]
  Nearly uniform (high randomness)

Usage:
- T < 1.0: Deterministic, repetitive
- T = 1.0: Balanced
- T > 1.0: Creative, more varied
```

---

## 💡 Interview Questions

### Conceptual Questions

**1. What is perplexity and why is it better than accuracy for language models?**

*Good Answer:*
"Perplexity measures how well a language model predicts test data.

**Definition:**
Perplexity = exp(-1/N × Σ log P(w_i))

Where:
- N = number of words
- P(w_i) = probability the model assigns to word w_i

**Intuition:**
Perplexity = Effective vocabulary size

Example:
If perplexity = 100, model is "confused" as if choosing among 100 equally likely words.

**Why better than accuracy?**

Accuracy: Binary (right/wrong)
- Example: Predicting next word in 'The cat sat on the ___'
- If model outputs 'mat': accuracy = 100% (or 0%)
- Doesn't capture confidence

Perplexity: Continuous measure
- If P(mat) = 0.8: Good (high confidence, correct)
- If P(mat) = 0.2: Poor (low confidence, still correct)
- Perplexity captures both correctness AND confidence

**Comparison:**

Model A:
- P(correct word) = 0.9
- P(other) distributed among 50k words

Model B:
- P(correct word) = 0.5
- P(other) distributed among 10k words

Accuracy: Both 100% (always got word right)
Perplexity: A is better (more confident)

**Calculation example:**

Test set: ['The', 'cat', 'sat', 'on', 'the', 'mat']

Model assigns:
P(The) = 0.5
P(cat | The) = 0.8
P(sat | The cat) = 0.7
P(on | The cat sat) = 0.9
P(the | ... sat on) = 0.6
P(mat | ... on the) = 0.95

Perplexity = exp(-(log 0.5 + log 0.8 + log 0.7 + log 0.9 + log 0.6 + log 0.95) / 6)
           = exp(-(-6.02 / 6))
           = exp(1.003)
           = 2.73

Interpretation: Model thinks there are 2.73 equally likely next words on average.

**Real benchmarks:**

| Model | Perplexity (WikiText-2) |
|-------|---------|
| Bigram | 240 |
| 5-gram (with smoothing) | 100 |
| LSTM (2 layers) | 100 |
| Transformer (small) | 50 |
| Transformer (large) | 20 |
| Human prediction | ~5 |

Lower is better!"

**2. Explain the difference between n-gram and neural language models.**

*Good Answer:*
"Both predict next word, but use different approaches:

**N-gram Models:**

Basic idea:
- Current word depends only on previous n-1 words
- P(w_t | w_{t-n+1}, ..., w_{t-1})

Bigram example:
- P(sat | cat) = count(cat, sat) / count(cat)
- Only looks at previous 1 word

Architecture:
```
Train: Count word n-grams in corpus
Inference: Lookup counts, compute probability
```

Pros:
✓ Fast (simple lookup)
✓ Interpretable (see the counts)
✓ Works with limited data
✓ No training required

Cons:
✗ Limited context (only n-1 words)
✗ Data sparsity (need huge corpus)
✗ Can't capture long-distance dependencies
✗ Zero probability for unseen n-grams (need smoothing)

Example:
'The quick brown fox jumps over the lazy dog'

Bigram: P(word | previous)
- Only uses previous 1 word
- Misses that 'fox' is subject and 'jumps' is verb
- Can't learn 'fox usually does jumping action'

**Neural Language Models:**

Basic idea:
- Use neural network to learn dense representations
- Entire sentence history compressed into hidden state

Architecture (LSTM):
```
Word embedding → LSTM cell → LSTM cell → LSTM cell → Output layer
   w_t           (h_t)        (h_{t+1})    (h_{t+2})   P(w_{t+3})
```

Example:
'The quick brown fox jumps'

LSTM processes:
- h_0 = zeros (initial)
- h_1 = LSTM('the', h_0)
- h_2 = LSTM('quick', h_1)
- h_3 = LSTM('brown', h_2)
- h_4 = LSTM('fox', h_3)
- h_5 = LSTM('jumps', h_4)
- output = softmax(h_5) → P(next word)

Hidden state h_5 contains:
- Full sequence history (compressed)
- Subject 'fox'
- Verb 'jumps'
- Adjectives 'quick', 'brown'
- All relevant information!

Pros:
✓ Can capture long-distance dependencies
✓ Handles rare words (embedding generalizes)
✓ Learns useful representations
✓ Better performance

Cons:
✗ Requires training (need GPU)
✗ Can overfit on small datasets
✗ Slower inference than n-grams
✗ Not interpretable

**Comparison:**

| Aspect | N-gram | Neural |
|--------|--------|--------|
| **Context length** | Limited (2-5) | Unlimited |
| **Long-distance** | ✗ Fails | ✓ Works |
| **Data requirement** | Needs big corpus | Works with medium data |
| **Training** | None | Requires GPU |
| **Inference speed** | Very fast | Slower |
| **Perplexity** | High (100+) | Low (20-50) |
| **Interpretability** | Easy | Hard |
| **Use case** | Baseline, fast | Production |

**Modern approach:**

Transformer (most recent)
- Uses attention mechanism
- Attends to any word in sentence
- Context: Full sentence
- Perplexity: 20-50
- Better than LSTM

Example (Transformer attention):
'The quick brown fox jumps'

When predicting after 'jumps':
- Attends 90% to 'fox' (subject)
- Attends 80% to 'quick' (modifier)
- Attends 10% to 'the' (article)
- Ignores 'brown' slightly (already in quick)

Result:
Transformer sees 'subject is quick fox, predict verb action'
→ 'over', 'through', 'to' (high probability)
✗ 'the', 'is' (low probability)

**Recommendation:**

- N-gram: Fast baseline for simple tasks
- LSTM: Good tradeoff, still used
- Transformer: Best performance, use if possible"

### Implementation Questions

**3. Implement an n-gram language model with smoothing.**

*Good Answer:*
```python
from collections import defaultdict, Counter
import math

class NGramLM:
    def __init__(self, n=2):
        self.n = n
        self.ngram_counts = Counter()
        self.context_counts = Counter()
        self.vocab = set()
    
    def train(self, sentences):
        """Train n-gram model"""
        for sentence in sentences:
            # Add start tokens
            tokens = ['<START>'] * (self.n - 1) + sentence + ['<END>']
            self.vocab.update(tokens)
            
            # Count n-grams
            for i in range(len(tokens) - self.n + 1):
                ngram = tuple(tokens[i:i+self.n])
                context = ngram[:-1]
                word = ngram[-1]
                
                self.ngram_counts[ngram] += 1
                self.context_counts[context] += 1
    
    def prob_laplace(self, word, context):
        """Laplace smoothing"""
        ngram = context + (word,)
        context_count = self.context_counts[context]
        ngram_count = self.ngram_counts[ngram]
        V = len(self.vocab)
        
        return (ngram_count + 1) / (context_count + V)
    
    def prob_backoff(self, word, context, weight=0.75):
        """Back-off smoothing"""
        ngram = context + (word,)
        context_count = self.context_counts[context]
        ngram_count = self.ngram_counts[ngram]
        
        if context_count >= 5:  # Use trigram if reliable
            return ngram_count / max(context_count, 1)
        else:  # Back off to bigram
            if len(context) > 1:
                # Remove oldest word
                lower_context = context[1:]
                return weight * self.prob_backoff(word, lower_context, weight)
            else:
                # Back off to unigram
                unigram_count = sum(count for (w,), count in self.context_counts.items() if w == word)
                total = sum(self.context_counts.values())
                return unigram_count / max(total, 1)
    
    def perplexity(self, test_sentences, smoothing='laplace'):
        """Compute perplexity"""
        log_prob_sum = 0
        word_count = 0
        
        for sentence in test_sentences:
            tokens = ['<START>'] * (self.n - 1) + sentence + ['<END>']
            
            for i in range(len(tokens) - self.n + 1):
                ngram = tuple(tokens[i:i+self.n])
                context = ngram[:-1]
                word = ngram[-1]
                
                if smoothing == 'laplace':
                    prob = self.prob_laplace(word, context)
                else:
                    prob = self.prob_backoff(word, context)
                
                log_prob_sum += math.log(max(prob, 1e-10))
                word_count += 1
        
        return math.exp(-log_prob_sum / word_count)
    
    def generate(self, max_length=10):
        """Generate text"""
        context = tuple(['<START>'] * (self.n - 1))
        tokens = []
        
        for _ in range(max_length):
            # Get all possible next words
            next_words = []
            for ngram in self.ngram_counts:
                if ngram[:-1] == context:
                    next_words.append((ngram[-1], self.ngram_counts[ngram]))
            
            if not next_words:
                break
            
            # Sample proportional to frequency
            total = sum(count for _, count in next_words)
            probs = [count / total for _, count in next_words]
            
            import random
            next_word = random.choices([w for w, _ in next_words], weights=probs)[0]
            
            if next_word == '<END>':
                break
            
            tokens.append(next_word)
            
            # Update context (slide window)
            context = (context + (next_word,))[-( self.n - 1):]
        
        return tokens

# Usage
train = [
    ['the', 'cat', 'sat', 'on', 'the', 'mat'],
    ['the', 'cat', 'sat', 'by', 'the', 'door'],
    ['the', 'dog', 'sat', 'on', 'the', 'porch'],
]

model = NGramLM(n=2)
model.train(train)

# Test
test = [['the', 'cat', 'sat']]

ppl_laplace = model.perplexity(test, 'laplace')
ppl_backoff = model.perplexity(test, 'backoff')

print(f"Laplace: {ppl_laplace:.2f}")
print(f"Back-off: {ppl_backoff:.2f}")

# Generate
text = model.generate(10)
print(' '.join(text))
```

**4. Implement a simple LSTM language model.**

*Good Answer:*
```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

class LSTMLanguageModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim=100, hidden_dim=256, num_layers=2, dropout=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim, num_layers,
            batch_first=True, dropout=dropout
        )
        self.fc = nn.Linear(hidden_dim, vocab_size)
    
    def forward(self, x):
        embedded = self.embedding(x)  # (batch, seq_len, embedding_dim)
        lstm_out, _ = self.lstm(embedded)  # (batch, seq_len, hidden_dim)
        logits = self.fc(lstm_out)  # (batch, seq_len, vocab_size)
        return logits

class LanguageModelTrainer:
    def __init__(self, model, vocab_size, device='cpu'):
        self.model = model.to(device)
        self.device = device
        self.optimizer = optim.Adam(model.parameters(), lr=0.001)
        self.criterion = nn.CrossEntropyLoss()
    
    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0
        
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)
            
            # Forward
            logits = self.model(batch_x)  # (batch, seq_len, vocab_size)
            
            # Reshape for loss
            logits = logits.view(-1, logits.size(-1))
            batch_y = batch_y.view(-1)
            
            # Loss
            loss = self.criterion(logits, batch_y)
            
            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    def evaluate(self, test_loader):
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                
                logits = self.model(batch_x)
                logits = logits.view(-1, logits.size(-1))
                batch_y = batch_y.view(-1)
                
                loss = self.criterion(logits, batch_y)
                total_loss += loss.item()
        
        return total_loss / len(test_loader)
    
    def generate(self, start_tokens, max_length=50, temperature=1.0):
        """Generate text using model"""
        self.model.eval()
        tokens = start_tokens.copy()
        
        with torch.no_grad():
            for _ in range(max_length):
                input_tensor = torch.tensor([tokens[-50:]]).to(self.device)
                logits = self.model(input_tensor)
                
                # Get logits of last position
                last_logits = logits[0, -1] / temperature
                
                # Sample
                probs = torch.softmax(last_logits, dim=0)
                next_token = torch.multinomial(probs, 1).item()
                
                tokens.append(next_token)
                
                if next_token == END_TOKEN_ID:
                    break
        
        return tokens

# Usage
vocab_size = 5000
embedding_dim = 128
hidden_dim = 256
num_layers = 2

model = LSTMLanguageModel(vocab_size, embedding_dim, hidden_dim, num_layers)
trainer = LanguageModelTrainer(model, vocab_size, device='cuda')

# Prepare data
train_sequences = [...]  # List of token sequences
train_inputs = [seq[:-1] for seq in train_sequences]
train_targets = [seq[1:] for seq in train_sequences]

train_dataset = TensorDataset(
    torch.tensor(train_inputs),
    torch.tensor(train_targets)
)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# Train
for epoch in range(10):
    loss = trainer.train_epoch(train_loader)
    print(f"Epoch {epoch+1}, Loss: {loss:.4f}")

# Generate
start = [token_id_for('The')]
generated = trainer.generate(start, max_length=100, temperature=0.8)
```

---

## ✅ Best Practices

1. **Choose appropriate model:**
   - N-gram: Baseline, fast, limited context
   - RNN/LSTM: Better for sequence, still trainable
   - Transformer: Best performance, use for production

2. **Data preparation:**
   - Clean and tokenize consistently
   - Handle special tokens (START, END)
   - Maintain proper sequence order
   - Use appropriate batch sizes

3. **Training considerations:**
   - Use gradient clipping (prevent exploding gradients)
   - Monitor perplexity on validation set
   - Adjust learning rate and batch size
   - Use early stopping to prevent overfitting

4. **Evaluation:**
   - Primary: Perplexity (lower is better)
   - Secondary: Task-specific metrics
   - Always use held-out test set
   - Compare against baselines

5. **Decoding strategies:**
   - Greedy: Fast but suboptimal
   - Beam search: Better quality, slower
   - Sampling: More diverse, less predictable
   - Temperature: Control randomness

6. **Production deployment:**
   - Cache embeddings
   - Use quantization for smaller models
   - Implement batching for efficiency
   - Monitor model degradation over time

7. **Smoothing for N-grams:**
   - Laplace: Simple, adds too much probability mass
   - Back-off: Better for sparse data
   - Kneser-Ney: Most sophisticated

---

## ✨ Key Takeaways

1. **Language Model** = P(word | context), foundation of NLP

2. **N-gram models** use fixed context, fast, limited

3. **Perplexity** measures model confidence, lower is better

4. **RNNs/LSTMs** handle variable context, learn representations

5. **Vanishing gradients** problem solved by LSTM cell state

6. **Transformers** use attention, can attend to any word

7. **Beam search** finds better sequences than greedy decoding

8. **Smoothing** prevents zero probabilities in n-gram models

9. **Temperature** controls randomness in sampling

10. **Evaluation** should use perplexity, not just accuracy

11. **Modern LMs** (BERT, GPT) use massive pre-trained transformers

12. **Context window** trades performance (longer better) for speed

---

[← Back to NLP](./README.md)
