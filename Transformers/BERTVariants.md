# BERT and Variants

## 📚 Overview

**BERT (Bidirectional Encoder Representations from Transformers)** = Foundational pre-trained model that revolutionized NLP.

**Key innovation:**

```
Before BERT (language models):
- RNNs: Process left-to-right
- Unidirectional: Use only past context
- Limited context: Hidden state bottleneck

BERT innovation:
- Transformers: Process all words simultaneously
- Bidirectional: Use both past AND future context
- Self-attention: Direct access to all words

Example: Disambiguating "bank"
"I walked along the bank of the river"
"I deposited money at the bank"

LSTM approach:
Process left-to-right: "I walked along the bank"
At "bank", only seen left context
Ambiguous!

BERT approach:
See full sentence before processing
"bank" sees: walked, along, river (context = water)
OR: deposited, money (context = finance)
Bidirectional context resolves ambiguity

Impact:
Pre-BERT: Supervised learning, task-specific models
Post-BERT: Pre-trained models, fine-tune for tasks
(Transfer learning revolution)
```

---

## 🏗️ BERT Architecture

**Bidirectional training with masked language modeling.**

### Core Components

```
Transformer encoder stack:
Input: Tokenized text with [CLS], [SEP] tokens
       └─ [CLS] text tokens [SEP] more tokens [SEP]

Processing:
1. Token embeddings (learned)
2. Positional embeddings (absolute position)
3. Token type embeddings (sentence A vs B)
4. Sum embeddings
5. Transformer encoder layers (12 or 24 layers)

Output: Contextualized embeddings for each token
        [CLS] embedding used for classification

Key difference from GPT:
GPT: Unidirectional (left-to-right)
BERT: Bidirectional (sees full context)

Training objectives:
1. Masked language modeling (MLM)
2. Next sentence prediction (NSP)
```

### Masked Language Modeling (MLM)

```
Objective: Predict masked tokens

Process:
1. Select 15% of tokens randomly
2. For selected tokens:
   - 80%: Replace with [MASK]
   - 10%: Replace with random token
   - 10%: Keep original
3. Train to predict original token

Example:
Original: "The cat sat on the mat"
Selected: positions 2, 5 (indices)
Masked: "The cat [MASK] on the [MASK]"
Task: Predict "sat" and "mat"

Why 80/10/10 split?
- 80% mask: Model learns to use context
- 10% random: Model handles noisy input (robustness)
- 10% keep: Model learns that sometimes word unchanged

Why not just mask and predict?
Masks invisible at test time
Model might learn to ignore actual words
Solution: Random/keep forces model to attend to input

Loss:
L = -log P(masked_word | context)
Train to maximize probability of correct word
```

### Next Sentence Prediction (NSP)

```
Objective: Predict if second sentence follows first

Process:
1. Take two sentences: A and B
2. 50% of time: B actually follows A (IsNext)
3. 50% of time: B random sentence (NotNext)
4. Feed: [CLS] A [SEP] B [SEP]
5. Train to predict: IsNext or NotNext

Example:
A: "The man went to the store"
B: "He bought some milk" → IsNext (1)

A: "The man went to the store"
B: "Dogs are fluffy animals" → NotNext (0)

Why useful?
Teaches model about discourse structure
Sentence relationships
Can help with QA, NLI tasks

Loss:
L_mlm + L_nsp = combined loss
Both trained jointly

Criticism:
NSP turned out less useful than expected
RoBERTa removed it (no performance loss)
```

### Embeddings

```
BERT embeddings = Token + Position + Type

Token embeddings:
Learned vocabulary: 30,522 tokens
Special tokens: [CLS], [SEP], [MASK], [UNK], [PAD]
Word tokens: Subword tokens (WordPiece)

WordPiece tokenization:
Split words into subword units
"playing" → "play" + "##ing"
"##" indicates continuation

Why subwords?
✓ Handles rare words (OOV: out-of-vocabulary)
✓ Morphological structure (similar tokens together)
✗ More tokens per sequence (longer computation)

Position embeddings:
Absolute positions: 0, 1, 2, ..., 511
Learned embeddings (not sinusoidal like original Transformer)
Max sequence length: 512 tokens

Type embeddings:
Sentence A: Token type = 0
Sentence B: Token type = 1
For single sentence: All tokens type = 0

Combination:
e_token = word_embedding + position_embedding + type_embedding

Example:
Token: "playing" → embedding_500
Position: 4 → embedding_4
Type: 0 → embedding_0
Combined: embedding_500 + embedding_4 + embedding_0
```

---

## 📊 BERT Pre-training

**Large-scale unsupervised learning on unlabeled text.**

### Pre-training Corpus

```
Data:
- BooksCorpus: 800M words, books
- English Wikipedia: 2500M words, articles
- Total: 3.3B words

Processing:
- Tokenization (WordPiece)
- Sentence pairs (A, B combinations)
- MLM: 15% tokens masked
- NSP: 50% IsNext, 50% NotNext

Training:
- Batch size: 256
- Learning rate: 1e-4
- Optimizer: Adam
- Steps: 100K steps
- Hardware: 4x TPU v2 or 8x GPU

Time:
16 GPU days (for BERT-base)
More for BERT-large

Cost:
~$3000-7000 in compute (2018 prices)
Orders of magnitude cheaper than modern LLMs
But still expensive

Model sizes:
BERT-base: 110M parameters
BERT-large: 340M parameters
```

### Why Pre-training Works

```
Motivation:
Transfer learning shown powerful in vision
ImageNet: 1.2M images with labels
Fine-tune on downstream tasks: Better than training from scratch

NLP pre-training:
Unlabeled text: Trillions of tokens available
Learn general language understanding: Syntax, semantics
Transfer to downstream: Tasks with small labeled data

Mechanism:
MLM: Learn word predictions from context
     Requires understanding:
     - Morphology (word structure)
     - Syntax (sentence structure)
     - Semantics (word meaning)

NSP: Learn sentence relationships
     Discourse, coherence

Result:
Embeddings encode linguistic knowledge
Fine-tuning uses embeddings + trains task-specific layers
Faster convergence, better performance

Example impact:
SQuAD question answering
Baseline (from scratch): 70% F1
BERT fine-tuned: 93% F1 (superhuman!)

GLUE benchmark (9 tasks):
Baseline: 70% average
BERT: 79.5% average

All without task-specific architecture!
Just fine-tune same pre-trained model
```

---

## 🔧 BERT Fine-tuning

**Adapting pre-trained BERT to downstream tasks.**

### Fine-tuning Architecture

```
Two common patterns:

1. Classification (text classification, NLI, QA)
Use [CLS] token representation

Input: [CLS] text tokens [SEP]
       └─ [CLS] output is task representation

Architecture:
[CLS] embedding → Fully connected layer → softmax → logits
                  (task-specific weights)

Example: Sentiment classification
Input: [CLS] "I love this movie" [SEP]
[CLS] embedding: (768-dim for BERT-base)
FC layer: 768 → 2 (positive/negative)
Output: Logits for binary classification

2. Token classification (NER, POS tagging)
Use each token representation

Input: [CLS] token1 token2 token3 [SEP]
Output: [CLS] out1 out2 out3 [SEP]

Each token output:
Token embedding → fully connected → softmax → class label

Example: Named Entity Recognition
Input: [CLS] John works at Apple in NYC [SEP]
Outputs:
- John: PER (person)
- works: O (other)
- at: O
- Apple: ORG (organization)
- in: O
- NYC: LOC (location)
```

### Fine-tuning Process

```
Hyperparameter selection:
Batch size: 8, 16, 32
Learning rate: 2e-5, 3e-5, 5e-5 (small!)
Epochs: 2-4
Warmup: 10% of steps

Why small learning rate?
Pre-trained weights already good
Large learning rate → forget pre-training
Small learning rate → adapt gently

Training procedure:
1. Initialize BERT with pre-trained weights
2. Add task-specific layer(s)
3. Train on task data
4. Evaluate on dev set
5. Hyperparameter tuning if needed

Early stopping:
Monitor validation metric
Stop if no improvement for N checkpoints
Prevents overfitting on small datasets

Results:
Most tasks: 2-4 epochs sufficient
Convergence fast compared to training from scratch
```

### Fine-tuning Variants

```
1. Full fine-tuning:
Update all BERT parameters + new layers
Expensive (all gradients)
Usually best performance

2. Feature extraction:
Freeze BERT weights
Only train new task layer
Fast, cheap
Works if task close to pre-training
(e.g., sentiment classification)

3. Layer-wise learning rate:
Different learning rates for different layers
Lower layers: Smaller learning rate (preserve pre-training)
Higher layers: Larger learning rate (adapt to task)
Implementation complex but works well

4. LoRA (Low-Rank Adaptation):
Add low-rank matrices to weights
A_delta = A × B (low rank)
Train A, B (much fewer parameters)
Freeze original BERT
Efficient fine-tuning

Example:
W_new = W_old + A × B
where A is 768×8, B is 8×768
Adding 8×1536 parameters instead of 768×768
96% parameter reduction!

5. Adapter modules:
Add small bottleneck layers
Between BERT layers
Only train adapters
Freeze BERT
Another parameter-efficient approach
```

---

## 🚀 BERT Variants

**Improvements and alternatives to original BERT.**

### RoBERTa (Robustly Optimized BERT)

```
Motivation:
BERT pre-training suboptimal
Questions: Why NSP? Is 15% masking ratio best?
          How long to train?
          What data and order matter?

RoBERTa improvements:

1. Removed NSP:
Original: MLM + NSP (both losses)
RoBERTa: MLM only
Finding: NSP not useful (downstream performance same)
         Hurts performance on some tasks
Result: Simpler training, better results

2. Better masking:
Original: Fixed masking per epoch
RoBERTa: Dynamic masking each epoch
         Different masks each time
Finding: Model sees more variation
         Improves robustness
         Slower convergence but better final performance

3. Larger batches:
Original: Batch 256
RoBERTa: Batch 2048
Finding: Larger batches → more stable gradients
         But slower iterations
         Overall faster convergence (better data efficiency)

4. Longer training:
Original: 100K steps
RoBERTa: 500K steps (5x longer!)
Data: Original data + more (160GB total text)
Finding: Pre-training not saturated
         More training → better results

5. Different tokenization:
Original: WordPiece (shared with Google)
RoBERTa: BPE (byte-pair encoding)
         Different vocabulary
         Subtle differences in tokenization

Results:
GLUE: 79.5% (BERT) → 80.5% (RoBERTa)
SQuAD: 93.2% (BERT) → 94.6% (RoBERTa)

Modest improvements but statistically significant
More importantly: Better training methodology

Lessons:
Pre-training hyperparameters matter!
Masking strategy important
Longer training helps (not saturated)
NSP not necessary
```

### ALBERT (A Lite BERT)

```
Motivation:
BERT-large: 340M parameters
Too large for mobile, edge devices
Can we compress without losing performance?

ALBERT techniques:

1. Parameter sharing:
Traditional: Each layer different weights
ALBERT: Share parameters across layers
        All 12 layers use same weights

Effect:
Parameter count: 340M → 70M (5x reduction!)
Computation cost: Similar (still 12 forward passes)
Performance: Minimal loss (~1-2%)

Implementation:
Layer_i = Layer_shared (parameters reused)

Benefit:
- Smaller model size
- Faster loading
- Fits in memory better

Concern:
Reduces model capacity
Might not work for all tasks

2. Factorized embeddings:
Traditional: Vocabulary → 768-dim embedding
ALBERT: Vocabulary → 128-dim → 768-dim (two layers)

Effect:
Vocabulary embedding: 30K × 768 = 23M params
Factorized: 30K × 128 + 128 × 768 = 4.8M params
5x fewer parameters for embeddings!

Why separate embedding size?
Embedding layer used once (input)
Hidden layers used many times
Can use smaller embeddings

3. Sentence order prediction (SOP):
Replace NSP with SOP
Instead of: Next sentence or random
SOP: Next sentence in order, or order reversed

Motivation:
NSP too easy (topic vs random)
Model can cheat (detect topics)
SOP harder: Must understand word order

Finding:
SOP > NSP (better signal)
But not crucial to results

Results:
ALBERT-base: 12M parameters (vs BERT-base 110M)
            Similar performance
            2x faster training

ALBERT-large: 70M parameters (vs BERT-large 340M)
             Better downstream performance than BERT-large
             Efficient!

Lessons:
Parameter sharing works better than expected
Embedding factorization effective
Smaller doesn't mean worse if designed well
```

### ELECTRA

```
Motivation:
MLM wastes computation
Only 15% of tokens supervised
75% of compute on random [MASK] tokens
Can we use all tokens for learning?

Discriminative pre-training:

Generator network:
Small BERT-like model (fast)
Predicts masked tokens (like MLM)
Generates fake tokens for 15% positions

Discriminator network:
Same size as generator
Sees corrupted sequence (some tokens fake)
Task: Detect which tokens replaced
      Binary classification per token
      Real or fake?

Two-stage training:

Stage 1:
Generator and discriminator trained jointly
Generator: Minimize MLM loss
Discriminator: Minimize detection loss

Result:
Generator creates plausible fake tokens
Discriminator learns to detect them

Stage 2:
Drop generator
Fine-tune discriminator on downstream tasks

Why discriminative > MLM?

MLM issues:
- [MASK] token unrealistic (not in test text)
- Only supervised 15% of tokens
- Indirect objective (predict masked word)

Discriminative:
- All tokens supervised (real or fake?)
- Uses both real tokens (predict real) and fake (predict fake)
- Direct signal: Binary classification
- More tokens contribute to gradients

Results:
ELECTRA-small (14M params): Better than BERT-base (110M)!
ELECTRA-large: Competitive with RoBERTa

Efficiency:
Fewer parameters, better results
Indicates method more important than scale

Lessons:
Objective design crucial
Discriminative better than generative for representation learning
Data efficiency possible with right method
```

### DeBERTa (Decoding-enhanced BERT)

```
Motivation:
BERT architecture unchanged since 2018
Transformers themselves improving
Can better transformer architecture help BERT?

DeBERTa improvements:

1. Disentangled attention:
Standard attention: Combine position and content in one score

Query representation split:
q = q_content + q_position
Key representation split:
k = k_content + k_position

Attention:
Similarity computed separately:
score = q_content^T k_content + q_content^T k_position + 
         q_position^T k_content + q_position^T k_position

Effect:
Model explicitly separates content and position
Content matching independent of position
Position encoding more flexible
More expressive attention

2. Enhanced mask decoder:
Standard: Attention layer uses context all at once

DeBERTa: Two-stage decoding
Stage 1: Compute attention
Stage 2: Aggregate with position bias

Position bias: Explicit relative position information
Can capture long-range dependencies better

3. Improved pretraining objective:
MLM + RTP (replaced token prediction)
Similar to ELECTRA but integrated

4. Scaling and efficiency:
Uses ALiBi (Attention with Linear Biases)
Instead of learned position embeddings
Scales to longer sequences naturally

Results:
DeBERTa-large: Beats BERT and RoBERTa on GLUE
SuperGLUE: 90.7% (beats previous SOTA)

On SQuAD v2: 96% (superhuman)

Lessons:
Architecture improvements still possible
Disentangling is elegant principle
Position handling crucial for performance
Scaling to larger models worth it
```

---

## 📊 BERT Performance Comparison

```
| Model | Params | GLUE | SQuAD | Speed | Training |
|-------|--------|------|-------|-------|----------|
| BERT-base | 110M | 79.5% | 93.2% | 1x | 100K steps |
| BERT-large | 340M | 81.6% | 95.5% | 0.5x | 100K steps |
| RoBERTa-base | 125M | 79.8% | 94.6% | 1x | 500K steps |
| RoBERTa-large | 355M | 83.5% | 95.8% | 0.5x | 500K steps |
| ALBERT-base | 12M | 79.8% | - | 2x | 100K steps |
| ALBERT-large | 70M | 82.1% | 92.7% | 1.5x | 100K steps |
| ELECTRA-small | 14M | 80.9% | 91.9% | 3x | 400K steps |
| ELECTRA-large | 335M | 84.5% | 95.2% | 0.7x | 400K steps |
| DeBERTa-large | 400M | 85.6% | 96.0% | 0.4x | 500K steps |

GLUE: General Language Understanding Evaluation (9 tasks)
SQuAD: Question answering benchmark

Key observations:
- Larger models better (but slower)
- RoBERTa > BERT (training methodology)
- ALBERT: Smaller but good (parameter sharing)
- ELECTRA-small competitive with BERT-base (method > size)
- DeBERTa best (architecture improvements)
- Training time significant (RoBERTa, DeBERTa use more steps)
```

---

## 💻 BERT Implementation

```python
import torch
import torch.nn as nn
from transformers import BertModel, BertTokenizer

class BertForClassification(nn.Module):
    """Fine-tuning BERT for text classification"""
    
    def __init__(self, num_classes=2, pretrained='bert-base-uncased'):
        super().__init__()
        self.bert = BertModel.from_pretrained(pretrained)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_classes)
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, input_ids, attention_mask):
        """
        input_ids: (batch_size, seq_len)
        attention_mask: (batch_size, seq_len)
        """
        # Get BERT output
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        # Use [CLS] token (first token)
        cls_output = outputs.last_hidden_state[:, 0, :]
        # (batch_size, hidden_size)
        
        # Dropout for regularization
        cls_output = self.dropout(cls_output)
        
        # Classification layer
        logits = self.classifier(cls_output)
        # (batch_size, num_classes)
        
        return logits

# Fine-tuning example
def train_bert_classifier():
    """Train BERT on classification task"""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load pre-trained model
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    model = BertForClassification(num_classes=2).to(device)
    
    # Optimizer (small learning rate for fine-tuning)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-5)
    
    # Loss function
    criterion = nn.CrossEntropyLoss()
    
    # Training loop
    texts = ["I love this movie!", "This is terrible."]
    labels = [1, 0]  # 1=positive, 0=negative
    
    for epoch in range(3):
        model.train()
        total_loss = 0
        
        for text, label in zip(texts, labels):
            # Tokenize
            encoded = tokenizer.encode_plus(
                text,
                max_length=128,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            
            input_ids = encoded['input_ids'].to(device)
            attention_mask = encoded['attention_mask'].to(device)
            label_tensor = torch.tensor([label]).to(device)
            
            # Forward pass
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, label_tensor)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")
    
    # Inference
    model.eval()
    test_text = "This movie is amazing!"
    encoded = tokenizer.encode_plus(
        test_text,
        max_length=128,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
    
    with torch.no_grad():
        input_ids = encoded['input_ids'].to(device)
        attention_mask = encoded['attention_mask'].to(device)
        logits = model(input_ids, attention_mask)
        probs = torch.softmax(logits, dim=1)
        prediction = probs.argmax(dim=1).item()
    
    print(f"Prediction: {'Positive' if prediction == 1 else 'Negative'}")
    print(f"Confidence: {probs[0, prediction]:.4f}")

# Token classification (NER)
class BertForTokenClassification(nn.Module):
    """BERT for token-level tasks (NER, POS tagging)"""
    
    def __init__(self, num_labels=9, pretrained='bert-base-uncased'):
        super().__init__()
        self.bert = BertModel.from_pretrained(pretrained)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        # Use all token outputs (not just [CLS])
        sequence_output = outputs.last_hidden_state
        # (batch_size, seq_len, hidden_size)
        
        sequence_output = self.dropout(sequence_output)
        
        logits = self.classifier(sequence_output)
        # (batch_size, seq_len, num_labels)
        
        return logits

# Extraction of embeddings
def extract_bert_embeddings():
    """Extract contextualized embeddings from BERT"""
    
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    model = BertModel.from_pretrained('bert-base-uncased', output_hidden_states=True)
    
    text = "The cat sat on the mat"
    encoded = tokenizer.encode_plus(
        text,
        return_tensors='pt',
        padding=True
    )
    
    with torch.no_grad():
        outputs = model(**encoded)
    
    # Last hidden state
    embeddings = outputs.last_hidden_state
    # (1, seq_len, 768)
    
    # Can also use hidden states from earlier layers
    all_hidden_states = outputs.hidden_states
    # tuple of 13 tensors (input embedding + 12 layers)
    
    # Average pooling (get sentence embedding)
    attention_mask = encoded['attention_mask']
    mask_expanded = attention_mask.unsqueeze(-1).expand(embeddings.size()).float()
    sum_embeddings = (embeddings * mask_expanded).sum(1)
    sum_mask = mask_expanded.sum(1)
    sentence_embeddings = sum_embeddings / sum_mask
    # (1, 768)
    
    return sentence_embeddings
```

---

## 💡 Interview Questions

### Conceptual Questions

**1. Explain why BERT's bidirectional training gives it advantages over previous unidirectional language models like GPT. What are the trade-offs?**

*Good Answer:*
"BERT introduced bidirectional training, fundamentally different from prior language models like GPT. Understanding the advantages and trade-offs is crucial for knowing when to use which model.

**Unidirectional (GPT) Model:**

Architecture:
Process left-to-right: word_1 → word_2 → → word_n
Each position only sees previous context

Hidden state at position i:
h_i = f(word_1, word_2, ..., word_i)
      └─ depends only on left context

Advantage:
- Natural generative: Hidden state = current understanding
- Suited for generation: sample next word from P(word | context)

Limitation:
- Can't use future context
- Ambiguous words hard to resolve

Example: Resolving "bank"
"I walked along the bank of the river"

GPT processing:
- Sees "I walked along the"
- At "bank", only has "walked along"
- Two interpretations:
  Financial institution (walked → withdrew money)
  Riverbank (walked → near water)
- Only later tokens resolve (see "river")
- But hidden state already fixed at "bank"
- Model must propagate back (harder)

**Bidirectional (BERT) Model:**

Architecture:
Process all at once: See full sequence before computing representations
Each position sees both left AND right context

Representation at position i:
h_i = f(word_1, ..., word_i, ..., word_n)
      └─ depends on both left and right

Advantage:
- Direct access to full context
- Ambiguity resolved immediately

Example: Same sentence
"I walked along the bank of the river"

BERT processing:
- Sees entire sentence first
- At "bank", has "along", "of", "river"
- Immediate signal: bank = riverbank
- Representation incorporates full context
- Clear disambiguation

**Mechanisms:**

Self-attention explains bidirectionality:

Standard attention:
score(i,j) = query_i · key_j
Attention(i) = softmax over all j of score(i,j) * value_j

Key difference:
GPT (causal mask): score(i,j) = 0 if j > i
                   Can't attend to future
BERT (no mask): Can attend to any position
                Full access

Example (4 words: I love this movie):
GPT attention:
- Position 0 (I): Can attend to [0]
- Position 1 (love): Can attend to [0, 1]
- Position 2 (this): Can attend to [0, 1, 2]
- Position 3 (movie): Can attend to [0, 1, 2, 3]

BERT attention:
- Position 0: Can attend to [0, 1, 2, 3]
- Position 1: Can attend to [0, 1, 2, 3]
- Position 2: Can attend to [0, 1, 2, 3]
- Position 3: Can attend to [0, 1, 2, 3]

BERT can "look ahead" - fundamental difference!

**Trade-offs:**

BERT advantages:
✓ Better representations (full context)
✓ Superior for understanding tasks
✓ Classification, QA: Near-perfect disambiguation
✓ Transfer learning: Rich pre-trained knowledge

BERT limitations:
✗ Can't generate naturally
✗ No causal structure (all words equal)
✗ Not suited for autoregressive generation
✗ [MASK] unrealistic at test time

GPT advantages:
✓ Natural generative model
✓ Can generate text: P(next word | context)
✓ Suited for few-shot learning (prompt completion)
✓ Natural language generation
✓ Scales well (more data = better)

GPT limitations:
✗ Limited context (can't look ahead)
✗ Weaker on understanding (may miss dependencies)
✗ Cold start: Early tokens only see themselves
✗ Longer path to disambiguate

**Comparison Table:**

| Aspect | BERT (Bidirectional) | GPT (Unidirectional) |
|--------|----------------------|----------------------|
| Context | Both sides | Left only |
| Best for | Understanding, classification | Generation |
| Disambiguation | Direct | Indirect |
| Pre-training | MLM (masked) | Causal LM |
| Training speed | Slow (full attention) | Fast (causal mask) |
| Fine-tuning | Easy (all tokens seen) | Needs decoding |
| Generation quality | Not suited | Natural |
| Scale advantage | Limited | Scales to billions |

**Downstream Task Performance:**

BERT > GPT on:
- Sentiment classification
- NLI (natural language inference)
- SQuAD (question answering)
- NER (named entity recognition)
- Anything needing understanding

GPT > BERT on:
- Text generation
- Story writing
- Few-shot learning
- Open-ended tasks
- Scaling (more parameters)

Example numbers:
SQuAD question answering:
- BERT: 93% F1 (understanding task)
- GPT-2: 88% F1 (can't fully leverage generation)

Story writing (GPT focused task):
- BERT: Can't (no generation mechanism)
- GPT-2: Coherent stories

**Modern Perspective:**

Why BERT won for NLP (initially):
- Better on supervised tasks (most NLP before 2020)
- Smaller model size (practical)
- Clearer transfer learning (standardized fine-tuning)

Why GPT-3 changed everything:
- Scaling (175B parameters vs 340M for BERT-large)
- Few-shot learning (in-context learning)
- Unified architecture (one model for everything)
- Generation capability (needed for new tasks)

Lesson:
Bidirectionality helps for understanding
But massive scale + better pre-training > directionality
GPT-3: Unidirectional but so large, it's better

**Hybrid Approaches:**

Modern models (e.g., T5) use both:
- Encoder (bidirectional): Understand input
- Decoder (unidirectional): Generate output

Best of both worlds!

Take-home:
BERT excellent for understanding tasks
GPT excellent for generation and scaling
Different problems need different approaches
"

**2. Discuss the improvements RoBERTa made over BERT. Why did these changes help, and which was most impactful?**

*Good Answer:*
"RoBERTa showed that BERT's pre-training was suboptimal. By systematically analyzing each design choice, researchers discovered key improvements that significantly boost performance.

**Five Key Improvements:**

1. **Removed NSP (Next Sentence Prediction)**

Original BERT:
- Two objectives: MLM + NSP
- NSP: Predict if sentence B follows A
- 50% IsNext, 50% random

Why added?
- Thought discourse understanding important
- Discourse coherence helpful for downstream tasks

RoBERTa finding:
- NSP actually hurts performance
- Removes NSP entirely

Why NSP fails:
Easy to cheat: Detect topic match
Example:
A: "The cat is on the mat"
B: "Dogs are fluffy"
Topic difference obvious (cat vs dog)
Not really learning discourse

Empirical result:
- With NSP: Lower downstream performance
- Without NSP: Higher downstream performance

Surprising! Initial intuition wrong

Impact:
- Simpler training
- Better results
- Faster training (one loss instead of two)

Lesson:
Intuitive additions may not help
Must validate empirically

2. **Dynamic Masking**

Original BERT:
- Mask tokens once during preprocessing
- Same mask used every epoch

Example:
Preprocessing: "The cat [MASK] on the mat"
Epoch 1: Train on this mask
Epoch 2: Train on same mask (repeated)
Epoch 3: Train on same mask

Issues:
- Model sees same mask repeatedly
- Limited variation
- Overfits to specific mask positions

RoBERTa improvement:
- Generate new masks each epoch
- Same sentence, different masked positions

Example:
Preprocessing: "The cat sat on the mat"
Epoch 1: "The [MASK] sat on the mat"
Epoch 2: "The cat sat [MASK] the mat"
Epoch 3: "[MASK] cat sat on the mat"

Effect:
- 10x more mask variations (if trained 10 epochs)
- Model sees full vocabulary for predicting
- Better robustness

Empirical results:
- Dynamic masking: ~0.5% improvement on most tasks
- Small but consistent

Impact:
- Modest improvement
- Minimal extra computation

3. **Larger Batch Size**

Original BERT:
- Batch size: 256
- 100K steps

RoBERTa:
- Batch size: 2048
- 500K steps (same total examples)

Why larger batches?

Gradient stability:
Larger batch → more diverse examples
More stable gradient estimates
Better direction for optimization

Optimization landscape:
Larger batches → smoother gradients
Fewer noisy updates
Converge to better solution

Trade-off:
More computation per step
Fewer steps needed (better sample efficiency)

Results:
Large batches: ~0.2% improvement
Slower wall-clock time per step
Faster convergence overall

Lesson:
Batch size affects optimization
Not just throughput!

4. **Longer Training**

Original BERT:
- 100K steps (~1M word pairs)
- ~16 GPU days training

RoBERTa:
- 500K steps (~5M word pairs)
- Much longer but better

Key finding:
Pre-training not saturated!
Model still improving at 100K steps
Continued improvement to 500K steps

Graph:
Validation loss vs steps:
100K: BERT stops (plateaus)
500K: RoBERTa keeps improving

Effect:
- Consistent improvement across tasks
- More steps → better representations

Trade-off:
Much longer training (5x)
Higher compute cost
Better final performance

Impact:
- ~0.5% improvement on most tasks
- Most expensive change
- Worth it for foundation model

Lesson:
Scaling + resources enable better models
Compute not a bottleneck in 2019

5. **Different Tokenization (BPE)**

Original BERT:
- WordPiece tokenization
- Shared with Google BERT

RoBERTa:
- BPE (byte-pair encoding)
- Different vocabulary
- Different token boundaries

Example:
WordPiece: "playing" → "play" + "##ing"
BPE: "playing" → "play" + "@@ing"

Why different?
Historical (GPT used BPE)
BPE more standard in NLP
WordPiece specific to BERT

Effect:
- Subtle token boundary differences
- Different vocabulary coverage
- Minor performance implications

Impact:
- ~0.1% change (minor)
- More for standardization than performance
- Makes comparing with other models easier

Lesson:
Tokenization matters but not critical
Different schemes converge on similar results

**Impact Ranking (Estimated):**

1. Longer training (500K vs 100K): ~0.5%
   Most data → best results

2. Dynamic masking: ~0.5%
   Regularization, robustness

3. Larger batches: ~0.2%
   Optimization quality

4. Remove NSP: Slight + (simpler)
   Removes noise

5. BPE tokenization: ~0.1%
   Standardization

Total improvement: ~1% on GLUE
(79.5% BERT → 80.5% RoBERTa)

Cumulative of small gains!

**Broader Lessons:**

1. Empirically validate assumptions:
   NSP seemed good → actually bad
   Must test

2. Training methodology matters:
   Same model + better training = better performance
   Don't just scale architecture

3. Pre-training is important:
   More data/time → significant downstream gains
   Foundation matters

4. Small improvements add up:
   0.5% + 0.5% + 0.2% + 0.1% = 1.3%
   Compound effect

5. Compute enables better models:
   RoBERTa used 5x more compute
   Results justified cost
   Pattern continues (GPT-3: even more compute)

**Modern Context:**

RoBERTa insights now standard:
- All models train longer than early experiments
- Dynamic data augmentation (similar to masking)
- Larger batches = best practice
- Multiple training objectives evaluated

RoBERTa's contribution:
- Validated pre-training matters
- Showed incremental improvements compound
- Set template for foundation model training
- Made BERT practical baseline

Comparison timeline:
2018: BERT (110M)
2019: RoBERTa (125M) - 10% improvement
2020: ELECTRA (14M-340M) - Better method
2021: DeBERTa (400M) - Better architecture
2022: LLaMA (7B-70B) - Scaling dominant

Trend:
Pre-training methodology → architecture → scale
Each provides improvement
Scale wins in end

Final insight:
RoBERTa showed foundation models not saturated
More data, time, compute = better
Justified massive investment in LLMs
"

### Implementation Questions

**3. Implement a custom BERT fine-tuning pipeline with proper hyperparameter tuning and evaluation.**

*Good Answer:*
```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import BertTokenizer, BertModel, AdamW, get_linear_schedule_with_warmup
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import json

class BertFineTuningPipeline:
    """Complete fine-tuning pipeline with hyperparameter tuning"""
    
    def __init__(self, model_name='bert-base-uncased'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model_name = model_name
        self.results = {}
    
    def create_model(self, num_classes=2):
        """Create BERT classification model"""
        class BertClassifier(nn.Module):
            def __init__(self, num_classes):
                super().__init__()
                self.bert = BertModel.from_pretrained(self.model_name)
                self.dropout = nn.Dropout(0.1)
                self.classifier = nn.Linear(768, num_classes)
            
            def forward(self, input_ids, attention_mask):
                outputs = self.bert(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                cls_output = outputs.last_hidden_state[:, 0, :]
                cls_output = self.dropout(cls_output)
                logits = self.classifier(cls_output)
                return logits
        
        model = BertClassifier(num_classes).to(self.device)
        return model
    
    def prepare_data(self, texts, labels, max_length=128, batch_size=32):
        """Tokenize and prepare data"""
        input_ids = []
        attention_masks = []
        
        for text in texts:
            encoded = self.tokenizer.encode_plus(
                text,
                add_special_tokens=True,
                max_length=max_length,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            input_ids.append(encoded['input_ids'].squeeze(0))
            attention_masks.append(encoded['attention_mask'].squeeze(0))
        
        input_ids = torch.stack(input_ids)
        attention_masks = torch.stack(attention_masks)
        labels = torch.tensor(labels)
        
        dataset = TensorDataset(input_ids, attention_masks, labels)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        return dataloader
    
    def train_epoch(self, model, dataloader, optimizer, scheduler, criterion):
        """Train for one epoch"""
        model.train()
        total_loss = 0
        predictions = []
        true_labels = []
        
        for batch in dataloader:
            input_ids, attention_mask, labels = batch
            input_ids = input_ids.to(self.device)
            attention_mask = attention_mask.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item()
            
            # Predictions for tracking
            preds = logits.argmax(dim=1).cpu().numpy()
            predictions.extend(preds)
            true_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(dataloader)
        train_acc = accuracy_score(true_labels, predictions)
        
        return avg_loss, train_acc
    
    def evaluate(self, model, dataloader, criterion):
        """Evaluate on validation/test set"""
        model.eval()
        total_loss = 0
        predictions = []
        true_labels = []
        
        with torch.no_grad():
            for batch in dataloader:
                input_ids, attention_mask, labels = batch
                input_ids = input_ids.to(self.device)
                attention_mask = attention_mask.to(self.device)
                labels = labels.to(self.device)
                
                logits = model(input_ids, attention_mask)
                loss = criterion(logits, labels)
                total_loss += loss.item()
                
                preds = logits.argmax(dim=1).cpu().numpy()
                predictions.extend(preds)
                true_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(dataloader)
        
        # Compute metrics
        accuracy = accuracy_score(true_labels, predictions)
        precision = precision_score(true_labels, predictions, zero_division=0)
        recall = recall_score(true_labels, predictions, zero_division=0)
        f1 = f1_score(true_labels, predictions, zero_division=0)
        
        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
    
    def fit(self, train_texts, train_labels, val_texts, val_labels,
            epochs=3, batch_size=32, learning_rate=2e-5,
            warmup_steps=0, weight_decay=0.01):
        """Complete fine-tuning pipeline"""
        
        print(f"\n{'='*60}")
        print(f"BERT Fine-Tuning Configuration:")
        print(f"{'='*60}")
        print(f"Epochs: {epochs}")
        print(f"Batch size: {batch_size}")
        print(f"Learning rate: {learning_rate}")
        print(f"Warmup steps: {warmup_steps}")
        print(f"Weight decay: {weight_decay}")
        print(f"Device: {self.device}")
        print(f"{'='*60}\n")
        
        # Create model
        model = self.create_model(num_classes=2)
        
        # Prepare data
        train_dataloader = self.prepare_data(
            train_texts, train_labels,
            batch_size=batch_size
        )
        val_dataloader = self.prepare_data(
            val_texts, val_labels,
            batch_size=batch_size
        )
        
        # Optimizer
        optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        
        # Scheduler
        total_steps = len(train_dataloader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        # Loss function
        criterion = nn.CrossEntropyLoss()
        
        # Training loop
        best_val_f1 = 0
        best_model_state = None
        patience = 2
        patience_counter = 0
        
        training_history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'val_f1': []
        }
        
        for epoch in range(epochs):
            print(f"Epoch {epoch + 1}/{epochs}")
            
            # Train
            train_loss, train_acc = self.train_epoch(
                model, train_dataloader, optimizer, scheduler, criterion
            )
            
            # Evaluate
            val_metrics = self.evaluate(model, val_dataloader, criterion)
            
            # Log results
            training_history['train_loss'].append(train_loss)
            training_history['train_acc'].append(train_acc)
            training_history['val_loss'].append(val_metrics['loss'])
            training_history['val_acc'].append(val_metrics['accuracy'])
            training_history['val_f1'].append(val_metrics['f1'])
            
            print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"  Val Loss: {val_metrics['loss']:.4f}, Val Acc: {val_metrics['accuracy']:.4f}")
            print(f"  Val F1: {val_metrics['f1']:.4f}")
            
            # Early stopping
            if val_metrics['f1'] > best_val_f1:
                best_val_f1 = val_metrics['f1']
                best_model_state = model.state_dict().copy()
                patience_counter = 0
            else:
                patience_counter += 1
                print(f"  Patience: {patience_counter}/{patience}")
            
            if patience_counter >= patience:
                print("Early stopping triggered")
                break
        
        # Restore best model
        if best_model_state:
            model.load_state_dict(best_model_state)
        
        self.model = model
        self.training_history = training_history
        
        return model, training_history
    
    def hyperparameter_search(self, train_texts, train_labels,
                             val_texts, val_labels):
        """Grid search for best hyperparameters"""
        
        hyperparams = {
            'learning_rate': [2e-5, 3e-5, 5e-5],
            'batch_size': [16, 32],
            'epochs': [2, 3],
            'warmup_ratio': [0.0, 0.1],
        }
        
        results = []
        config_id = 1
        
        for lr in hyperparams['learning_rate']:
            for bs in hyperparams['batch_size']:
                for ep in hyperparams['epochs']:
                    for warmup in hyperparams['warmup_ratio']:
                        
                        print(f"\n{'='*60}")
                        print(f"Configuration {config_id}")
                        print(f"LR={lr}, BS={bs}, Epochs={ep}, Warmup={warmup}")
                        print(f"{'='*60}")
                        
                        # Calculate warmup steps
                        train_size = len(train_texts)
                        steps_per_epoch = train_size // bs
                        warmup_steps = int(steps_per_epoch * ep * warmup)
                        
                        # Train
                        model, history = self.fit(
                            train_texts, train_labels,
                            val_texts, val_labels,
                            epochs=ep,
                            batch_size=bs,
                            learning_rate=lr,
                            warmup_steps=warmup_steps
                        )
                        
                        # Best metrics
                        best_val_f1 = max(history['val_f1'])
                        best_val_acc = max(history['val_acc'])
                        
                        results.append({
                            'config_id': config_id,
                            'learning_rate': lr,
                            'batch_size': bs,
                            'epochs': ep,
                            'warmup_ratio': warmup,
                            'best_val_f1': best_val_f1,
                            'best_val_acc': best_val_acc
                        })
                        
                        print(f"Best Val F1: {best_val_f1:.4f}")
                        
                        config_id += 1
        
        # Sort by F1 score
        results.sort(key=lambda x: x['best_val_f1'], reverse=True)
        
        print(f"\n{'='*60}")
        print("TOP 5 CONFIGURATIONS:")
        print(f"{'='*60}")
        
        for i, result in enumerate(results[:5]):
            print(f"\n#{i+1}: Config {result['config_id']}")
            print(f"  LR: {result['learning_rate']}")
            print(f"  Batch Size: {result['batch_size']}")
            print(f"  Epochs: {result['epochs']}")
            print(f"  Warmup Ratio: {result['warmup_ratio']}")
            print(f"  Best Val F1: {result['best_val_f1']:.4f}")
            print(f"  Best Val Acc: {result['best_val_acc']:.4f}")
        
        return results
    
    def predict(self, texts):
        """Make predictions on new texts"""
        self.model.eval()
        
        predictions = []
        confidences = []
        
        for text in texts:
            encoded = self.tokenizer.encode_plus(
                text,
                add_special_tokens=True,
                max_length=128,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            
            input_ids = encoded['input_ids'].to(self.device)
            attention_mask = encoded['attention_mask'].to(self.device)
            
            with torch.no_grad():
                logits = self.model(input_ids, attention_mask)
                probs = torch.softmax(logits, dim=1)
                
                pred = probs.argmax(dim=1).item()
                confidence = probs[0, pred].item()
                
                predictions.append(pred)
                confidences.append(confidence)
        
        return predictions, confidences

# Example usage
if __name__ == '__main__':
    # Sample data (in practice, use larger dataset)
    train_texts = [
        "I love this movie!",
        "This is terrible",
        "Amazing film, highly recommend",
        "Worst movie ever",
        "Beautiful cinematography",
        "Boring and predictable"
    ]
    train_labels = [1, 0, 1, 0, 1, 0]
    
    val_texts = [
        "Great acting!",
        "Not good",
        "Fantastic story",
        "Awful dialogue"
    ]
    val_labels = [1, 0, 1, 0]
    
    # Initialize pipeline
    pipeline = BertFineTuningPipeline()
    
    # Option 1: Direct fine-tuning with defaults
    print("Training BERT with default hyperparameters...")
    model, history = pipeline.fit(
        train_texts, train_labels,
        val_texts, val_labels,
        epochs=3,
        batch_size=2,  # Small for demo
        learning_rate=2e-5
    )
    
    # Option 2: Hyperparameter search (commented out, slow)
    # results = pipeline.hyperparameter_search(
    #     train_texts, train_labels,
    #     val_texts, val_labels
    # )
    
    # Make predictions
    test_texts = [
        "This movie is amazing!",
        "I hated every second of it"
    ]
    
    predictions, confidences = pipeline.predict(test_texts)
    
    print("\nPredictions:")
    for text, pred, conf in zip(test_texts, predictions, confidences):
        label = "Positive" if pred == 1 else "Negative"
        print(f"Text: {text}")
        print(f"Prediction: {label} (confidence: {conf:.4f})\n")
```

This implementation demonstrates:
- Complete fine-tuning pipeline
- Proper data preparation (tokenization, padding)
- Training with learning rate schedules
- Hyperparameter tuning
- Early stopping
- Evaluation metrics
- Prediction on new text
"

---

## ✅ Best Practices

1. **Fine-tuning hyperparameters:**
   - Learning rate: 2e-5 to 5e-5 (small!)
   - Batch size: 16-32
   - Epochs: 2-4
   - Warmup: 10% of training steps

2. **Data handling:**
   - Tokenize with truncation (max_length=128-512)
   - Padding to same length (enables batching)
   - Attention mask for padding tokens
   - Stratified split (maintain class balance)

3. **Training stability:**
   - Gradient clipping (max norm = 1.0)
   - Weight decay (L2 regularization)
   - Learning rate scheduler (linear warmup + decay)
   - Early stopping (monitor validation)

4. **Architecture choices:**
   - Use [CLS] for classification
   - Use all tokens for token classification
   - Dropout 0.1 on input to classifier
   - Linear layer (no activation before softmax)

5. **Evaluation:**
   - Use appropriate metrics (F1 for imbalanced data)
   - Cross-validation for small datasets
   - Test on held-out set
   - Report confidence intervals

---

## ✨ Key Takeaways

1. **BERT** = Bidirectional pre-training with masked language modeling
2. **Bidirectionality** = Full context access (advantage over GPT-1/2)
3. **MLM** = Predict masked tokens from context (self-supervised)
4. **NSP** = Next sentence prediction (less important than thought)
5. **RoBERTa** = Better pre-training (longer, dynamic masking)
6. **ALBERT** = Parameter sharing for efficiency
7. **ELECTRA** = Discriminative objective (better than MLM)
8. **DeBERTa** = Disentangled attention (architectural improvement)
9. **Fine-tuning** = Transfer learning with small learning rates
10. **Trade-offs** = BERT for understanding, GPT for generation

---

[← Back to Transformers](./README.md)
