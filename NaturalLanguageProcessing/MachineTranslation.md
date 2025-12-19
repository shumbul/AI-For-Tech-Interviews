# Machine Translation

## 📚 Overview

**Machine Translation (MT)** = Automatically translating text from one language to another.

**Goal:** Learn mapping from source language → target language

```
Input (English):  "The cat sat on the mat"
Output (French):  "Le chat s'est assis sur le tapis"

Input (Chinese):  "你好世界"
Output (English): "Hello world"

Input (German):   "Ich liebe dich"
Output (English): "I love you"
```

### Why Machine Translation is Hard

```
Lexical ambiguity (word has multiple meanings):
English: "bank"
├─ River bank (geographical)
└─ Financial bank (institution)

French:  "banque" (only financial)
         "rive" (river)

Translation depends on context!

Structural differences (word order varies):
English: Subject-Verb-Object
"The cat eats fish"

German: Subject-Object-Verb
"Die Katze frisst Fisch"
(literally: "The cat fish eats")

Japanese: Object-Subject-Verb
"猫が魚を食べます"
(literally: "Cat fish eats")

Idioms and expressions:
English: "It's raining cats and dogs"
Spanish: "Llueve a cántaros"
(literally: "It rains pitchers")

Not word-for-word translation!

Context and discourse:
Pronoun resolution: "He went to the store. He bought milk."
Which "he" in second sentence?

Requires understanding entire context
```

### Evaluation Challenges

```
Multiple valid translations:
Input: "Hello"
Valid outputs:
- French: "Bonjour", "Salut", "Ça va?"
- Spanish: "Hola", "Buenos días", "¿Qué tal?"

Which is "correct"?
All are valid!

Human evaluation needed
Requires reference translations
Automatic metrics imperfect
```

---

## 📊 Statistical Machine Translation (SMT)

**Traditional approach: Count-based probability.**

### Word-Based Translation

Simplest approach: Direct word-to-word translation

```
Build bilingual phrase table from parallel data:

English        →    Spanish
cat            →    gato
house          →    casa
loves           →    ama
the            →    el, la, los, las

Translation:
Input: "The cat loves the house"
Output: "el gato ama el casa"
(grammatically wrong!)

Problems:
✗ Word order wrong (Spanish adjectives after nouns)
✗ Articles wrong (el vs la vs los vs las)
✗ Grammar ignored
✗ No context

Accuracy: ~30%
```

### Phrase-Based SMT

Use phrases instead of words:

```
Bilingual phrase table:
Source phrase          →    Target phrase
"the cat"             →    "le chat"
"sat on"              →    "s'est assis sur"
"the mat"             →    "le tapis"

Translation (with phrase alignment):
Input: "The cat sat on the mat"
            |      |        |      |
Phrases: [the cat] [sat on] [the mat]
         ↓        ↓         ↓
Output: [le chat] [s'est assis sur] [le tapis]
Result: "Le chat s'est assis sur le tapis"

Much better!

How to build phrase table:
1. Word alignment: Find which English words correspond to which French words
   "The cat" ← word alignment → "Le chat"

2. Extract phrases (arbitrary n-grams)
   Extract all consecutive phrases from aligned sentence pairs

3. Estimate translation probability:
   P(target | source) = count(source, target) / count(source)

Issues:
- Phrase order: Sometimes source order ≠ target order
  Solution: Reordering models
  
- Long-range dependencies: Pronouns, discourse
  Hard to capture with phrases

- Unknown phrases: OOV words
```

### Language Model + Translation Model

Combine two models:

```
Two models:
1. Translation model P(target | source)
   - How well does target phrase translate source phrase?

2. Language model P(target)
   - How likely is target phrase in target language?
   - Uses n-gram probabilities from target language corpus

Decoding:
Find translation maximizing:
P(target | source) × P(target)

Example:
Source: "book the hotel"
Possible translations:
1. "book the hotel" → P(target|source)=0.7, P(target)=0.8
   → Score: 0.7 × 0.8 = 0.56

2. "reserve the hotel" → P(target|source)=0.5, P(target)=0.9
   → Score: 0.5 × 0.9 = 0.45

Choose translation 1 (higher combined score)

Implementation:
- Decoding: Beam search (explore top-N hypotheses)
- Pruning: Remove low-probability hypotheses
- Efficiency: Structured search (not all possible combinations)
```

### Challenges with SMT

```
Data sparsity: Need parallel corpora
├─ Common language pairs: Billions of words available
├─ Rare pairs: Maybe thousands (not enough)
└─ Domain-specific: Limited data

Long-range dependencies: Hard to capture
├─ Pronouns: "The cat sat. It meowed"
├─ Discourse: Multi-sentence understanding
└─ Grammar: Word order rules

Fixed phrases: Can't generalize
├─ Learn: "I like cats"
├─ Can't translate: "I like dogs" (new phrase)
└─ Generalization: Limited

Performance:
BLEU score: ~25-30 (on well-resourced pairs like en-fr)

Modern translation systems still use some SMT ideas
(but mostly replaced by neural now)
```

---

## 🧠 Neural Machine Translation (NMT)

**End-to-end deep learning approach.**

### Sequence-to-Sequence (Seq2Seq)

**Architecture: Encoder-Decoder with Encoder-Decoder**

```
Input sequence:  "The cat sat"
                   │   │   │
                Embedding layer
                   │   │   │
                LSTM → → →   (encodes meaning)
                   │
                Final hidden state (context vector)
                   │
                LSTM ← ← ← ← (decodes meaning)
                   │   │    │
               "Le" "chat" "s'est"
                output output  output
                  │     │       │
             Softmax (probability over vocabulary)
             P(word | context)

Encoder:
- Processes source sentence
- Produces context vector (compressed representation)
- Contains "meaning" of source

Decoder:
- Takes context vector
- Generates target sentence word-by-word
- P(target_i | target_1...target_{i-1}, context)
```

**Training vs Inference:**

```
Training (teacher forcing):
At each step, feed correct previous word to decoder

Decoder step 1:
Input: context vector + <START> token
Output: "Le" (with probability 0.8)

Decoder step 2:
Input: context vector + embedding["Le"]  (CORRECT, even if model predicted wrong)
Output: "chat" (with probability 0.7)

Result: Model learns correct next word given correct context

Inference (greedy decoding):
At each step, use model's prediction as next input

Decoder step 1:
Input: context vector + <START>
Output: "Le" (greedy: pick highest probability)

Decoder step 2:
Input: context vector + embedding["Le"]  (model's output)
Output: "chat"

Problem: Exposure bias
- Training: Always correct previous words
- Testing: Use model's (possibly wrong) predictions
- Model struggles on errors during training

Solution: Scheduled sampling
- During training, sometimes use model's output instead of correct word
- Gradually increase probability of using model's output
- Prepares for inference time error
```

**Vanilla Seq2Seq Problems:**

```
Bottleneck: Context vector must contain all information
- Long sentences: Information loss
- Example: "The quick brown fox jumps over the lazy dog" → [256-dim vector]
- Much information compressed into fixed size

Solution: Attention mechanism!
```

### Attention Mechanism

**Key idea:** Decoder attends to relevant parts of source.**

```
Problem without attention:
Source: "The quick brown fox jumps over the lazy dog"
Decoder generates: "Le rapide brun..."

When generating "rapide" (quick):
- Context vector alone: Does it remember "quick"?
- Maybe, but information diluted

Solution with attention:
```

**Attention computation:**

```
For each decoder step:
1. Compute attention scores to all source words
2. Softmax to get attention weights
3. Weighted sum of source encoder states

Example: Translating "The quick brown fox jumps over the lazy dog"

When generating target word "rapide":

Attention scores:
"The": score = 0.1
"quick": score = 0.8  (high! relevant)
"brown": score = 0.05
"fox": score = 0.03
"jumps": score = 0.01
"over": score = 0.01
"the": score = 0.0
"lazy": score = 0.0
"dog": score = 0.0

Attention weights (after softmax):
"The": 0.08
"quick": 0.65  (most attention!)
"brown": 0.15
... (others: ~0.02 or less)

Context vector for this step:
= 0.08 × h_the + 0.65 × h_quick + 0.15 × h_brown + ...
≈ mostly h_quick (encoder state for "quick")
+ small amount from "brown"
+ tiny amount from others

Result: Decoder knows "quick" is relevant!
Generates "rapide" with higher confidence
```

**Implementation:**

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
    
    def forward(self, decoder_state, encoder_states):
        """
        decoder_state: (batch, hidden_dim)
        encoder_states: (batch, seq_len, hidden_dim)
        """
        # Compute attention scores
        Q = self.query(decoder_state).unsqueeze(1)  # (batch, 1, hidden_dim)
        K = self.key(encoder_states)                 # (batch, seq_len, hidden_dim)
        V = self.value(encoder_states)               # (batch, seq_len, hidden_dim)
        
        # Scaled dot-product attention
        scores = torch.bmm(Q, K.transpose(1, 2))     # (batch, 1, seq_len)
        scores = scores / (K.size(-1) ** 0.5)        # Scale by sqrt(hidden_dim)
        
        # Softmax to get attention weights
        weights = F.softmax(scores, dim=-1)          # (batch, 1, seq_len)
        
        # Weighted sum of values
        context = torch.bmm(weights, V)              # (batch, 1, hidden_dim)
        context = context.squeeze(1)                 # (batch, hidden_dim)
        
        return context, weights

class AttentionSeq2Seq(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        # Encoder
        self.encoder_lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        
        # Decoder
        self.decoder_lstm = nn.LSTM(embedding_dim + hidden_dim, hidden_dim, batch_first=True)
        
        # Attention
        self.attention = Attention(hidden_dim)
        
        # Output
        self.fc = nn.Linear(hidden_dim, vocab_size)
    
    def encode(self, source_ids):
        """Encode source sentence"""
        embedded = self.embedding(source_ids)
        encoder_out, (h, c) = self.encoder_lstm(embedded)
        return encoder_out, h, c
    
    def decode_step(self, target_id, decoder_state, encoder_states):
        """Decode one step"""
        # Embedding
        embedded = self.embedding(target_id).unsqueeze(1)  # (batch, 1, embedding_dim)
        
        # Attention
        context, weights = self.attention(decoder_state, encoder_states)
        
        # Concatenate embedded target and context
        decoder_input = torch.cat([embedded, context.unsqueeze(1)], dim=-1)
        
        # LSTM step
        output, (h, c) = self.decoder_lstm(decoder_input, (decoder_state.unsqueeze(0), torch.zeros_like(decoder_state).unsqueeze(0)))
        
        # Output logits
        logits = self.fc(output.squeeze(1))  # (batch, vocab_size)
        
        return logits, h.squeeze(0), weights
    
    def forward(self, source_ids, target_ids):
        """Forward pass during training"""
        # Encode
        encoder_states, h, c = self.encode(source_ids)
        
        decoder_state = h
        outputs = []
        
        # Decode
        for t in range(target_ids.size(1) - 1):
            logits, decoder_state, _ = self.decode_step(target_ids[:, t], decoder_state, encoder_states)
            outputs.append(logits)
        
        return torch.stack(outputs, dim=1)
    
    def translate(self, source_ids, max_length=50):
        """Inference (greedy decoding)"""
        encoder_states, h, c = self.encode(source_ids)
        decoder_state = h
        
        translations = []
        current_id = torch.tensor([[1]])  # <START> token
        
        for _ in range(max_length):
            logits, decoder_state, _ = self.decode_step(current_id, decoder_state, encoder_states)
            
            # Greedy: pick highest probability
            next_id = torch.argmax(logits, dim=1)
            
            if next_id.item() == 2:  # <END> token
                break
            
            translations.append(next_id.item())
            current_id = next_id.unsqueeze(1)
        
        return translations
```

---

## 🏗️ Transformer-Based Translation

**Modern approach: Better parallelization, long-range dependencies**

```
Problem with RNN/LSTM:
- Sequential processing (can't parallelize)
- "Attention is all you need" (Vaswani et al., 2017)

Solution: Transformer
- Self-attention (parallel)
- Multi-head attention (multiple representation subspaces)
- Positional encoding (maintain word order)

Architecture:
Encoder (N stacked layers):
├─ Multi-head self-attention
├─ Feed-forward network
└─ Layer normalization + residual connections
  (repeated N=6 times)

Decoder (N stacked layers):
├─ Multi-head self-attention (attend to previous target words)
├─ Multi-head cross-attention (attend to source)
├─ Feed-forward network
└─ Layer normalization + residual connections
  (repeated N=6 times)
```

**Multi-head Attention:**

```
Instead of single attention, use multiple "heads"

Single head:
Source: "The cat sat"
        └─ Attention over "The", "cat", "sat"

Multiple heads (8):
Head 1: Subject attention
       Focus on "The" and "cat"

Head 2: Verb attention
       Focus on "sat"

Head 3: Temporal attention
       Focus on tense markers

Head 4-8: Other linguistic aspects

Concatenate all heads → richer representation

Example:
When decoding, different heads attend to different aspects
- One head attends to subjects (for agreement)
- One head attends to verbs (for tense)
- One head attends to adjectives (for adjective-noun agreement)

Result: Better understanding of relationships
```

**Implementation:**

```python
from transformers import AutoTokenizer, AutoModel, AutoModelForSeq2SeqLM

# Pre-trained translation model
model = AutoModelForSeq2SeqLM.from_pretrained('t5-base')
tokenizer = AutoTokenizer.from_pretrained('t5-base')

# Input
source_text = "translate English to French: The cat sat on the mat"
source_ids = tokenizer.encode(source_text, return_tensors='pt')

# Generate translation
output_ids = model.generate(source_ids, max_length=50)

# Decode
translation = tokenizer.decode(output_ids[0], skip_special_tokens=True)
# Output: "Le chat s'est assis sur le tapis"

# Pre-trained models available for many language pairs
# - Google Translate
# - Facebook M2M-100
# - Helsinki NLP (many pairs)
```

---

## 📊 Evaluation Metrics

### BLEU Score

**Bilingual Evaluation Understudy**

```
Idea: Compare machine translation output to reference translation

n-gram precision:
How many n-grams in output also appear in reference?

Example:
Reference: "The cat sat on the mat"
Output: "The cat sat on a mat"

Unigram (1-gram) matches:
Reference unigrams: {The, cat, sat, on, the, mat}
Output unigrams: {The, cat, sat, on, a, mat}
Matches: {The, cat, sat, on, mat} = 5/6
Precision: 5/6 = 0.833

Bigram (2-gram) matches:
Reference: {The cat, cat sat, sat on, on the, the mat}
Output: {The cat, cat sat, sat on, on a, a mat}
Matches: {The cat, cat sat, sat on} = 3/5
Precision: 3/5 = 0.6

BLEU combines n-gram precisions:
BLEU = exp(Σ log(p_n)) / length_penalty
where p_n = n-gram precision

BLEU score: 0-100
- 0-10: Terrible
- 10-25: Poor
- 25-50: Acceptable
- 50-75: Good
- 75+: Excellent (near human)

Problems with BLEU:
✗ Many valid translations (only compares to 1-4 references)
✗ Doesn't penalize paraphrases (same meaning, different words)
✗ Doesn't reward semantics (grammatical correctness)
✗ Low scores for fluent but different translations

Example:
Reference: "Good morning"
Output 1: "Good morning" → BLEU = 100
Output 2: "Good day" → BLEU = 50 (only unigram "Good" matches)
  (Both mean similar thing!)
```

### Other Metrics

```
METEOR (Metric for Evaluation of Translation with Explicit ORdering):
- Considers synonyms
- Handles reordering
- Better than BLEU

TER (Translation Edit Rate):
- Minimum edits (insertions, deletions, substitutions) needed to match reference
- Lower is better
- Similar to edit distance

CIDEr, ROUGE, etc.:
- Different for different tasks
- Image captioning, summarization, etc.

Human evaluation:
- Most accurate
- Expensive (slow, requires linguists)
- Preferred for final evaluation
```

---

## 💡 Interview Questions

### Conceptual Questions

**1. What are the main challenges in machine translation?**

*Good Answer:*
"Machine translation has multiple fundamental challenges:

**Lexical Ambiguity:**
Single word has multiple meanings depending on context

Example:
Word: 'bank'
Context 1: 'I went to the bank to deposit money'
         → Spanish: 'banco' (financial)

Context 2: 'I walked along the river bank'
         → Spanish: 'orilla' (geographical)

Translation system must:
- Understand context
- Know which meaning is correct
- Have correct translation for that meaning

Modern solution:
- Contextual embeddings (BERT)
- Transformer attention selects context
- Pre-training teaches meanings

**Structural Differences:**
Languages have different word orders

Subject-Verb-Object (SVO):
English: 'The cat eats fish'
Mandarin: '猫吃鱼' (cat eat fish)

Subject-Object-Verb (SOV):
German: 'Die Katze frisst Fisch'
         (The cat fish eats)
Japanese: '猫が魚を食べます'
         (cat-nom fish-acc eat)

Verb-Initial (VSO):
Irish: 'Ithann an cat iasc'
       (eats the cat fish)

Reordering required during translation
Not just word-for-word

Challenge: System must learn word order of target language
- Phrase-based MT: Uses reordering models
- NMT: Transformer attention learns reordering naturally

**Idioms and Expressions:**
Cannot translate word-for-word

English idiom: 'It's raining cats and dogs'
Meaning: Heavy rainfall
Spanish: 'Llueve a cántaros' (literally: rains pitchers)
French: 'Il pleut des cordes' (literally: rains ropes)

Japanese: '土砂降り' (dosha-buri) (literally: mudslide falling)

Requires:
- Understanding idioms in source language
- Knowledge of equivalent idioms in target
- Large bilingual corpus to learn idiom pairs

Modern: Pre-trained multilingual models learn expressions

**Morphology and Grammar:**
Languages have different grammatical rules

Gender agreement:
Spanish: 'el libro rojo' (masc)
        'la casa roja' (fem)

English: 'the red book' / 'the red house' (no gender!)

Tense and aspect:
English: 'I go' vs 'I went' vs 'I will go'
Aspect: perfective, imperfective, habitual

Russian: Perfective (action completed) vs Imperfective (ongoing)
Not distinguished in English

Challenge:
- Source language may not express concept in target
- Must learn to generate/infer missing information

Example:
English: 'I like apples'
Chinese: '我喜欢苹果' (wo xi huan ping guo)
Literal: 'I like apples' (no issue)

But pronoun forms:
English: 'he', 'she', 'it'
Chinese: '他' (tā) = all three!

Context must disambiguate

**Context and Discourse:**
Sentence-by-sentence translation loses context

Pronoun resolution:
'The woman called her mother.'
Who does 'her' refer to?

Different interpretations in different cultures
Languages handle this differently

Multi-sentence context needed
Current: Mostly sentence-level
Better: Document-level translation (not yet standard)

**Long-range Dependencies:**
Information far apart in sentence

Example:
'The book that I bought yesterday, which was on sale at the store near my house, 
 was the one that the teacher recommended.'

Who recommended? Book
What was recommended? The book that... (long distance!)

Challenge for RNNs:
- Information compressed into hidden state
- Degrades over long sequences

Solution: Attention mechanism
- Directly look at relevant words
- No compression needed

**Solution Approaches:**

1. Large parallel corpora
   - More training data = better understanding
   - Google: Billions of sentence pairs
   - Smaller language pairs: Scarce

2. Pre-trained models
   - BERT, mBERT: Learn language structure
   - Then fine-tune on translation
   - Transfer learning helps

3. Multilingual models
   - Train on many language pairs simultaneously
   - Learn language-agnostic representations
   - Google M2M-100: 100 language pairs

4. Back-translation
   - Translate target → source → target
   - Use synthetic data for training
   - Improves robustness

5. Data augmentation
   - Paraphrasing in source language
   - Word substitution
   - Increases effective training data

6. Multimodal translation
   - Use images with captions
   - Visual context helps
   - Especially for ambiguous words

**Unsolved Problems:**

- Rare language pairs: <1000 parallel sentences
- Domain shift: Model trained on news, fails on medical
- Hallucination: Generates fluent but wrong content
- Fairness: Biased translations for gender, culture
- Named entities: Proper nouns often mis-translated
- Numerical reasoning: Bad at numbers and calculations

**Recommendation:**

For most cases:
- Use pre-trained models (Google Translate, DeepL)
- Fine-tune on domain-specific data
- For critical content: Human review

For research:
- Multilingual pre-training
- Back-translation augmentation
- Document-level context
- Better evaluation metrics
"

**2. Compare Statistical MT (SMT) vs Neural MT (NMT).**

*Good Answer:*
"These represent two different paradigms:

**Statistical Machine Translation (SMT):**

Approach:
1. Build components:
   - Word alignment
   - Phrase translation table
   - Language model
   - Reordering model

2. Learn probabilities:
   - P(target | source) from phrase table
   - P(target) from language model
   - Probabilities of reorderings

3. Decode (search):
   - Find best translation maximizing score
   - Beam search over hypotheses

Pipeline:
```
Sentence pair: 'I like apples' ↔ 'J'aime les pommes'
        ↓
Word alignment: I→J'aime, like→aime, apples→pommes
        ↓
Extract phrases:
- 'I like' → 'J'aime'
- 'like apples' → 'aime les pommes'
- 'I like apples' → 'J'aime les pommes'
        ↓
Store in phrase table with:
- P(target | source)
- P(source | target)
        ↓
Combine with language model P(target)
Decode: Find best combination
```

Pros:
✓ Interpretable: Can inspect phrase table
✓ Fast training: Simple probability estimation
✓ Works with less data: Thousands of pairs sufficient
✓ Modular: Replace components independently
✓ Controllable: Add domain-specific phrases

Cons:
✗ Limited context: Phrases capture local patterns
✗ Long-distance: Pronouns, discourse hard
✗ Fragile: Small errors cascade
✗ Grammar: No explicit grammatical modeling
✗ Generalization: New phrases = OOV

BLEU score: 25-35 (well-resourced pairs like en-fr)

**Neural Machine Translation (NMT):**

Approach:
1. Train single neural network end-to-end:
   - Source → Encoder → Context vector
   - Context vector → Decoder → Target

2. Learn from data:
   - Encoder learns source representations
   - Decoder learns target generation
   - Attention learns alignment

3. Inference:
   - Feed source to encoder once
   - Decode word-by-word using decoder

Architecture:
```
Source: 'I like apples'
   ↓ Embedding
   ↓ LSTM encode (forward pass)
   ↓ LSTM encode (backward pass)
   ↓ Concatenate forward+backward
   ↓ Context vector (compressed meaning)
   ↓ LSTM decode (generates target)
   ↓ Softmax over vocabulary
   ↓ 'J' (first word)
   ↓ Feed back, repeat...
   ↓ Target: 'J'aime les pommes'
```

Pros:
✓ End-to-end learning: Optimize directly for translation
✓ Context capture: LSTM maintains long-range dependencies
✓ Attention: Directly attend to relevant source words
✓ Generalization: Embed words, generalizes to new words
✓ Simple pipeline: One model, not many components
✓ Fluency: Language model built-in (decoder)
✓ Parallelization: Encoder processes all source words simultaneously

Cons:
✗ Data hungry: Needs millions of parallel sentences
✗ Slow training: Requires GPUs, hours to days
✗ Black box: Hard to debug
✗ OOV: Unknown words still problematic (solved with BPE)
✗ Inference speed: Slower than SMT (sequential decoding)
✗ Hallucination: Generates fluent but wrong outputs

BLEU score: 35-50+ (well-resourced pairs)

**Comparison Table:**

| Aspect | SMT | NMT |
|--------|-----|-----|
| **Training data** | Moderate (100k+) | Large (1M+) |
| **Training time** | Hours | Days |
| **Interpretability** | Easy (inspect table) | Hard (black box) |
| **Long-range deps** | ✗ Poor | ✓ Good |
| **Generalization** | ✗ Limited | ✓ Good |
| **Fluency** | ✗ Choppy | ✓ Fluent |
| **Inference speed** | ✓ Fast | ✗ Slow |
| **GPU needed** | No | Yes |
| **BLEU score** | 25-35 | 35-50+ |
| **Deployment** | Easy | Medium |
| **State-of-art** | 2005-2015 | 2016+ |

**Transformers (Modern):**

Latest advancement (2017+)
Uses Transformer instead of LSTM

Improvements:
✓ Parallel training (LSTM sequential, slow)
✓ Better context (self-attention more flexible than LSTM)
✓ Pre-training: BERT, mBERT pre-trained knowledge
✓ Transfer learning: Fine-tune on small data

Example models:
- mBERT: Multilingual (100+ languages)
- XLM-R: 100+ languages, better multilingual
- mT5: Multilingual T5
- DeepL: Commercial (very good)

BLEU: 40-60+ (beats all previous)

**Practical Timeline:**

2005-2010: SMT dominant
- Phrase-based MT
- BLEU 20-30

2010-2015: SMT still dominant
- Larger phrase tables
- Better reordering
- Better language models
- BLEU 25-35

2016-2017: NMT transition
- NMT shows promise
- SMT still competitive for some pairs
- Hybrid systems (SMT + NMT)

2017+: Transformer era
- BERT, GPT pre-training
- Multilingual models
- Surpasses SMT completely
- BLEU 40-60+

**When to use each:**

SMT:
- Legacy systems
- Interpretability critical
- Very limited data (< 10k parallel)
- Production with old infrastructure

NMT (LSTM-based):
- 2015-2017 standard
- Decent data (100k+)
- Works on GPU
- Reasonable inference speed

NMT (Transformer-based):
- Modern standard (2017+)
- Pre-trained models available
- Large data not always needed (pre-training helps)
- Best performance
- All major providers (Google, Facebook, Microsoft)

**Recommendation:**

For new projects:
- Use pre-trained Transformer (mT5, mBERT)
- Fine-tune on your data
- Don't build SMT or LSTM from scratch
- Just use this (faster, better)

For understanding:
- Learn SMT to understand word alignment
- Learn NMT (LSTM) to understand sequence models
- Learn Transformers for modern systems
"

### Implementation Questions

**3. Implement a sequence-to-sequence model with attention.**

*Good Answer:*
```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

class Encoder(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers, batch_first=True, dropout=0.3)
    
    def forward(self, source_ids):
        """
        source_ids: (batch, seq_len)
        Returns:
            outputs: (batch, seq_len, hidden_dim) - all encoder states
            h, c: hidden and cell states for decoder init
        """
        embedded = self.embedding(source_ids)  # (batch, seq_len, embedding_dim)
        outputs, (h, c) = self.lstm(embedded)  # (batch, seq_len, hidden_dim)
        return outputs, h, c

class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim * 2, 1)
    
    def forward(self, decoder_state, encoder_outputs):
        """
        decoder_state: (batch, hidden_dim)
        encoder_outputs: (batch, seq_len, hidden_dim)
        Returns:
            context: (batch, hidden_dim)
            weights: (batch, seq_len)
        """
        # Concatenate decoder state with each encoder output
        batch_size, seq_len, hidden_dim = encoder_outputs.size()
        
        # Repeat decoder state for each source position
        decoder_expanded = decoder_state.unsqueeze(1).expand(-1, seq_len, -1)  # (batch, seq_len, hidden_dim)
        
        # Concatenate
        combined = torch.cat([decoder_expanded, encoder_outputs], dim=2)  # (batch, seq_len, hidden_dim*2)
        
        # Compute scores
        scores = self.attn(combined).squeeze(2)  # (batch, seq_len)
        
        # Softmax
        weights = torch.softmax(scores, dim=1)  # (batch, seq_len)
        
        # Weighted sum
        context = torch.bmm(weights.unsqueeze(1), encoder_outputs)  # (batch, 1, hidden_dim)
        context = context.squeeze(1)  # (batch, hidden_dim)
        
        return context, weights

class Decoder(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        # LSTM takes embedded word + attention context
        self.lstm = nn.LSTM(embedding_dim + hidden_dim, hidden_dim, num_layers, batch_first=True, dropout=0.3)
        
        self.attention = Attention(hidden_dim)
        
        # Output projection
        self.fc = nn.Linear(hidden_dim, vocab_size)
    
    def forward_step(self, target_id, hidden, cell, encoder_outputs):
        """Single decoder step"""
        embedded = self.embedding(target_id).unsqueeze(1)  # (batch, 1, embedding_dim)
        
        # Attention
        context, attn_weights = self.attention(hidden[-1], encoder_outputs)  # (batch, hidden_dim)
        context = context.unsqueeze(1)  # (batch, 1, hidden_dim)
        
        # Concatenate with embedded target
        lstm_input = torch.cat([embedded, context], dim=2)  # (batch, 1, embedding_dim+hidden_dim)
        
        # LSTM
        output, (hidden, cell) = self.lstm(lstm_input, (hidden, cell))  # (batch, 1, hidden_dim)
        
        # Output logits
        logits = self.fc(output.squeeze(1))  # (batch, vocab_size)
        
        return logits, hidden, cell, attn_weights

class Seq2Seq(nn.Module):
    def __init__(self, source_vocab_size, target_vocab_size, embedding_dim, hidden_dim, num_layers=2):
        super().__init__()
        self.encoder = Encoder(source_vocab_size, embedding_dim, hidden_dim, num_layers)
        self.decoder = Decoder(target_vocab_size, embedding_dim, hidden_dim, num_layers)
    
    def forward(self, source_ids, target_ids):
        """
        Training forward pass (teacher forcing)
        """
        batch_size = source_ids.size(0)
        target_len = target_ids.size(1)
        target_vocab_size = self.decoder.fc.out_features
        
        # Encode
        encoder_outputs, h, c = self.encoder(source_ids)  # (batch, seq_len, hidden_dim)
        
        # Decode
        outputs = []
        for t in range(target_len - 1):
            logits, h, c, _ = self.decoder.forward_step(target_ids[:, t], h, c, encoder_outputs)
            outputs.append(logits)
        
        # Stack outputs: (batch, target_len, vocab_size)
        return torch.stack(outputs, dim=1)
    
    def translate(self, source_ids, max_length=50, start_token_id=1, end_token_id=2):
        """
        Inference (greedy decoding)
        """
        batch_size = source_ids.size(0)
        device = source_ids.device
        
        # Encode
        encoder_outputs, h, c = self.encoder(source_ids)
        
        # Start with <START> token
        current_id = torch.full((batch_size, 1), start_token_id, dtype=torch.long, device=device)
        
        translations = []
        attention_weights_list = []
        
        for _ in range(max_length):
            # Decode step
            logits, h, c, attn_weights = self.decoder.forward_step(
                current_id.squeeze(1), h, c, encoder_outputs
            )
            
            # Greedy: pick highest probability
            next_id = torch.argmax(logits, dim=1, keepdim=True)  # (batch, 1)
            
            # Check for <END> token
            if (next_id == end_token_id).all():
                break
            
            translations.append(next_id)
            attention_weights_list.append(attn_weights)
            
            current_id = next_id
        
        # Concatenate predictions
        if translations:
            translations = torch.cat(translations, dim=1)  # (batch, gen_len)
        else:
            translations = torch.zeros(batch_size, 1, dtype=torch.long, device=device)
        
        return translations, attention_weights_list

# Training
source_vocab_size = 5000
target_vocab_size = 5000
embedding_dim = 100
hidden_dim = 256
num_layers = 2

model = Seq2Seq(source_vocab_size, target_vocab_size, embedding_dim, hidden_dim, num_layers)
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

# Training loop
for epoch in range(10):
    model.train()
    total_loss = 0
    
    for source_ids, target_ids in train_loader:
        source_ids = source_ids.to(device)
        target_ids = target_ids.to(device)
        
        # Forward
        logits = model(source_ids, target_ids)  # (batch, target_len, vocab_size)
        
        # Reshape for loss
        logits = logits.view(-1, target_vocab_size)
        targets = target_ids[:, 1:].contiguous().view(-1)  # Shift by 1
        
        # Loss
        loss = criterion(logits, targets)
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
    
    print(f"Epoch {epoch+1}, Loss: {total_loss / len(train_loader):.4f}")

# Inference
model.eval()
with torch.no_grad():
    source_ids = torch.tensor([[...]], device=device)  # Source sentence
    translations, attn_weights = model.translate(source_ids, max_length=50)
    # translations: (batch, translation_length)
    # Can visualize attention weights to see what model attends to
```

---

## ✅ Best Practices

1. **Data preparation:**
   - Parallel corpora (large and clean)
   - Consistent tokenization
   - Handle special tokens (punctuation, abbreviations)
   - Remove misaligned sentences

2. **Model architecture:**
   - Use pre-trained models (transfer learning)
   - BERT/mBERT for initialization
   - Transformers over RNNs (better performance, faster)
   - Attention essential (focus on relevant parts)

3. **Training:**
   - Large batch sizes (if GPU memory allows)
   - Learning rate scheduling (warmup + decay)
   - Gradient accumulation for larger effective batch
   - Early stopping on validation BLEU

4. **Decoding:**
   - Beam search (better than greedy)
   - Length penalty (prevents too-short outputs)
   - Coverage penalty (prevents repetition)
   - Constrained decoding (respect rules)

5. **Evaluation:**
   - Multiple reference translations
   - Human evaluation (final arbiter)
   - BLEU + METEOR + TER for complementary views
   - Domain-specific metrics

6. **Deployment:**
   - Quantization for speed
   - Batch prediction
   - Caching for repeated inputs
   - Fallback to dictionary for OOV

7. **Maintenance:**
   - Monitor quality over time
   - Collect user feedback
   - Retrain periodically
   - A/B test improvements

---

## ✨ Key Takeaways

1. **Machine Translation** = Automatic text translation between languages

2. **SMT** = Statistical, modular, interpretable but limited

3. **NMT** = Neural end-to-end, better performance, requires more data

4. **Attention** = Key breakthrough, attend to relevant parts

5. **Transformers** = Modern standard, parallel, pre-trained

6. **Multi-head attention** = Multiple linguistic representations

7. **Beam search** = Better decoding than greedy

8. **BLEU score** = Standard evaluation metric (imperfect)

9. **Transfer learning** = Pre-trained models huge help

10. **Back-translation** = Synthetic data improves robustness

11. **Multilingual models** = Translate between many language pairs

12. **Human evaluation** = Essential for quality assessment

---

[← Back to NLP](./README.md)
