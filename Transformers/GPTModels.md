# GPT Models: From GPT-1 to GPT-4 and Beyond

## 📚 Overview

Generative Pre-trained Transformers (GPT) represent a paradigm shift in natural language processing, moving from task-specific supervised learning to large-scale unsupervised pre-training followed by task-adaptive fine-tuning. Unlike BERT's bidirectional approach, GPT models use unidirectional (causal) attention, allowing them to generate text token-by-token in an autoregressive manner. This fundamental architectural choice, combined with unprecedented scale, has enabled GPT models to demonstrate remarkable capabilities in in-context learning, few-shot adaptation, and emergent reasoning abilities.

### Key Evolution Stages

```
GPT-1 (2018)          GPT-2 (2019)          GPT-3 (2020)          GPT-4 (2023)
  117M params            1.5B params          175B params           ?B params
     ↓                      ↓                      ↓                      ↓
Supervised Finetune   In-Context Learning   Few-Shot Learning    Multimodal
Pre-training Task     + Zero-Shot          + Zero-Shot + CoT     + Reasoning
                      Multitask                                    
```

## 🎯 Core Differences: GPT vs BERT

| Aspect | GPT | BERT |
|--------|-----|------|
| **Attention Mechanism** | Unidirectional (Causal) | Bidirectional |
| **Pre-training Objective** | Causal Language Modeling (CLM) | Masked Language Modeling (MLM) + NSP |
| **Task Approach** | Fine-tuning + In-context Learning | Fine-tuning Required |
| **Generation Capability** | Native (Autoregressive) | Requires decoder adaptation |
| **Text Understanding** | Left-to-right context only | Full context access |
| **Primary Use Case** | Text Generation, Few-shot | Classification, Understanding |
| **Fine-tuning Need** | Minimal (GPT-3+) | Required for most tasks |

### Why This Matters
- **GPT's Unidirectionality**: Simulates real-world text generation where you don't have future context. Enables natural autoregressive decoding.
- **BERT's Bidirectionality**: Perfect for understanding tasks but can't generate without modifications.
- **Scaling Hypothesis**: GPT's architecture benefits dramatically from scale; larger models exhibit emergent capabilities.

---

## 🏛️ Part 1: GPT-1 - The Foundation

### 1.1 Architecture Overview

GPT-1 was revolutionary for introducing the concept of pre-training on large unlabeled text followed by minimal task-specific fine-tuning. It used a 12-layer transformer decoder with 768-dimensional hidden states and 12 attention heads.

**Architectural Specifications:**
- Model Size: 117 million parameters
- Layers: 12
- Hidden Dimension: 768
- Attention Heads: 12
- Feed-forward Dimension: 3072
- Positional Encoding: Learned positional embeddings (not sinusoidal like original Transformer)
- Tokenizer: Byte-pair encoding (BPE) with ~40K vocabulary

### 1.2 Pre-training Objective: Causal Language Modeling

GPT uses causal (unidirectional) self-attention, where each token can only attend to previous tokens:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} \cdot \text{Mask}\right)V$$

Where the mask prevents attention to future positions. The pre-training loss is simple:

$$\mathcal{L}_{\text{LM}} = -\sum_{i=1}^{n} \log P(u_i | u_{i-k}, \ldots, u_{i-1}; \Theta)$$

This means: predict the next token given all previous tokens.

**Corpus:** Books (BookCorpus dataset) containing ~40GB of diverse, high-quality text

### 1.3 Fine-tuning Strategy

GPT-1 introduced minimal architectural changes for different tasks:

1. **Text Classification**: Add a linear layer on top of the final token representation
   ```
   [BOS] → text tokens → [EOS] → Linear(h) → logits
   ```

2. **Entailment/Similarity**: Use special delimiter tokens
   ```
   [BOS] premise [DELIMITER] hypothesis [EOS]
   ```

3. **Question Answering**: Adapt to question context
   ```
   [BOS] document [QA] question [EOS]
   ```

The fine-tuning loss combines language modeling loss with classification loss:
$$\mathcal{L}_{\text{finetune}} = \mathcal{L}_{\text{LM}} + \lambda \mathcal{L}_{\text{classification}}$$

**Key Insight**: Auxiliary language modeling loss during fine-tuning significantly improves generalization!

### 1.4 Results & Impact

GPT-1 demonstrated that:
- Unsupervised pre-training on large text corpora learns useful linguistic representations
- A simple fine-tuning procedure transfers to many downstream tasks
- Model size matters (compared to smaller LSTM baselines)

**Benchmark Results:**
- Text Classification: 5 datasets, state-of-the-art on 4/5
- Entailment: RTE (56%), MRPC (82.3%), QQP (88.5%)
- Semantic Similarity: STS-B outperformed traditional methods
- Question Answering: CoQA (63% accuracy)

---

## 🚀 Part 2: GPT-2 - Scaling and Zero-Shot Learning

### 2.1 The Scaling Revolution

GPT-2 demonstrated that scaling the transformer decoder could lead to dramatic improvements. Instead of modifying architecture, OpenAI simply made models bigger and trained on more diverse data.

**Key Scaling Dimensions:**

| Metric | GPT-1 | GPT-2 (Small) | GPT-2 (Medium) | GPT-2 (Large) |
|--------|-------|---------------|----------------|---------------|
| **Parameters** | 117M | 124M | 355M | 774M |
| **Layers** | 12 | 12 | 24 | 24 |
| **Hidden Dim** | 768 | 768 | 1024 | 1280 |
| **Vocab** | 40K | 50K | 50K | 50K |

The largest GPT-2 model was never released due to concerns about misuse, but the principle of scaling was established.

### 2.2 Pre-training Data and Corpus Curation

GPT-2 was trained on **WebText**: a dataset of ~40 million web pages from Reddit links receiving ≥3 upvotes.

**Why WebText was better:**
- Diverse topics (not just books)
- Quality filtering (Reddit upvotes as quality signal)
- Size: ~160GB of text (4x BookCorpus)
- Better represents internet text distribution

**Tokenization Improvement:**
- BPE vocabulary increased from 40K to 50K
- Better handling of Unicode and special characters
- More efficient encoding of common subword units

### 2.3 Emergent In-Context Learning

The major breakthrough: **GPT-2 could perform tasks with just textual examples in the prompt, without any gradient-based fine-tuning.**

#### Few-shot Learning Example

```
Natural language inference task:

Premise: "A man is outside in the snow."
Hypothesis: "The man is cold."
Label: unknown

Premise: "The cat is on the mat."
Hypothesis: "The cat is on furniture."
Label: entailment

Premise: "Everyone is happy."
Hypothesis: "Some people are sad."
Label: contradiction
```

When the model reads this sequence, the examples in the prompt somehow guide the model's predictions on new examples. This is **in-context learning** - the model uses the context window as implicit instruction without weight updates.

### 2.4 Mechanism: How In-Context Learning Works

#### Hypothesis 1: Meta-learning during pre-training
The causal language modeling objective forces the model to predict the next token given context. Over massive datasets, the model learns patterns like:
- "Example X → Label Y" patterns
- Task recognition from question phrasing
- Demonstration-to-answer mappings

#### Hypothesis 2: Task recognition
When the prompt contains several examples of the same task, the model's internal representations align with that task's solution pattern.

#### Hypothesis 3: Attention pattern reuse
Different downstream tasks may reuse similar attention patterns from pre-training.

**Mathematical perspective:**
The attention mechanism in transformer decoders can implement a form of nearest-neighbor matching:

$$\text{Output}_i = \sum_j \text{softmax}_j\left(\frac{Q_i K_j^T}{\sqrt{d}}\right) V_j$$

With proper attention head configurations, this can implement "if input resembles example $j$, output the corresponding label."

### 2.5 Zero-Shot Learning

GPT-2 could even solve tasks with *no* in-context examples by understanding task descriptions in natural language:

```
Translate English to French:

[Your sentence to translate]
French:
```

The model, from pre-training on web text containing French, learned these translation patterns implicitly.

### 2.6 Results and Benchmark Performance

GPT-2 showed significant improvements:

**Language Modeling (Perplexity on various datasets):**
- PENN Treebank: 18.3 (compared to 24.0 for previous SOTA)
- WikiText-2: 16.3 (vs. 18.7)
- 1 Billion Word: 21.3 (vs. 30.0)

**Downstream Tasks (Few-shot):**
- SQuAD (10-shot): 4.4 F1
- GLUE (1-shot): 41.5 average
- CoQA (zero-shot): 55% accuracy

**Key Finding**: Larger models generalize better to fewer examples, suggesting a scaling law relationship.

---

## ⚡ Part 3: GPT-3 - The In-Context Learning Paradigm

### 3.1 The Scale Jump

GPT-3 represented a 1000x increase in model size, introducing qualitatively new capabilities:

| Property | GPT-2 | GPT-3 |
|----------|-------|-------|
| **Parameters** | 1.5B | 175B |
| **Layers** | 24 | 96 |
| **Hidden Dim** | 1280 | 12288 |
| **Attention Heads** | 16 | 96 |
| **Batch Size** | 512 | 3.2M tokens |
| **Training Tokens** | 40B | 300B |

### 3.2 Pre-training Data: Diverse Text Sources

GPT-3 training data came from:
- Common Crawl (60%): Web pages
- WebText2: Curated high-quality web text (22%)
- Books1 & Books2 (16%): Published books
- Wikipedia (3%): Encyclopedic knowledge

**Data Deduplication**: Training data was deduplicated at the document level to prevent test set contamination.

**Quality Bias**: Higher quality sources (books, curated web) were upsampled.

### 3.3 Scaling Laws and Emergent Abilities

One of GPT-3's most important findings: **scaling laws** that predict model performance.

#### Chinchilla Scaling Laws

$$L(N, D) \propto \frac{N^\alpha}{(\alpha - 1)} + \frac{D^\beta}{(\beta - 1)}$$

where $N$ is number of parameters and $D$ is number of training tokens.

**Empirical scaling exponents:**
- Parameter scaling: $\alpha \approx 0.07$ (for 1-10B parameters)
- Data scaling: $\beta \approx 0.17$ (proportional to parameters)
- For optimal compute: $D \approx 20 \times N$ (train on ~20x more tokens than parameters)

**Key Implication**: You can trade off model size vs. data volume. The original GPT-3 was trained with insufficient data relative to model size (compute-inefficient), but still achieved remarkable performance.

### 3.4 Few-Shot, One-Shot, Zero-Shot Hierarchy

GPT-3 systematically compared performance across different adaptation methods:

```python
# Zero-shot: Just the task description
Prompt: "Translate English to French:\n{English text}"

# One-shot: One example
Prompt: "English: I love NLP\nFrench: J'aime le NLP\n\nEnglish: {text}\nFrench:"

# Few-shot (K-shot): K examples
Prompt: "English: I love NLP\nFrench: J'aime le NLP\n" + 
        "English: Deep learning is powerful\nFrench: L'apprentissage profond est puissant\n" +
        "English: {text}\nFrench:"
```

**Empirical Observation:**
$$\text{Performance}(\text{zero-shot}) < \text{Performance}(\text{one-shot}) < \text{Performance}(\text{K-shot})$$

The improvement plateaus around K=32-64 examples for most tasks.

### 3.5 Chain-of-Thought Prompting

While GPT-3 was released in 2020, subsequent work discovered that prompting it to "think step-by-step" dramatically improved reasoning:

```
Question: "If there are 3 cars in the parking lot and 2 more arrive, 
how many cars are there?"

Zero-shot:
Expected answer: 5

Chain-of-thought:
"Let me think about this step by step:
- Initially there are 3 cars
- 2 more cars arrive  
- 3 + 2 = 5
So there are 5 cars."

Performance improvement: 2-3% → 98%+ on arithmetic
```

**Why it works:**
- Gives the model intermediate representation steps
- Allows error correction in reasoning
- Spreads computation across multiple tokens
- More closely mirrors human problem-solving

### 3.6 Notable Applications

**Code Generation (GitHub Copilot):**
- Fine-tuned version of GPT-3
- Trained on public GitHub repositories
- Generates code from natural language docstrings
- Shows impressive capability to understand context and style

**Question Answering:**
- Zero-shot QA on SQuAD 1.1: 64.3 F1 (supervised BERT: 93.2)
- With few-shot (32 examples): 71.2 F1
- Shows capability but still below supervised fine-tuned models

**Common Sense Reasoning:**
- WINOGRANDE: 88.3% (vs. 84.6% SOTA at time)
- Shows understanding of entity resolution and semantic relationships

### 3.7 Limitations and Analysis

GPT-3 still had important limitations:

1. **Factual Accuracy**: Can generate plausible-sounding but incorrect facts (hallucinations)
2. **Few-shot Instability**: Performance varies significantly with prompt formatting
3. **Prompt Sensitivity**: Small changes in wording can dramatically affect output
4. **Long-range Dependencies**: Struggles with reasoning over documents >2K tokens
5. **Compositional Reasoning**: Difficulty with tasks requiring multiple logical steps

---

## 🎨 Part 4: GPT-4 - Multimodal and Advanced Reasoning

### 4.1 Architecture and Improvements

While OpenAI hasn't released technical details about GPT-4's architecture, available information suggests:

**Model Characteristics:**
- **Multimodal Capability**: Accepts both text and images as input
- **Extended Context Window**: Supports 8K and 32K context lengths (vs. 2K for GPT-3)
- **Improved Safety**: RLHF training with human feedback for alignment
- **Better Reasoning**: Significantly improved on complex tasks

**Key Architectural Changes (Inferred):**
- Mixture of Experts (MoE): Efficient scaling to trillion+ parameter regime
- Enhanced attention mechanisms for longer sequences
- Improved tokenization for multimodal inputs
- Better instruction following from RLHF training

### 4.2 Emergent Reasoning Capabilities

GPT-4 demonstrates qualitatively new reasoning abilities:

#### Mathematical Reasoning
```
Q: "A large collection of books is to be stored on shelves.  
    Each shelf can support a weight of 15 kg. 
    If an average book weighs 0.6 kg, 
    how many books can be stored on each shelf?"

GPT-3: Often makes arithmetic errors
GPT-4: Correctly calculates: 15 ÷ 0.6 = 25 books

More complex: Multi-step geometry, algebra, calculus problems
```

#### Code Understanding and Generation
```python
# GPT-4 can:
- Write functions from specifications
- Debug complex code with context awareness
- Understand architectural patterns
- Suggest optimizations with reasoning

# Example task: 
# Write a function that finds common elements in two lists
# and returns them sorted in descending order

def find_common_sorted(list1, list2):
    """
    Find common elements, return sorted descending.
    """
    common = sorted(set(list1) & set(list2), reverse=True)
    return common
```

#### Visual Reasoning
GPT-4 can analyze images and reason about them:
- Identify objects and their spatial relationships
- Read text in images
- Analyze charts and diagrams
- Understand context from visual information

### 4.3 Alignment and Safety Through RLHF

**RLHF Process:**
1. Generate multiple completions
2. Human annotators rank them (best to worst)
3. Train reward model to predict rankings
4. Use PPO to fine-tune language model to maximize reward

```
            Human Annotators
                  ↓
            Collect Preferences
                  ↓
            Train Reward Model
                  ↓
         Use PPO to Optimize LM
```

**Benefits:**
- Better refusal of harmful requests
- More honest uncertainty acknowledgment
- Reduced hallucinations
- Better instruction following

**Trade-off:** Sometimes overly cautious, refuses legitimate requests

### 4.4 Performance Improvements

GPT-4 shows substantial improvements on benchmark tasks:

**Standardized Tests (Percentile Scores):**
- SAT: 93rd percentile (vs. GPT-3: ~40th)
- ACT English: 94th percentile
- LSAT: 88th percentile
- GRE Quantitative: 80th percentile

**Professional Exams:**
- USMLE (Medical): 90th percentile
- BAR Exam: Passes (90th percentile)
- CPA Exam: Likely passes

**Academic Benchmarks:**
- MMLU (57K multiple choice): 86.5% (GPT-3: 65.1%)
- GPQA (PhD-level science): 40% (GPT-3: 25%)
- HellaSwag: 95.3% (GPT-3: 85.2%)

### 4.5 Multimodal Capabilities

GPT-4 Vision enables:

```python
# Analyze an image and answer questions
image = load_image("chart.png")
question = "What is the trend shown in this chart?"
response = gpt4_vision(image, question)
# Returns: "The chart shows an upward trend in sales..."
```

**Applications:**
- Document understanding (PDFs, scans)
- Visual question answering
- Diagram interpretation
- Medical image analysis support

---

## 💻 Part 5: Implementation Deep-Dive

### 5.1 Causal Language Model from Scratch

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
import numpy as np

class GPTCausalAttention(nn.Module):
    """Causal self-attention with masking to prevent attending to future tokens."""
    
    def __init__(self, hidden_dim, num_heads, dropout_prob=0.1):
        super().__init__()
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.hidden_dim = hidden_dim
        
        # Linear projections for Q, K, V
        self.linear_q = nn.Linear(hidden_dim, hidden_dim)
        self.linear_k = nn.Linear(hidden_dim, hidden_dim)
        self.linear_v = nn.Linear(hidden_dim, hidden_dim)
        self.linear_out = nn.Linear(hidden_dim, hidden_dim)
        
        self.dropout = nn.Dropout(dropout_prob)
        
    def forward(self, x, mask=None):
        """
        Args:
            x: (batch_size, seq_len, hidden_dim)
            mask: (seq_len, seq_len) causal mask (optional)
        """
        batch_size, seq_len, _ = x.shape
        
        # Project and reshape for multi-head attention
        # (batch_size, seq_len, hidden_dim) → (batch_size, seq_len, num_heads, head_dim)
        # → (batch_size, num_heads, seq_len, head_dim)
        Q = self.linear_q(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.linear_k(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.linear_v(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Compute attention scores
        # (batch_size, num_heads, seq_len, head_dim) × (batch_size, num_heads, head_dim, seq_len)
        # → (batch_size, num_heads, seq_len, seq_len)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.head_dim)
        
        # Apply causal mask (prevent attention to future tokens)
        if mask is None:
            # Create causal mask: lower triangular matrix
            mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device)) == 1
        
        # Set future positions to -inf so softmax gives them 0 probability
        scores = scores.masked_fill(mask[None, None, :, :] == 0, float('-inf'))
        
        # Apply softmax and dropout
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        # (batch_size, num_heads, seq_len, seq_len) × (batch_size, num_heads, seq_len, head_dim)
        # → (batch_size, num_heads, seq_len, head_dim)
        context = torch.matmul(attention_weights, V)
        
        # Reshape back to (batch_size, seq_len, hidden_dim)
        context = context.transpose(1, 2).contiguous()
        context = context.view(batch_size, seq_len, self.hidden_dim)
        
        # Final linear projection
        output = self.linear_out(context)
        
        return output, attention_weights


class GPTTransformerBlock(nn.Module):
    """Single transformer decoder block with causal attention."""
    
    def __init__(self, hidden_dim, num_heads, ff_dim, dropout_prob=0.1):
        super().__init__()
        
        # Layer normalization
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        
        # Causal attention
        self.attention = GPTCausalAttention(hidden_dim, num_heads, dropout_prob)
        
        # Feed-forward network
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(ff_dim, hidden_dim),
            nn.Dropout(dropout_prob)
        )
        
    def forward(self, x, mask=None):
        # Pre-normalization with residual connection
        # attention(ln(x)) + x (residual)
        attn_output, attention_weights = self.attention(self.ln1(x), mask)
        x = x + attn_output
        
        # Feed-forward with residual
        ff_output = self.ff(self.ln2(x))
        x = x + ff_output
        
        return x, attention_weights


class GPTModel(nn.Module):
    """Complete GPT model with token and positional embeddings."""
    
    def __init__(self, vocab_size, hidden_dim, num_layers, num_heads, ff_dim, 
                 max_seq_len, dropout_prob=0.1):
        super().__init__()
        
        # Embeddings
        self.token_embedding = nn.Embedding(vocab_size, hidden_dim)
        self.position_embedding = nn.Embedding(max_seq_len, hidden_dim)
        
        # Dropout after embeddings
        self.embedding_dropout = nn.Dropout(dropout_prob)
        
        # Transformer decoder blocks
        self.blocks = nn.ModuleList([
            GPTTransformerBlock(hidden_dim, num_heads, ff_dim, dropout_prob)
            for _ in range(num_layers)
        ])
        
        # Final layer norm
        self.ln_final = nn.LayerNorm(hidden_dim)
        
        # Output projection to vocabulary
        self.output_proj = nn.Linear(hidden_dim, vocab_size)
        
        # Cache causal mask for efficiency
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(max_seq_len, max_seq_len)) == 1
        )
        
        self.max_seq_len = max_seq_len
        
    def forward(self, token_ids):
        """
        Args:
            token_ids: (batch_size, seq_len) with token indices
        
        Returns:
            logits: (batch_size, seq_len, vocab_size)
            attention_weights: list of attention weight tensors
        """
        batch_size, seq_len = token_ids.shape
        
        # Create position indices
        positions = torch.arange(seq_len, device=token_ids.device).unsqueeze(0)
        
        # Embed tokens and positions
        token_emb = self.token_embedding(token_ids)
        pos_emb = self.position_embedding(positions)
        
        x = self.embedding_dropout(token_emb + pos_emb)
        
        # Apply causal mask - only use the part we need
        mask = self.causal_mask[:seq_len, :seq_len]
        
        # Pass through transformer blocks
        attention_weights_list = []
        for block in self.blocks:
            x, attention_weights = block(x, mask)
            attention_weights_list.append(attention_weights)
        
        # Final normalization
        x = self.ln_final(x)
        
        # Project to vocabulary
        logits = self.output_proj(x)
        
        return logits, attention_weights_list


class TextDataset(Dataset):
    """Dataset for language modeling with causal objectives."""
    
    def __init__(self, text, tokenizer, seq_len=256):
        self.token_ids = tokenizer.encode(text)
        self.seq_len = seq_len
        
    def __len__(self):
        return len(self.token_ids) - self.seq_len
    
    def __getitem__(self, idx):
        # Input: tokens[idx:idx+seq_len]
        # Target: tokens[idx+1:idx+seq_len+1] (shifted by 1)
        x = self.token_ids[idx:idx + self.seq_len]
        y = self.token_ids[idx + 1:idx + self.seq_len + 1]
        return torch.tensor(x), torch.tensor(y)


class GPTTrainer:
    """Trainer for GPT models with learning rate scheduling and gradient clipping."""
    
    def __init__(self, model, device, learning_rate=1e-4, weight_decay=0.01, 
                 max_grad_norm=1.0, num_warmup_steps=1000):
        self.model = model
        self.device = device
        self.max_grad_norm = max_grad_norm
        
        # Optimizer with weight decay (important for large models)
        self.optimizer = AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=(0.9, 0.95)
        )
        
        # Learning rate scheduling: warmup then cosine decay
        from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
        self.scheduler = CosineAnnealingWarmRestarts(self.optimizer, T_0=10, T_mult=2)
        self.num_warmup_steps = num_warmup_steps
        self.step_count = 0
        
    def train_step(self, batch):
        """Single training step with gradient clipping."""
        input_ids, target_ids = batch
        input_ids = input_ids.to(self.device)
        target_ids = target_ids.to(self.device)
        
        # Forward pass
        logits, _ = self.model(input_ids)
        
        # Compute loss (cross-entropy per token)
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            target_ids.view(-1)
        )
        
        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping (important for stability)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
        
        # Optimizer step
        self.optimizer.step()
        
        # Learning rate scheduling with warmup
        if self.step_count < self.num_warmup_steps:
            # Linear warmup
            warmup_progress = self.step_count / self.num_warmup_steps
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = 1e-4 * warmup_progress
        else:
            self.scheduler.step()
        
        self.step_count += 1
        
        return loss.item()
    
    def train_epoch(self, train_loader, val_loader=None):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        
        for batch_idx, batch in enumerate(train_loader):
            loss = self.train_step(batch)
            total_loss += loss
            
            if (batch_idx + 1) % 100 == 0:
                avg_loss = total_loss / (batch_idx + 1)
                print(f"Batch {batch_idx + 1}: Loss = {avg_loss:.4f}")
        
        avg_epoch_loss = total_loss / len(train_loader)
        print(f"Epoch Loss: {avg_epoch_loss:.4f}")
        
        if val_loader:
            val_loss = self.evaluate(val_loader)
            print(f"Validation Loss: {val_loss:.4f}")
            return avg_epoch_loss, val_loss
        
        return avg_epoch_loss
    
    def evaluate(self, data_loader):
        """Evaluate model on validation set."""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in data_loader:
                input_ids, target_ids = batch
                input_ids = input_ids.to(self.device)
                target_ids = target_ids.to(self.device)
                
                logits, _ = self.model(input_ids)
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    target_ids.view(-1)
                )
                total_loss += loss.item()
        
        return total_loss / len(data_loader)


def generate_text(model, tokenizer, prompt, max_length=100, temperature=0.8, device='cpu'):
    """
    Generate text using the GPT model with nucleus (top-p) sampling.
    
    Args:
        model: GPT model
        tokenizer: Tokenizer with encode/decode methods
        prompt: Starting text
        max_length: Maximum tokens to generate
        temperature: Controls randomness (0=greedy, >1=more random)
        device: Device to run on
    """
    model.eval()
    
    # Encode prompt
    input_ids = tokenizer.encode(prompt)
    input_ids = torch.tensor([input_ids], device=device)
    
    # Generate tokens
    with torch.no_grad():
        for _ in range(max_length):
            # Forward pass
            logits, _ = model(input_ids)
            
            # Get logits for last token
            next_logits = logits[0, -1, :] / temperature
            
            # Nucleus (top-p) sampling
            sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
            cumsum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=0)
            
            # Remove tokens with cumulative probability above threshold
            sorted_indices_to_remove = cumsum_probs > 0.9
            sorted_indices_to_remove[0] = False  # Keep at least one token
            
            sorted_logits[sorted_indices_to_remove] = float('-inf')
            
            # Sample from remaining tokens
            probs = F.softmax(sorted_logits, dim=-1)
            sampled_idx = torch.multinomial(probs, 1)
            next_token = sorted_indices[sampled_idx]
            
            # Append to sequence
            input_ids = torch.cat([input_ids, next_token.unsqueeze(0)], dim=1)
    
    # Decode and return
    generated_ids = input_ids[0].tolist()
    return tokenizer.decode(generated_ids)
```

### 5.2 In-Context Learning Implementation

```python
class InContextLearningExample:
    """Demonstrates how to use GPT for in-context learning."""
    
    @staticmethod
    def sentiment_analysis_few_shot():
        """Few-shot sentiment classification without fine-tuning."""
        
        prompt = """
Classify the sentiment of movie reviews as positive or negative.

Review: "This movie was absolutely amazing! Best film of the year!"
Sentiment: positive

Review: "Terrible waste of time. Boring plot and bad acting."
Sentiment: negative

Review: "A decent film with some good moments, but nothing special."
Sentiment:"""
        
        # The model will complete this by understanding the pattern from examples
        # Expected output: "negative" or "neutral"
        return prompt
    
    @staticmethod
    def arithmetic_chain_of_thought():
        """Chain-of-thought prompting for better reasoning."""
        
        prompt = """
Solve the following math problems step by step.

Q: Sarah has 3 red apples and 5 green apples. Her friend gives her 2 red apples. 
   How many red apples does Sarah have now?
A: Let me think about this step by step:
   - Sarah starts with 3 red apples
   - Her friend gives her 2 more red apples
   - 3 + 2 = 5
   - Sarah now has 5 red apples

Q: If a book costs $15 and is on sale for 20% off, what is the final price?
A: Let me break this down:
   - Original price: $15
   - Discount: 20% of $15 = 0.20 × $15 = $3
   - Final price: $15 - $3 = $12
   
Q: A train travels at 60 mph for 2.5 hours. How far did it travel?
A:"""
        
        # Expected: "Let me solve this step by step: speed × time = distance"
        return prompt
    
    @staticmethod
    def code_generation_few_shot():
        """Few-shot code generation."""
        
        prompt = """
Generate Python functions based on docstrings.

def sum_list(numbers):
    '''Return the sum of all numbers in a list.'''
    return sum(numbers)

def reverse_string(s):
    '''Return the string reversed.'''
    return s[::-1]

def is_palindrome(s):
    '''Check if a string is a palindrome (ignoring spaces and case).'''
    """
        
        # Expected: Implementation of is_palindrome function
        return prompt


def prompt_engineering_best_practices():
    """Guidelines for effective prompting with GPT models."""
    
    practices = {
        "1. Be Specific": {
            "Bad": "Write a poem",
            "Good": "Write a haiku about winter with imagery of snow and silence"
        },
        
        "2. Provide Examples": {
            "Bad": "Translate to French",
            "Good": """
Translate English to French:
English: Hello
French: Bonjour

English: Goodbye
French: Au revoir

English: Thank you
French:"""
        },
        
        "3. Use Chain-of-Thought": {
            "Bad": "What is 23 × 14?",
            "Good": "What is 23 × 14? Solve step by step."
        },
        
        "4. Set Role/Context": {
            "Bad": "Explain quantum computing",
            "Good": "You are an expert physicist. Explain quantum computing in a way a high school student can understand."
        },
        
        "5. Constrain Output Format": {
            "Bad": "List cities in Europe",
            "Good": "List 5 major cities in Europe as a JSON array with city name and population"
        },
        
        "6. Use Delimiters": {
            "Bad": "Summarize this text [text]",
            "Good": "Summarize the following text within 100 words:\n---\n[text]\n---"
        }
    }
    
    return practices
```

---

## 🎓 Interview Questions & Detailed Answers

### Question 1: GPT Architecture and Causal Attention

**Q: Explain how GPT's causal attention differs from BERT's bidirectional attention. What are the implications for pre-training and fine-tuning?**

**Good Answer:**

GPT uses *causal* (unidirectional) self-attention, which means each token can only attend to itself and previous tokens in the sequence. This is implemented with a causal mask—a lower triangular matrix that sets attention scores for future positions to negative infinity before softmax, ensuring they receive zero probability.

```
Position: 1    2    3    4    5
Token:    The  cat  sat  on   the

Attention mask (lower triangular):
[1  0  0  0  0]
[1  1  0  0  0]
[1  1  1  0  0]
[1  1  1  1  0]
[1  1  1  1  1]

Position 3 (sat) can attend to:
- Position 1 (The)
- Position 2 (cat)
- Position 3 (sat)
But NOT positions 4 or 5
```

In contrast, BERT uses *bidirectional* attention where each token can attend to all other tokens in the sequence, providing full context.

**Why This Matters for Training:**

The causal constraint is essential for GPT's pre-training objective—predicting the next token. If position $i$ could attend to position $i+1$, it could "cheat" by directly looking at the answer. This would make the language modeling task trivial and prevent the model from learning useful representations.

```
Language modeling loss:
L = -log P(token_i | token_1, ..., token_{i-1})

With bidirectional attention:
- Token_i could see token_{i+1} before predicting
- Model doesn't learn to generate sequentially
- Loss becomes meaningless

With causal attention:
- Token_i only sees token_1 through token_{i-1}
- Model must truly predict the next token
- Forces learning of sequential patterns
```

**Implications for Generation:**

GPT's unidirectional architecture is *naturally generative*—it can autoregressively generate tokens one at a time:

```python
# GPT generation process
generated_tokens = [tokenizer.BOS]
for i in range(max_length):
    logits = model(generated_tokens)
    next_token_logits = logits[-1]  # Last token's predictions
    next_token = sample(next_token_logits)
    generated_tokens.append(next_token)
    if next_token == tokenizer.EOS:
        break
```

BERT cannot naturally generate because it has circular dependencies—to predict position $i$, you need position $i$, which you don't know yet.

**Fine-tuning Differences:**

GPT fine-tuning is minimal:
1. Add a simple linear head (classification: use [CLS] token representation, generation: continue next-token prediction)
2. Often only requires 3-10 epochs of fine-tuning
3. In-context learning (GPT-3+) requires zero gradient updates

BERT fine-tuning typically requires:
1. Adding task-specific heads
2. More epochs (10-40) for convergence
3. Careful hyperparameter tuning
4. Larger learning rates than pre-training

**Trade-off Summary:**
- **GPT (Causal)**: Better for generation, few-shot learning, emergent capabilities with scale. Worse at understanding tasks requiring full context (entailment, coreference).
- **BERT (Bidirectional)**: Better for understanding tasks. Worse at generation without architectural additions.

**Mathematical Insight:**

The attention operation with causal masking becomes:
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right)V$$

where $M$ is a mask matrix: $M_{ij} = \begin{cases} 0 & \text{if } j \leq i \\ -\infty & \text{if } j > i \end{cases}$

This ensures the softmax concentrates probability only on valid positions.

---

### Question 2: Scaling Laws and Emergent Capabilities in Large Language Models

**Q: Explain the scaling laws observed in GPT models and discuss why larger models exhibit emergent capabilities. What are the practical implications for training large language models?**

**Good Answer:**

Scaling laws in language modeling describe quantitative relationships between model size ($N$ parameters), dataset size ($D$ tokens), and task performance (loss). Empirically, we observe power-law relationships:

$$L(N, D) = aN^{-\alpha} + bD^{-\beta} + \text{(cross terms)}$$

For typical language models:
- $\alpha \approx 0.07$ (parameter scaling exponent)
- $\beta \approx 0.17$ (data scaling exponent)
- This means reducing loss by 10% requires ~2x more parameters OR ~3x more data

**Chinchilla Optimality:**

Research on optimal allocation suggests that for a fixed compute budget, the number of training tokens should be approximately 20 times the number of parameters:

$$D_{\text{optimal}} \approx 20 \times N$$

This contrasts with GPT-3, which used insufficient training data (300B tokens for 175B parameters = 1.7x ratio). Despite this suboptimal allocation, GPT-3 showed remarkable capabilities, suggesting that even with poor resource allocation, scaling works.

**Empirical Scaling Curves:**

```
Performance
    ↑
100%|                    ╱
    |                ╱╱
 80%|           ╱╱
    |       ╱╱
 60%|    ╱╱
    |  ╱╱
 40%└─────────────────────→ Model Size
    0B    10B   100B  1000B
    
Log-log plot shows roughly linear relationship
Performance ∝ log(Model Size)
```

**Why Scaling Works: Representation Capacity**

Larger models have more capacity to store and manipulate abstract representations. With increased scale:

1. **Better Feature Hierarchies**: Deeper networks with more parameters create more sophisticated compositional features
2. **More Implicit Memory**: Larger hidden dimensions allow storing more information about diverse linguistic phenomena
3. **Better Optimization**: Broader parameter space sometimes makes optimization landscape smoother (counterintuitively)

**Emergent Capabilities Phenomenon**

GPT-3 demonstrated that sufficiently large language models exhibit *emergent* abilities—tasks they haven't been explicitly trained on:

```
Capability Type           | GPT-1 | GPT-2 | GPT-3
--------------------------|-------|-------|-------
Next-token prediction     |  ✓    |  ✓    |  ✓
Few-shot learning         |  ✗    |  ~    |  ✓
Mathematical reasoning    |  ✗    |  ✗    |  ✓
Code generation          |  ✗    |  ~    |  ✓
Translation (unseen pair) |  ✗    |  ✗    |  ✓
```

Why do larger models suddenly gain abilities?

**Hypothesis 1: Implicit Task Learning During Pre-training**

The causal language modeling objective on diverse text implicitly includes many tasks:
- Translation examples (text switching languages)
- Arithmetic examples
- Reasoning examples
- Code

Larger models better memorize and recognize these implicit in-context examples:

```
Pre-training corpus naturally contains examples like:
"The word 'chat' in French is 'conversation'. 
 How do you say 'book'? réserve"

A large model can pattern-match on the structure:
"[English word] in French is [French translation]"
and apply it zero-shot.

Smaller models lack sufficient capacity to extract this pattern.
```

**Hypothesis 2: Attention Mechanism Expressiveness**

Attention mechanisms can implement *in-context learning* algorithms. With sufficient capacity:

```python
# Attention can implement k-NN matching:
# If I see: "example A → output B, example C → ?"
# The attention mechanism can:
# 1. Compare "example C" to "example A" 
# 2. If similar, output B
# 3. This is implicitly learning in-context

attention_score = Q @ K^T  # Similarity between examples
if attention_score[C, A] is high:
    output ≈ V[A]  # Use example A's output
```

**Hypothesis 3: Phase Transitions**

Some capabilities emerge suddenly at specific scales (phase transitions in statistical mechanics). This might reflect:

- Threshold effects in feature combinations
- Reaching sufficient capacity for specific algorithms
- Optimization landscape changes at scale

```
Example: Arithmetic
Model Loss
    ↑
    |     stable      *
 1.0|    region    *
    |         * * 
    |    * *         ← sudden improvement
 0.5| *              (phase transition)
    |
 0.0└────────────────────→
    0B   50B  100B  150B  175B
         Model Size
```

**Practical Implications for Training:**

1. **Scaling is Predictable**: We can estimate loss at larger scales using smaller model experiments, enabling better resource allocation

2. **Optimal Allocation**: Balance model size and training data using Chinchilla ratios for compute efficiency

3. **Long-term Value**: Invest in large-scale training infrastructure—gains compound with scale

4. **Data Quality Matters**: The quality/diversity of training data becomes increasingly important at large scales (smaller models are more forgiving)

5. **Prompt Engineering Becomes Critical**: Small changes in prompting can significantly affect performance at scale (few-shot demonstrations are powerful)

**Real-World Optimization Example:**

If you have 10^18 FLOPS (floating-point operations) available:

Using Chinchilla laws:
```
Optimal model size: ~70B parameters
Optimal training tokens: ~1.4T
Training time: ~100-200 GPU-days
Expected loss: ~1.2 (nats/token)

vs. Earlier approach (like GPT-3):
Model size: 175B parameters  
Training tokens: 300B (suboptimal)
Training time: ~1000+ GPU-days
Expected loss: ~1.5 (worse)
```

This shows how scaling laws directly impact resource efficiency.

---

## 📋 Best Practices and Key Insights

### For Using GPT Models

1. **Prompt Design is Critical**
   - Specific instructions outperform vague requests
   - Few examples guide the model far better than descriptions
   - Chain-of-thought reasoning dramatically improves complex tasks

2. **Temperature and Sampling**
   - Temperature=0: Greedy decoding (deterministic, lowest perplexity)
   - Temperature=1: Standard softmax (balanced randomness)
   - Temperature=2+: High randomness (creative but less coherent)
   - Use top-k or nucleus sampling for better quality than pure sampling

3. **Context Length and Placement**
   - Information in the prompt context matters
   - Examples early in the prompt have most influence
   - Position effects: middle tokens have less influence (Lost in the Middle phenomenon)

4. **Avoiding Hallucinations**
   - Provide source documents for factual grounding
   - Use explicit confidence disclaimers in prompts
   - Few-shot examples demonstrating uncertainty help
   - Increasing temperature reduces hallucinations (counterintuitively)

### For Training GPT-like Models

1. **Data Diversity is Crucial**
   - Mix different domains (web, books, code, academic)
   - Quality filtering improves convergence
   - Deduplication prevents test leakage

2. **Compute-Optimal Training**
   - Follow Chinchilla: $D \approx 20N$
   - Matches model and data size appropriately
   - Smaller models with more data > larger models with less data

3. **Numerical Stability**
   - Gradient clipping (clip_norm=1.0) prevents divergence
   - Mixed precision training (FP16) is essential at large scales
   - Careful learning rate scheduling (warmup + decay)

4. **Evaluation Strategy**
   - Multiple benchmarks reveal different model weaknesses
   - In-context learning doesn't correlate perfectly with fine-tuning
   - Human evaluation essential for generation tasks

---

## 🎯 Key Takeaways

1. **GPT's Unidirectional Architecture** is designed for generation and enables emergent few-shot learning that BERT cannot naturally support.

2. **Scaling is the Primary Driver** of capability improvements in modern LLMs—compute efficiency matters more than architectural novelty.

3. **In-Context Learning** emerges at scale and represents a fundamental shift from supervised fine-tuning to prompt-based adaptation.

4. **Chain-of-Thought Prompting** shows that reasoning can be improved by explicitly asking models to show intermediate steps.

5. **Multimodality Expansion** (GPT-4) demonstrates that transformer scaling principles apply beyond text, enabling vision-language understanding.

6. **Alignment Through RLHF** becomes increasingly important as models scale—capability without alignment creates risks.

---

[← Back to Transformers](./README.md) | [Next: Vision Transformers →](./VisionTransformers.md)
