# Question Answering (QA)

## 📚 Overview

**Question Answering (QA)** = Automatically finding answers to natural language questions.

**Goal:** Given a question, find the correct answer from:
- A document/passage (Reading Comprehension)
- A knowledge base/corpus (Open-Domain QA)
- Structured data (Semantic Parsing)

```
Closed-Domain QA (Reading Comprehension):
Question: "Who wrote Romeo and Juliet?"
Passage: "William Shakespeare wrote Romeo and Juliet in 1594."
Output: "William Shakespeare" (span extraction)

Open-Domain QA:
Question: "Who wrote Romeo and Juliet?"
Corpus: Millions of documents (Wikipedia, web)
System: Retrieve relevant documents → Extract answer
Output: "William Shakespeare"

Conversational QA:
Question 1: "What is machine learning?"
Question 2: "What are its applications?"
Context: Previous conversation
Output: Must understand "its" = machine learning

Visual QA:
Image: [photo of dog]
Question: "What color is the dog?"
Output: "Brown"
```

### Why Question Answering is Hard

```
Lexical variation (question ≠ passage):
Question: "Who is the director of The Matrix?"
Passage: "The Matrix was directed by The Wachowskis."
Match: "director" ≠ "directed"
        Need synonymy understanding

Semantic understanding required:
Question: "What does a thermometer measure?"
Passage: "A thermometer is used to measure temperature."
Answer: Not directly in passage (measure → used to measure)
        Requires paraphrase understanding

Multi-step reasoning:
Question: "What is the capital of the country that invented pasta?"
Passage: [Multiple docs]
Step 1: Which country invented pasta? Italy
Step 2: What is capital of Italy? Rome
Answer: Rome
Single passage insufficient!

Coreference resolution:
Question: "What happened to John? He was arrested."
Context: Who is "he"? John
         Answer depends on resolving reference

Numerical reasoning:
Question: "How many years ago was 1990?"
Required: Current year - 1990 = answer
         Not just lookup

Adversarial questions:
Question: "What is the only mammal that cannot jump?"
Trick: Elephants, whales, hippos all "cannot jump"
       Multiple answers, depend on interpretation

Unanswerable questions:
Question: "What color are unicorns?"
Passage: [All documents]
Context: Unicorns don't exist!
Answer: "Unanswerable" (not in passage)
        Must recognize impossibility

Long-range dependencies:
Question: "Who did John give the book to?"
Passage: "John had a friend named Mary. ... John gave it to her."
Need: Track "it" = book, "her" = Mary
      Multi-sentence coreference
```

---

## 🎯 Reading Comprehension (Closed-Domain QA)

**Given: Question + Passage → Find: Answer**

### Simple Approach: Lexical Matching

Match question words to passage:

```
Question: "What color is the sky?"
Passage: "The sky is blue in the daytime."

Lexical overlap:
Question words: {What, color, is, the, sky}
Passage words: {The, sky, is, blue, in, the, daytime}
Common: {is, the, sky}

Heuristic: Answer is sentence with highest word overlap
Answer sentence: "The sky is blue in the daytime."
Extract: "blue" (adjacent to "is", appears after "sky")

Problems:
✗ What color is often in question but answer is in passage
✗ Heuristic doesn't work (answer could be anywhere)
✗ Multiple correct answers
```

### Span-Based Extraction

Mark answer as span in passage:

```
Question: "What color is the sky?"
Passage: "The sky is [blue] in the daytime."
         
Answer: Span from index 4 to 5 (word "blue")

Model:
Input: Question + Passage
Output: Start index, End index in passage

Example:
Question: "When was the Internet invented?"
Passage: "The Internet was invented in 1969 by ARPANET."
Output: Start=5 (word "1969"), End=6 (word "1969")
Answer: "1969" (words from start to end)

Advantages:
✓ Constrained search (answer must be in passage)
✓ Efficient (O(n^2) span enumeration)
✓ No generation needed (just extraction)
✓ Easy evaluation (exact match or F1)

Limitations:
✗ Can't answer if answer not in passage
✗ Can't answer "yes/no" questions
✗ Can't answer questions requiring reasoning
✗ No generation capability
```

### SQuAD Benchmark

**Stanford Question Answering Dataset (SQuAD)**

```
Largest reading comprehension benchmark:
- 100,000 QA pairs
- 500+ articles from Wikipedia
- Multiple questions per paragraph
- Human-annotated answers

Format:
{
  "article": "Albert Einstein was a physicist...",
  "questions": [
    {
      "question": "Where was Albert Einstein born?",
      "answers": ["Ulm, Germany"]
    },
    ...
  ]
}

Characteristics:
- Span-based (answer is substring of passage)
- Single passage (no retrieval needed)
- English Wikipedia (well-written)
- Unanswerable questions (SQuAD 2.0)

Metrics:
- Exact Match (EM): Is predicted span exactly correct?
- F1 Score: Token-level overlap between prediction and reference

Example evaluation:
Question: "What sport does Cristiano Ronaldo play?"
Passage: "Cristiano Ronaldo is a professional footballer."
Model output: "footballer"
Reference: "football" or "soccer"

EM = 0 (not exact match)
F1 = 0.5 (half the tokens match: "football" ∩ "footballer" = "football")
```

### Architecture: BERT for Reading Comprehension

```
Problem:
Given question and passage, find answer span

Representation:
Concatenate: [CLS] question [SEP] passage [SEP]
       CLS: Special token (classification)
       SEP: Separator token

Example:
[CLS] What color is the sky? [SEP] The sky is blue. [SEP]

Tokens:
[CLS] What color is the sky ? [SEP] The sky is blue . [SEP]
 0    1    2     3  4  5   6  7    8   9   10  11 12  13 14

BERT output:
Each token → embedding (768-dim for BERT-base)

Span prediction:
Start logits: Linear(embedding) → vocab_size
  Softmax → probability for each token being answer start

End logits: Linear(embedding) → vocab_size
  Softmax → probability for each token being answer end

Example:
Start logits:
  Token 0 ([CLS]): 0.1
  Token 1 (What): 0.05
  ...
  Token 11 (blue): 0.8  ← Highest (answer likely starts here)
  Token 12 (.): 0.05

End logits:
  Token 11 (blue): 0.7  ← Highest (answer ends here)
  Token 12 (.): 0.2

Answer span: [11, 11] → Token 11 → "blue"

Loss:
L = -log(P(correct_start)) - log(P(correct_end))

Optimize: Minimize loss on training set
```

### Coreference Resolution

**Problem:** Answer depends on resolving pronouns

```
Passage: "John went to the park. He played football. It was sunny."
Question: "What sport did he play?"

Without coreference resolution:
"he" = unknown, can't answer

With coreference resolution:
"he" = John (resolved)
Answer: "football"

Challenge: Multi-mention coreference
"John met Mary. She gave him a book. Later, he read it."
- he = John (in "he read it")
- it = book (in "he read it")
- She = Mary (in "She gave him")
- him = John (in "She gave him")

Modeling:
1. Mention detection: Find all possible mentions
   Mentions: {John, Mary, She, him, he, it, a book}

2. Mention linking: Link mentions to entities
   John ← John
   Mary ← Mary
   She ← Mary
   him ← John
   he ← John
   it ← book
   a book ← book

3. QA with resolved pronouns:
   "What sport did John play?" (resolved from "he")
   Search passage for answer
```

### Implementation: Simple SQuAD Model

```python
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

class SquadQA(nn.Module):
    def __init__(self, model_name='bert-base-uncased'):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.bert = AutoModel.from_pretrained(model_name)
        
        hidden_dim = self.bert.config.hidden_size
        self.start_logits = nn.Linear(hidden_dim, 1)
        self.end_logits = nn.Linear(hidden_dim, 1)
    
    def forward(self, input_ids, attention_mask):
        """
        input_ids: (batch, seq_len) [CLS] question [SEP] passage [SEP]
        attention_mask: (batch, seq_len) 1 for real tokens, 0 for padding
        
        Returns:
            start_logits: (batch, seq_len)
            end_logits: (batch, seq_len)
        """
        # BERT encoding
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = outputs.last_hidden_state  # (batch, seq_len, hidden_dim)
        
        # Compute start and end logits
        start_logits = self.start_logits(sequence_output).squeeze(-1)  # (batch, seq_len)
        end_logits = self.end_logits(sequence_output).squeeze(-1)      # (batch, seq_len)
        
        return start_logits, end_logits
    
    def answer(self, question, passage, max_answer_len=30):
        """
        Extract answer from passage given question
        """
        # Tokenize
        inputs = self.tokenizer.encode_plus(
            question, passage,
            return_tensors='pt',
            max_length=512,
            truncation=True
        )
        
        input_ids = inputs['input_ids']
        attention_mask = inputs['attention_mask']
        
        # Predict
        with torch.no_grad():
            start_logits, end_logits = self.forward(input_ids, attention_mask)
        
        # Get start and end positions
        start_idx = torch.argmax(start_logits, dim=1)[0].item()
        end_idx = torch.argmax(end_logits, dim=1)[0].item()
        
        # Ensure valid span (start <= end <= start + max_answer_len)
        if end_idx < start_idx:
            end_idx = start_idx
        if end_idx - start_idx > max_answer_len:
            end_idx = start_idx + max_answer_len
        
        # Decode tokens to answer
        answer_ids = input_ids[0][start_idx:end_idx+1]
        answer = self.tokenizer.decode(answer_ids, skip_special_tokens=True)
        
        return answer

# Usage
model = SquadQA('bert-base-uncased')
model.eval()

question = "Who wrote Romeo and Juliet?"
passage = "William Shakespeare wrote Romeo and Juliet in 1594."
answer = model.answer(question, passage)
print(f"Answer: {answer}")  # Output: "William Shakespeare"
```

---

## 🌐 Open-Domain Question Answering

**Given: Question + Corpus → Find: Answer**

### Two-Stage Pipeline

Problem: Can't read entire corpus at once

Solution: Retrieval + Reader

```
Stage 1: Retrieval
- Given question, find relevant documents from corpus
- Similar to information retrieval

Stage 2: Reading Comprehension
- Given question + top-k documents, extract answer
- Use span-based extraction (SQuAD-style)

Example:
Question: "Who won the 2020 Olympics?"

Retrieval:
Query: "2020 Olympics winner"
Retrieved docs:
1. "The 2020 Olympics in Tokyo saw..."
2. "Olympics 2020 results: Japan hosted..."
3. "Tokyo Olympics 2020: medal table..."

Reader:
For each top document:
  Extract answer span matching question
  Score by confidence

Return highest confidence answer
```

### Retrieval Methods

**Traditional: TF-IDF**

```
Idea: Rank documents by term overlap with question

TF-IDF score:
- TF (Term Frequency): How many times word appears in doc?
- IDF (Inverse Document Frequency): How rare is word in corpus?

Example:
Question: "machine learning algorithms"
Document 1: "machine learning is powerful"
Document 2: "deep learning algorithms"

Scoring:
Term overlap:
Doc 1: {machine, learning} ∩ {machine, learning, algorithms} = 2 match
Doc 2: {learning, algorithms} ∩ {machine, learning, algorithms} = 2 match

TF-IDF:
"machine": high IDF (rare) = high weight
"learning": medium IDF (common) = medium weight
"algorithms": medium IDF = medium weight

Doc 1 score: TF("machine") * IDF("machine") + TF("learning") * IDF("learning")
Doc 2 score: TF("learning") * IDF("learning") + TF("algorithms") * IDF("algorithms")

Likely Doc 1 wins (has rare term "machine")

Advantages:
✓ Fast (no learning, just statistics)
✓ Interpretable (see which words match)
✓ Works with any language

Disadvantages:
✗ No semantic understanding
✗ Synonyms treated as different (car vs automobile)
✗ Can't handle complex queries
```

**Neural: Dense Retrieval**

```
Idea: Embed question and documents in same space
      Find documents closest to question embedding

Method:
1. Dense retriever: Embed question and passages
   question_embedding = encoder(question)
   passage_embedding = encoder(passage)

2. Similarity: Measure distance/similarity
   score = cosine_similarity(question_embedding, passage_embedding)

3. Ranking: Sort passages by score

Example:
Question: "Who won the 2020 Olympics?"
Embedding: [0.1, 0.3, -0.2, 0.8, ...]  (768-dim for BERT)

Passage 1: "The 2020 Olympics in Tokyo..."
Embedding: [0.12, 0.28, -0.15, 0.82, ...]
Similarity: cos([0.1, 0.3, -0.2, 0.8], [0.12, 0.28, -0.15, 0.82]) = 0.99
High similarity! Top result.

Passage 2: "Cooking recipes for Italian cuisine..."
Embedding: [0.7, -0.1, 0.5, 0.2, ...]
Similarity: cos(..., ...) = 0.15
Low similarity. Low rank.

Advantages:
✓ Semantic understanding (synonyms have similar embeddings)
✓ Better than TF-IDF
✓ Pre-trained models available

Disadvantages:
✗ Requires embedding all passages (memory, computation)
✗ Slower than TF-IDF
✗ Embedding mismatch at training time
```

### Open-Domain QA System

```python
import torch
from transformers import AutoTokenizer, AutoModel
import numpy as np
from scipy.spatial.distance import cosine

class OpenDomainQA:
    def __init__(self, retriever_model='bert-base-uncased', reader_model='bert-base-uncased'):
        self.tokenizer = AutoTokenizer.from_pretrained(retriever_model)
        self.bert = AutoModel.from_pretrained(retriever_model)
        
        # Store document embeddings (pre-computed)
        self.passages = []
        self.passage_embeddings = []
    
    def add_passages(self, passages):
        """Pre-compute embeddings for all passages"""
        self.passages = passages
        embeddings = []
        
        for passage in passages:
            inputs = self.tokenizer(passage, return_tensors='pt', truncation=True)
            with torch.no_grad():
                outputs = self.bert(**inputs)
                # Use [CLS] token embedding as passage representation
                embedding = outputs.last_hidden_state[:, 0, :].squeeze(0).numpy()
            embeddings.append(embedding)
        
        self.passage_embeddings = np.array(embeddings)
    
    def retrieve(self, question, top_k=3):
        """Retrieve top-k relevant passages"""
        # Embed question
        inputs = self.tokenizer(question, return_tensors='pt')
        with torch.no_grad():
            outputs = self.bert(**inputs)
            question_embedding = outputs.last_hidden_state[:, 0, :].squeeze(0).numpy()
        
        # Compute similarity to all passages
        similarities = []
        for passage_embedding in self.passage_embeddings:
            sim = 1 - cosine(question_embedding, passage_embedding)
            similarities.append(sim)
        
        # Top-k
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        return [self.passages[i] for i in top_indices]
    
    def answer(self, question, top_k=3):
        """Answer question using retrieve-then-read pipeline"""
        # Stage 1: Retrieve
        relevant_passages = self.retrieve(question, top_k=top_k)
        
        # Stage 2: Read and extract
        best_answer = None
        best_confidence = 0
        
        for passage in relevant_passages:
            # Extract answer from this passage (simplified)
            # In practice, use SQuAD-style model
            answer = self.extract_answer(question, passage)
            
            if answer:
                # Confidence heuristic (could be from model)
                confidence = len(answer.split())  # Dummy
                if confidence > best_confidence:
                    best_answer = answer
                    best_confidence = confidence
        
        return best_answer
    
    def extract_answer(self, question, passage):
        """Simplified answer extraction"""
        # In practice, use proper SQuAD-style model
        # For now, return longest noun phrase
        return passage[:50] + "..."  # Placeholder

# Usage
qa = OpenDomainQA()
passages = [
    "The 2020 Olympics were held in Tokyo, Japan. Japan won many gold medals.",
    "Tokyo Olympics 2020: Athletes from around the world competed.",
    "China had strong performance at 2020 Olympics with 38 gold medals."
]
qa.add_passages(passages)

question = "Who won the 2020 Olympics?"
answer = qa.answer(question)
print(f"Answer: {answer}")
```

---

## 🏆 Advanced QA Tasks

### Multi-Hop Question Answering

**Question requires reasoning over multiple facts**

```
Example:
Question: "What sport does the CEO of the company that makes iPhones play?"

Facts needed:
1. Which company makes iPhones? Apple
2. Who is CEO of Apple? Tim Cook
3. What sport does Tim Cook play? Running/jogging

Single document insufficient!
Requires: Multi-step reasoning

Dataset: HotpotQA
- 113k QA pairs
- Require 2+ hops (facts)
- Wikipedia + web

Challenge:
✗ Need to retrieve multiple docs
✗ Need to link facts together
✗ Need intermediate reasoning

Approach:
1. Entity linking: "iPhones" → Apple product
2. Relation extraction: Make → CEO → Tim Cook
3. Evidence aggregation: Combine facts
4. Answer extraction
```

### Conversational QA

**Question depends on previous conversation context**

```
Turn 1:
Q: "What year was the Internet created?"
A: "1969"

Turn 2:
Q: "Who created it?"
Context: "it" = Internet (from previous turn)
Answer: "ARPANET (Advanced Research Projects Agency Network)"

Challenge:
✗ Pronoun resolution with history
✗ Question rephrasing (implicit to explicit)
✗ Tracking context across turns

Solution:
- Rewrite question to be self-contained:
  "Who created it?" → "Who created the Internet?"
- Context-aware encoding
- History-aware models
```

### Visual Question Answering (VQA)

**Answer questions about images**

```
Input:
- Image: [photo of dog]
- Question: "What color is the dog?"

Output: "Brown"

Challenges:
- Visual understanding
- Language understanding
- Grounding (linking words to image regions)

Model:
1. Image encoder: CNN (ResNet, ViT)
   Image → visual features

2. Question encoder: LSTM/Transformer
   Question → semantic features

3. Fusion: Combine image + question
   - Bilinear pooling
   - Attention (attend to image regions)
   - Multimodal transformer

4. Classifier: Predict answer
   Visual features + question features → class probabilities
```

### Knowledge-Based QA

**Use structured knowledge base (knowledge graph)**

```
Knowledge graph:
- Entities: Shakespeare, Romeo_and_Juliet, 1594, William, Mary
- Relations: authored, published_in, name_is

Query:
Q: "Who authored Romeo and Juliet?"
Answer: Look up (X, authored, Romeo_and_Juliet) → X = Shakespeare

Advantages:
✓ Exact answers (no generation needed)
✓ Structured reasoning
✓ Interpretable

Disadvantages:
✗ Knowledge graph must be built
✗ Incomplete (not all facts stored)
✗ Requires precise entity/relation linking

Example systems:
- Google Knowledge Graph
- Wikidata
- DBpedia
```

---

## 📊 Evaluation Metrics

### Exact Match (EM) and F1

```
Standard for span-based QA

Example:
Question: "What color is the sky?"
Predicted answer: "blue sky"
Reference answer: "blue"

Exact Match (EM):
EM = 1 if prediction == reference else 0
EM = 0 (not exact match)

F1 Score:
F1 = 2 * (precision * recall) / (precision + recall)

Precision: tokens in predicted that are in reference
           "blue sky" ∩ "blue" = {"blue"} → 1/2 = 0.5

Recall: tokens in reference that are in predicted
        "blue" ∩ "blue sky" = {"blue"} → 1/1 = 1.0

F1 = 2 * (0.5 * 1.0) / (0.5 + 1.0) = 1.0 / 1.5 = 0.667

Problems:
✗ Doesn't handle semantic equivalence
  Predicted: "William Shakespeare"
  Reference: "Shakespeare"
  EM = 0 (different)
  F1 = 0.5 (only "Shakespeare" matches)

✗ Doesn't handle synonyms
  Predicted: "soccer"
  Reference: "football"
  EM = 0, F1 = 0 (different words)

✗ Word order matters
  Predicted: "blue sky"
  Reference: "sky blue"
  EM = 0 (different order)
```

### BLEU, ROUGE (for generation)

```
Used when answer must be generated (not extracted)

BLEU: n-gram overlap
ROUGE: Recall-oriented (similar to BLEU but emphasizes recall)
METEOR: Considers synonyms, word order

All have similar limitations as discussed in Machine Translation section
```

### Human Evaluation

```
Most reliable for QA

Criteria:
1. Correctness: Is answer correct?
   Fully correct, partially correct, incorrect
   
2. Completeness: Does answer address full question?
   Yes, partially, no

3. Relevance: Is answer relevant?
   Yes, somewhat, no

Example:
Question: "Who won the 2020 Olympics?"
Predicted: "Tokyo"
Reference: "Multiple countries" or list of medal winners

Human rating:
- Incorrect (Tokyo is location, not who won)
- Not complete (question ambiguous but answer doesn't address)
- Not relevant (location ≠ winner)

Score: Incorrect ✗

Predicted: "Japan won the most medals"
Human rating:
- Partially correct (one interpretation)
- Somewhat complete (but unclear if most overall or in category)
- Relevant

Score: Partial credit
```

---

## 💡 Interview Questions

### Conceptual Questions

**1. What are the main differences between Reading Comprehension QA and Open-Domain QA?**

*Good Answer:*
"These represent two fundamentally different problem settings:

**Reading Comprehension QA (Closed-Domain):**

Setup:
- Given: Question + relevant passage
- Task: Extract or generate answer from passage
- Scope: Answer must be in passage

Example:
```
Passage: 'Albert Einstein was born in Germany in 1879.'
Question: 'Where was Albert Einstein born?'
Answer: 'Germany' (extracted from passage)
```

Characteristics:
✓ Single relevant passage provided
✓ Answer in passage (no external knowledge needed)
✓ Focus on reading comprehension ability
✓ Can evaluate with exact match/F1
✓ Faster (no retrieval needed)
✗ Unrealistic (we don't always have relevant passage)

Example benchmarks:
- SQuAD: 100k QA pairs on Wikipedia
- MS MARCO: Real user queries
- TriviaQA: Trivia questions

Model architecture:
1. Embed question + passage
2. Predict span (start, end index)
3. Extract substring

Advantages:
✓ Evaluation easy (compare spans)
✓ No hallucination (answer from passage)
✓ Faster inference

Disadvantages:
✗ Passage always available (unrealistic)
✗ Can't handle unanswerable questions well
✗ Can't generate if answer not in passage

**Open-Domain QA (Unrestricted):**

Setup:
- Given: Question only
- Task: Find answer from large corpus (Wikipedia, web, etc.)
- Scope: Answer could be anywhere in corpus

Example:
```
Question: 'Where was Albert Einstein born?'
Corpus: Wikipedia (5M articles)
System: Find relevant articles → Extract answer
Answer: 'Germany'
```

Two-stage pipeline:
1. Retrieval: Find relevant documents
   Query the corpus, return top-k documents
   
2. Reading Comprehension: Extract answer
   Apply SQuAD-style model to retrieved documents

Characteristics:
✗ No passage provided
✗ Retrieve from massive corpus
✓ More realistic
✓ Harder problem
✓ Requires search capability

Example benchmarks:
- Natural Questions: Real Google search queries
- MS MARCO: Web search context
- FEVER: Fact verification (retrieve evidence)

Model architecture:
1. Dense retriever
   - Embed question and passages
   - Find K most similar passages

2. Reader
   - Span extraction from retrieved passages

3. Ranking
   - Score answers by confidence
   - Return top-1

Advantages:
✓ Realistic (no passage provided)
✓ Works with web-scale corpora
✓ Can handle diverse topics

Disadvantages:
✗ Retrieval errors compound (wrong passage → wrong answer)
✗ Slower (retrieve before reading)
✗ Hallucination possible (especially with generation)
✗ Harder to evaluate (need corpus)

**Comparison Table:**

| Aspect | Reading Comp | Open-Domain |
|--------|--------------|-------------|
| **Input** | Q + passage | Q only |
| **Answer source** | Passage | Corpus |
| **Stage 1** | N/A | Retrieve |
| **Stage 2** | Extract | Extract/generate |
| **Corpus** | Single passage | Millions of docs |
| **Speed** | Fast | Slow (retrieval) |
| **Hallucination** | No (in passage) | Possible |
| **Evaluation** | EM/F1 easy | Need corpus |
| **Realism** | Low | High |
| **Errors** | Only reading | Retrieval + reading |

**In Practice:**

Reading Comprehension:
- First step to understand QA
- Teaching/learning tool
- Not used for real systems
- Academic focus

Open-Domain:
- Real production systems (Google, ChatGPT)
- More challenging
- Two failure modes (retrieval or reading)
- Need massive corpus

**Pipeline Deep-Dive:**

Reading Comprehension:
```
Question: 'What was Einstein's birth year?'
Passage: 'Albert Einstein was born in Germany in 1879.'

Model:
[CLS] What was Einstein's birth year [SEP] Albert Einstein was born in Germany in 1879. [SEP]

BERT output for each token:
Start logits: [..., 0.1, 0.05, ..., 0.8, ...]  ← 0.8 at '1879'
End logits: [..., 0.1, 0.05, ..., 0.9, ...]    ← 0.9 at '1879'

Extract span: '1879'
```

Open-Domain:
```
Question: 'What was Einstein's birth year?'

Stage 1: Retrieve
Query: 'Einstein birth year'
Top documents:
1. 'Albert Einstein born 1879 in Ulm, Germany'
2. 'Einstein: a biography, discussing...'
3. 'Early life of Einstein...'

Stage 2: Read and Extract
For each top document:
  Apply reading comprehension model
  Extract answer span
  Score by confidence

Results:
Doc 1: '1879' (confidence 0.95)
Doc 2: 'no answer' (confidence low)
Doc 3: '1879' (confidence 0.85)

Final answer: '1879' (highest confidence)
```

**Error Analysis:**

Reading Comprehension errors:
- Coreference (pronouns)
- Multi-sentence reasoning
- Numerical operations
- Literal vs. implied meaning

Open-Domain errors:
1. Retrieval errors:
   Question: 'Which actor plays Batman in latest film?'
   Retrieved: Old Batman movies, not latest
   Reader can't help (wrong documents)
   
2. Reading errors:
   Question: 'Who won 2020 Olympics?'
   Retrieved: Correct Olympics article
   Reader fails: Can't identify medal winners
   
3. Ranking errors:
   Retrieved: Multiple documents with answers
   Rank wrong answer first
   Return incorrect answer

**Recommendation:**

For learning:
- Start with Reading Comprehension (SQuAD)
- Understand span extraction
- Then learn Retrieval
- Then combine into Open-Domain

For production:
- Always use Open-Domain (realistic)
- Invest in good retrieval
- Use pre-trained readers (BERT-based)
- Combine with other methods (knowledge graphs, etc.)
"

**2. How does dense retrieval work and why is it better than TF-IDF?**

*Good Answer:*
"Dense retrieval uses neural embeddings for document ranking, offering significant advantages over traditional TF-IDF:

**TF-IDF (Traditional Retrieval):**

How it works:
```
TF-IDF(term, doc) = TF(term, doc) * IDF(term)

TF = how often term appears in document
     TF(term, doc) = count(term in doc) / total_words_in_doc

IDF = how rare term is across corpus
      IDF(term) = log(total_documents / documents_containing_term)

Example:
Corpus: 1000 documents
Term 'machine': appears in 100 documents
Term 'learning': appears in 500 documents
Term 'the': appears in 999 documents

IDF('machine') = log(1000/100) = log(10) = 1.0 (rare)
IDF('learning') = log(1000/500) = log(2) = 0.3 (common)
IDF('the') = log(1000/999) = log(1.001) ≈ 0 (very common)

For query 'machine learning':
Important terms: 'machine' (high IDF) and 'learning' (medium IDF)
Ignore: 'the' (very low IDF)
```

Ranking documents:
```
Document 1: 'machine learning algorithms for AI'
Document 2: 'the art of machine thinking'
Document 3: 'learning to play chess'

Score(Doc1) = TF('machine',Doc1)*IDF('machine') + TF('learning',Doc1)*IDF('learning')
            = 0.5 * 1.0 + 0.5 * 0.3 = 0.65

Score(Doc2) = TF('machine',Doc2)*IDF('machine') + TF('the',Doc2)*IDF('the')
            = 0.3 * 1.0 + 0.4 * 0 = 0.3

Score(Doc3) = TF('learning',Doc3)*IDF('learning')
            = 0.6 * 0.3 = 0.18

Ranking: Doc1 > Doc2 > Doc3
```

Advantages:
✓ Fast (no neural network, just math)
✓ Interpretable (see which terms match)
✓ Works with any language
✓ Established, well-understood
✓ Scales to billions of documents

Disadvantages:
✗ Lexical only (no semantics)
✗ Fails on synonyms:
  Query: 'car'
  Doc with 'automobile': low score (no word match)
  Doc with 'car' appears unrelated: high score (word match)
  
✗ Word order irrelevant:
  'dog bites man' vs 'man bites dog': same score
  
✗ Negation fails:
  Query: 'bad restaurant'
  Doc: 'this restaurant is not bad': high score (wrong!)
  
✗ Complex queries hard:
  Query: 'safest airlines'
  TF-IDF doesn't understand 'safest' is attribute of 'airlines'

**Dense Retrieval (Neural):**

Core idea:
Embed question and documents in same vector space
Documents closer to question → more relevant

Method:
```
1. Question encoder: BERT
   Q = 'Who won the 2020 Olympics?'
   q_embedding = BERT(Q)  → [0.1, 0.3, -0.2, ..., 0.8] (768-dim)

2. Document encoder: BERT (same model)
   D1 = 'Japan won 38 gold medals at 2020 Olympics'
   d1_embedding = BERT(D1) → [0.12, 0.28, -0.15, ..., 0.82]
   
   D2 = 'How to cook Italian pasta dishes'
   d2_embedding = BERT(D2) → [0.7, -0.1, 0.5, ..., 0.2]

3. Similarity: Dot product or cosine similarity
   sim(q, d1) = cos(q_embedding, d1_embedding)
              = (0.1*0.12 + 0.3*0.28 + ...) / (||q|| * ||d1||)
              ≈ 0.95 (high!)
   
   sim(q, d2) = cos(q_embedding, d2_embedding)
              ≈ 0.15 (low)

4. Ranking:
   Top documents by similarity:
   D1 (sim=0.95) - Correct!
   D2 (sim=0.15) - Wrong
```

Training:
Encode (Q, D_relevant, D_irrelevant)
Loss: sim(Q, D_relevant) > sim(Q, D_irrelevant)

Pushes relevant documents closer in embedding space
Pushes irrelevant documents farther

Advantages:
✓ Semantic understanding:
  Query: 'vehicle'
  Document with 'car', 'automobile', 'transportation': high score
  Different words, same concept!

✓ Word order matters:
  'dog bites man' vs 'man bites dog': different embeddings

✓ Negation handled:
  'bad restaurant': encoder learns 'bad' is criticism
  Doc 'this restaurant is not bad': different embedding

✓ Complex queries:
  'safest airlines': encoder understands 'safest' modifies 'airlines'

✓ Out-of-vocabulary:
  New words or misspellings: Subword tokenization handles

✓ Better performance:
  Typical dense retrieval: ~70% top-10 recall
  TF-IDF: ~50% top-10 recall

Disadvantages:
✗ Slower:
  Must encode all documents once (precompute)
  Query encoding still fast, but retrieval slower than TF-IDF
  
✗ Memory:
  Storing 1M documents * 768-dim = 1.5B numbers = 6GB memory
  TF-IDF: Smaller index
  
✗ Training required:
  Need labeled (Q, D+, D-) pairs
  TF-IDF: No training needed
  
✗ Black box:
  Why is document ranked high? Unknown

**Comparison:**

| Aspect | TF-IDF | Dense |
|--------|--------|-------|
| **Speed** | Very fast | Slower |
| **Memory** | Small | Large |
| **Semantics** | No | Yes |
| **Synonyms** | ✗ Fails | ✓ Works |
| **Training** | None | Required |
| **Interpretability** | Easy | Hard |
| **Accuracy** | ~50% | ~70% |
| **Scalability** | Billions | Millions |

**Hybrid Approaches:**

Combine TF-IDF + Dense:
1. Use TF-IDF for initial rough ranking (fast)
2. Rerank top-k with dense model (more accurate)
3. Best of both: Speed + Accuracy

Example:
```
TF-IDF retrieves top-1000 documents from 10M corpus
Dense model reranks top-1000 (expensive but only 1000 docs)
Return top-10 final ranking
```

**In Production:**

Small-scale:
- Use TF-IDF (Elasticsearch, Lucene)
- Fast, works on CPU
- Good enough for many applications

Medium-scale:
- Dense + TF-IDF hybrid
- Elasticsearch for TF-IDF
- Neural reranker for top-k

Large-scale:
- Dense first (approximate retrieval)
- Learned to rank for reranking
- GPU-accelerated similarity search

Example systems:
- Google Search: Proprietary deep ranking
- Bing: Dense retrieval
- ChatGPT: Dense + semantic matching
- Wikipedia: TF-IDF (fast)

**Modern Trend:**

Dense retrieval is becoming standard
- BERT embeddings widely available
- Pre-trained models (mBERT, XLM-R)
- Approximate nearest neighbor search (FAISS, Annoy)
- Cost decreasing

Expectation: Dense will eventually replace TF-IDF for most use cases
TF-IDF remains for: very large corpora, memory-constrained systems
"

### Implementation Questions

**3. Implement a simple reading comprehension QA system on SQuAD.**

*Good Answer:*
```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModel
import json

class SQuADDataset(Dataset):
    def __init__(self, json_file, tokenizer, max_length=512):
        """
        Load SQuAD format JSON and create dataset
        
        JSON format:
        {
          "data": [
            {
              "paragraphs": [
                {
                  "context": "Albert Einstein...",
                  "qas": [
                    {
                      "question": "Where was Albert Einstein born?",
                      "answers": [
                        {"text": "Germany", "answer_start": 10}
                      ]
                    }
                  ]
                }
              ]
            }
          ]
        }
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []
        
        with open(json_file, 'r') as f:
            data = json.load(f)
        
        # Parse SQuAD format
        for article in data['data']:
            for para_idx, paragraph in enumerate(article['paragraphs']):
                context = paragraph['context']
                
                for qa in paragraph['qas']:
                    question = qa['question']
                    
                    # Handle multiple answers (usually same text)
                    if qa['answers']:
                        answer = qa['answers'][0]
                        answer_text = answer['text']
                        answer_start = answer['answer_start']
                        answer_end = answer_start + len(answer_text)
                        
                        self.samples.append({
                            'context': context,
                            'question': question,
                            'answer_text': answer_text,
                            'answer_start': answer_start,
                            'answer_end': answer_end
                        })
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Tokenize input
        context = sample['context']
        question = sample['question']
        
        encoding = self.tokenizer(
            question,
            context,
            max_length=self.max_length,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )
        
        # Get token positions for answer
        tokens = encoding.tokens()
        context_start = tokens.index('[SEP]') + 1  # After [SEP] separating Q and C
        
        # Find answer span in tokens
        answer_start_token = None
        answer_end_token = None
        
        char_pos = context.find(sample['answer_start'])
        
        for i, token in enumerate(tokens[context_start:], start=context_start):
            token_span = encoding.token_to_chars(i)
            if token_span is None:
                continue
            
            start_pos, end_pos = token_span
            
            # Check if this token contains answer start
            if (sample['answer_start'] <= start_pos < sample['answer_end'] and
                answer_start_token is None):
                answer_start_token = i
            
            # Check if this token is still in answer
            if sample['answer_start'] < end_pos <= sample['answer_end']:
                answer_end_token = i
        
        # Handle case where answer not found (rare in SQuAD)
        if answer_start_token is None:
            answer_start_token = 0
        if answer_end_token is None:
            answer_end_token = answer_start_token
        
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'start_positions': torch.tensor(answer_start_token),
            'end_positions': torch.tensor(answer_end_token)
        }

class ReadingComprehensionModel(nn.Module):
    def __init__(self, model_name='bert-base-uncased'):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        hidden_dim = self.bert.config.hidden_size
        
        # Linear layers for span prediction
        self.start_logits = nn.Linear(hidden_dim, 1)
        self.end_logits = nn.Linear(hidden_dim, 1)
    
    def forward(self, input_ids, attention_mask):
        """
        Predict answer span
        
        Args:
            input_ids: (batch, seq_len)
            attention_mask: (batch, seq_len)
        
        Returns:
            start_logits: (batch, seq_len)
            end_logits: (batch, seq_len)
        """
        # Get BERT embeddings
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = outputs.last_hidden_state  # (batch, seq_len, hidden)
        
        # Predict start and end logits
        start_logits = self.start_logits(sequence_output).squeeze(-1)  # (batch, seq_len)
        end_logits = self.end_logits(sequence_output).squeeze(-1)      # (batch, seq_len)
        
        return start_logits, end_logits

class SquadTrainer:
    def __init__(self, model, device='cuda'):
        self.model = model
        self.device = device
        self.model.to(device)
        
        self.optimizer = optim.Adam(model.parameters(), lr=2e-5)
        self.criterion = nn.CrossEntropyLoss()
    
    def train_epoch(self, train_loader):
        """Train one epoch"""
        self.model.train()
        total_loss = 0
        
        for batch in train_loader:
            # Move to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            start_positions = batch['start_positions'].to(self.device)
            end_positions = batch['end_positions'].to(self.device)
            
            # Forward pass
            start_logits, end_logits = self.model(input_ids, attention_mask)
            
            # Loss
            start_loss = self.criterion(start_logits, start_positions)
            end_loss = self.criterion(end_logits, end_positions)
            loss = (start_loss + end_loss) / 2
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    def evaluate(self, val_loader):
        """Evaluate on validation set"""
        self.model.eval()
        total_loss = 0
        correct_starts = 0
        correct_ends = 0
        correct_spans = 0
        total = 0
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                start_positions = batch['start_positions'].to(self.device)
                end_positions = batch['end_positions'].to(self.device)
                
                # Forward
                start_logits, end_logits = self.model(input_ids, attention_mask)
                
                # Loss
                start_loss = self.criterion(start_logits, start_positions)
                end_loss = self.criterion(end_logits, end_positions)
                loss = (start_loss + end_loss) / 2
                
                # Predictions
                pred_starts = torch.argmax(start_logits, dim=1)
                pred_ends = torch.argmax(end_logits, dim=1)
                
                # Accuracy
                correct_starts += (pred_starts == start_positions).sum().item()
                correct_ends += (pred_ends == end_positions).sum().item()
                correct_spans += ((pred_starts == start_positions) & 
                                 (pred_ends == end_positions)).sum().item()
                total += input_ids.size(0)
                
                total_loss += loss.item()
        
        return {
            'loss': total_loss / len(val_loader),
            'start_acc': correct_starts / total,
            'end_acc': correct_ends / total,
            'span_acc': correct_spans / total
        }
    
    def predict(self, question, context, tokenizer, max_answer_len=30):
        """Predict answer for given question-context pair"""
        self.model.eval()
        
        # Tokenize
        encoding = tokenizer(
            question, context,
            max_length=512,
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        # Predict
        with torch.no_grad():
            start_logits, end_logits = self.model(input_ids, attention_mask)
        
        # Get best positions
        start_idx = torch.argmax(start_logits, dim=1)[0].item()
        end_idx = torch.argmax(end_logits, dim=1)[0].item()
        
        # Ensure valid span
        if end_idx < start_idx:
            end_idx = start_idx
        if end_idx - start_idx > max_answer_len:
            end_idx = start_idx + max_answer_len
        
        # Decode answer
        tokens = encoding.token_ids
        answer_ids = tokens[start_idx:end_idx+1]
        answer = tokenizer.decode(answer_ids, skip_special_tokens=True)
        
        return answer

# Training
if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load model and tokenizer
    model_name = 'bert-base-uncased'
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = ReadingComprehensionModel(model_name)
    
    # Create dataset
    train_dataset = SQuADDataset('train-v2.0.json', tokenizer)
    val_dataset = SQuADDataset('dev-v2.0.json', tokenizer)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32)
    
    # Train
    trainer = SquadTrainer(model, device)
    
    for epoch in range(3):
        train_loss = trainer.train_epoch(train_loader)
        val_metrics = trainer.evaluate(val_loader)
        
        print(f"Epoch {epoch+1}")
        print(f"  Train loss: {train_loss:.4f}")
        print(f"  Val loss: {val_metrics['loss']:.4f}")
        print(f"  Start acc: {val_metrics['start_acc']:.4f}")
        print(f"  End acc: {val_metrics['end_acc']:.4f}")
        print(f"  Span acc: {val_metrics['span_acc']:.4f}")
    
    # Inference
    question = "Who wrote Romeo and Juliet?"
    context = "William Shakespeare wrote Romeo and Juliet in 1594."
    answer = trainer.predict(question, context, tokenizer)
    print(f"\nAnswer: {answer}")
```

---

## ✅ Best Practices

1. **Data preparation:**
   - Clean and preprocess text
   - Handle unanswerable questions (SQuAD 2.0)
   - Balance answer types
   - Remove duplicate/contradictory QA pairs

2. **Model selection:**
   - Use pre-trained models (BERT, RoBERTa)
   - Fine-tune on target domain
   - For open-domain: Dense retrieval + reader

3. **Training:**
   - Mixed precision training (fp16) for speed
   - Gradient accumulation for larger batch sizes
   - Learning rate scheduling (warmup + decay)
   - Early stopping on validation EM

4. **Inference:**
   - Span extraction not generation (faster, no hallucination)
   - Beam search over spans (top-k candidates)
   - Confidence scoring
   - Fallback for unanswerable

5. **Evaluation:**
   - EM + F1 for extraction
   - Human evaluation for final quality
   - Error analysis by question type
   - Domain-specific metrics

6. **Open-Domain QA:**
   - Invest in retrieval quality
   - Pre-compute document embeddings
   - Use approximate nearest neighbor (FAISS)
   - Rerank with cross-encoder

7. **Deployment:**
   - Batch inference
   - Cache popular questions
   - Monitor retrieval accuracy
   - Version documents and models

---

## ✨ Key Takeaways

1. **Question Answering** = Find answers to natural language questions

2. **Reading Comprehension** = Single passage provided, extract answer

3. **Open-Domain QA** = Retrieve relevant documents then extract answer

4. **Span-based extraction** = Answer is substring, predict start/end

5. **Dense retrieval** = Embed questions and documents, rank by similarity

6. **Two-stage pipeline** = Retrieve (top-k) then read (extract)

7. **BERT-based models** = Pre-trained, fine-tune on SQuAD

8. **SQuAD** = Main benchmark for reading comprehension

9. **Evaluation** = EM and F1 for exact matches

10. **Challenges** = Coreference, reasoning, unanswerable questions

11. **Multi-hop QA** = Requires combining multiple facts

12. **Conversational QA** = Track context across turns

---

[← Back to NLP](./README.md)
