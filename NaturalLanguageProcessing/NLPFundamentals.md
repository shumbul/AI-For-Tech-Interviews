# NLP Fundamentals

## 📚 Overview

**NLP Fundamentals** = Core techniques for processing and understanding text data.

Natural Language Processing pipeline:

```
Raw Text
  ↓
Preprocessing (cleaning, normalization)
  ↓
Tokenization (breaking into tokens)
  ↓
Embedding (converting to vectors)
  ↓
Feature extraction
  ↓
Model (classification, translation, etc.)
  ↓
Output
```

### Why Fundamentals Matter

Text is unstructured:
```
"Dr. Smith worked at IBM, Inc. from 2010-2020. He earned $100k."

Issues:
- "Dr." looks like a word but means "Doctor"
- "IBM, Inc." is a single entity
- "2010-2020" is a date range
- "$100k" is a number
- Same word can have different meanings ("bank" = river bank vs financial bank)
```

Fundamentals solve this by:
- Normalizing text
- Identifying meaningful units (tokens)
- Converting to numeric format (embeddings)
- Handling special cases

---

## 🔧 Text Preprocessing

**Goal:** Clean and normalize text for modeling.

### Lowercasing

Convert all text to lowercase:

```python
text = "The Quick Brown Fox JUMPS!"
text = text.lower()
# Result: "the quick brown fox jumps!"

Benefits:
✓ Reduces vocabulary size
✓ "The" and "the" treated as same token
✓ Improves model generalization

Drawbacks:
✗ Loss of information (IBM vs ibm)
✗ Acronyms become ambiguous
✗ Proper nouns treated as common nouns

When to use:
- Text classification (sentiment analysis)
- Machine translation
- When case doesn't matter

When NOT to use:
- Named entity recognition (proper nouns matter)
- Code analysis
- Case-sensitive applications
```

### Removing Special Characters and Punctuation

```python
import string
import re

text = "Hello, world! How are you? #amazing @person :)"

# Method 1: Remove all punctuation
text_clean = text.translate(str.maketrans('', '', string.punctuation))
# Result: "Hello world How are you amazing person "

# Method 2: Keep specific punctuation
text_clean = re.sub(r'[^\w\s!?.]', '', text)
# Result: "Hello world How are you amazing person "

# Method 3: Replace with space
text_clean = re.sub(r'[^\w\s]', ' ', text)
# Result: "Hello  world  How are you   amazing  person   "

Benefits:
✓ Removes noise
✓ Reduces vocabulary
✓ Faster processing

Drawbacks:
✗ Loss of meaning (emoticons → sentiment info)
✗ Contractions corrupted ("don't" → "dont")
✗ Abbreviations broken ("U.S.A." → "USA")

Best approach: Task-specific
```

### Removing Whitespace

```python
text = "   Hello    world   \n\t  !"

# Strip leading/trailing
text = text.strip()  # "Hello    world   \n\t  !"

# Collapse multiple spaces
text = ' '.join(text.split())  # "Hello world !"

# Remove all whitespace
text = ''.join(text.split())  # "Helloworld!"
```

### Expanding Contractions

```python
contractions_dict = {
    "don't": "do not",
    "can't": "cannot",
    "won't": "will not",
    "i'm": "i am",
    "it's": "it is",
    "you're": "you are"
}

def expand_contractions(text):
    for contraction, expansion in contractions_dict.items():
        text = text.replace(contraction, expansion)
    return text

text = "I don't think it's right. You're wrong!"
text = expand_contractions(text)
# Result: "I do not think it is right. You are wrong!"

Benefits:
✓ Removes ambiguity
✓ Clearer meaning
✓ Reduces out-of-vocabulary words

When to use:
- Text classification
- Machine translation
- Sentiment analysis
```

### Removing Numbers

```python
import re

text = "The project costs $500,000 and runs for 2-3 years."

# Remove all numbers
text_no_numbers = re.sub(r'\d+', '', text)
# Result: "The project costs $, and runs for - years."

# Replace with token
text_with_token = re.sub(r'\d+', '<NUM>', text)
# Result: "The project costs $<NUM>,<NUM> and runs for <NUM>-<NUM> years."

# Keep numbers in context
text_preserved = re.sub(r'\b\d+\b', '<NUM>', text)
# Result: "The project costs $500,000 and runs for <NUM>-<NUM> years."

When to remove:
- Text classification
- Sentiment analysis

When to keep:
- Machine translation (dates matter)
- Information extraction (numbers are entities)
- Question answering (numerical reasoning)
```

### Removing Stop Words

Stop words = Common words with little semantic value

```python
from nltk.corpus import stopwords

stop_words = set(stopwords.words('english'))
# {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', ...}

text = "The quick brown fox jumps over the lazy dog"
tokens = text.split()

filtered = [w for w in tokens if w.lower() not in stop_words]
# Result: ['quick', 'brown', 'fox', 'jumps', 'lazy', 'dog']

Benefits:
✓ Reduces noise
✓ Faster processing
✓ Focuses on important words

Drawbacks:
✗ Loss of grammar
✗ Breaks some tasks (question answering: "what" is stop word)
✗ Doesn't affect modern deep learning much

Word frequencies (English):
"the"     → 7% of all words
"be"      → 1.6%
"and"     → 0.7%
"to"      → 0.7%
...
Top 100 stop words → ~50% of all text!

When to remove:
- Traditional ML (TF-IDF, Naive Bayes)
- Information retrieval

When to keep:
- Deep learning (models learn their importance)
- Sentiment analysis ("not good" vs "good")
- Question answering ("what", "how" are important)
```

### Stemming and Lemmatization

**Stemming** = Remove suffixes to get root form (rough)

```python
from nltk.stem import PorterStemmer

stemmer = PorterStemmer()

words = ['running', 'runs', 'ran', 'runner']
stemmed = [stemmer.stem(w) for w in words]
# Result: ['run', 'run', 'ran', 'runner']
# Note: "ran" doesn't reduce, "runner" → "runner" not "run"

# Porter Stemmer rules (simplified):
# - Remove 'ing' → 'run'
# - Remove 'ed' → run'
# - Remove 'er' → 'runner' (rule doesn't apply)

Examples:
- 'walking' → 'walk'
- 'walked' → 'walk'
- 'walker' → 'walker'  # Fails!
- 'consistency' → 'consist'  # Wrong!
- 'consistent' → 'consist'   # Correct

Accuracy: ~70-80% on English

Benefits:
✓ Reduces vocabulary
✓ Fast
✓ Simple

Drawbacks:
✗ Errors (stemming mistakes)
✗ Loss of meaning
✗ Language-specific rules
```

**Lemmatization** = Convert to canonical form using dictionary (exact)

```python
from nltk.lemmatize import WordNetLemmatizer

lemmatizer = WordNetLemmatizer()

words = ['running', 'runs', 'ran', 'runner', 'better']
lemmatized = [lemmatizer.lemmatize(w) for w in words]
# Result: ['running', 'run', 'ran', 'runner', 'better']
# Note: 'running' stays (needs verb tag), 'runs' → 'run'

# With POS tag (part of speech)
lemmatizer.lemmatize('running', pos='v')  # 'run' (verb)
lemmatizer.lemmatize('running', pos='n')  # 'running' (noun)

# Better example
lemmatizer.lemmatize('better', pos='a')   # 'good' (adjective)

Examples:
- 'walking' → 'walk'
- 'walked' → 'walk'
- 'walker' → 'walker' (noun, needs context)
- 'consistency' → 'consistency' (correct)
- 'better' → 'good' (with pos='a')

Accuracy: ~95%+ on English

Benefits:
✓ Accurate
✓ Preserves meaning
✓ Uses dictionary

Drawbacks:
✗ Slower than stemming
✗ Needs POS tagging
✗ Language-specific dictionaries
```

**Comparison:**

```python
from nltk.stem import PorterStemmer
from nltk.lemmatize import WordNetLemmatizer

stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

test_words = [
    'running', 'runs', 'ran',
    'better',
    'consistency', 'consistent',
    'walking', 'walked'
]

results = []
for word in test_words:
    stem = stemmer.stem(word)
    lemma = lemmatizer.lemmatize(word)
    results.append((word, stem, lemma))

# Results:
# running  → run        run
# runs     → run        run
# ran      → ran        ran        ✗ Stemmer fails
# better   → better     better     (needs pos tag)
# consistency → consist consistency ✗ Stemmer fails
# consistent → consist  consistent
# walking  → walk       walking    ✗ Lemmatizer needs pos='v'
# walked   → walk       walked     ✗ Lemmatizer needs pos='v'
```

---

## 🔤 Tokenization

**Tokenization** = Breaking text into meaningful units (tokens).

### Word Tokenization

Split text into words:

```python
import nltk
from nltk.tokenize import word_tokenize

text = "Dr. Smith works at IBM, Inc. The project cost $100,000!"

# Naive: split by space
tokens_naive = text.split()
# Result: ["Dr.", "Smith", "works", "at", "IBM,", "Inc.", "The", "project", 
#          "cost", "$100,000!"]
# Issues: "Dr." includes period, "IBM," includes comma, "$100,000!" includes punctuation

# NLTK word tokenizer (handles rules)
tokens_nltk = word_tokenize(text)
# Result: ['Dr', '.', 'Smith', 'works', 'at', 'IBM', ',', 'Inc', '.', 
#          'The', 'project', 'cost', '$', '100,000', '!']
# Better but: "100,000" not split, contractions not expanded

# Regex approach
import re
tokens_regex = re.findall(r'\b\w+\b', text)
# Result: ['Dr', 'Smith', 'works', 'at', 'IBM', 'Inc', 'The', 'project', 
#          'cost', '100000']
# Issues: Numbers corrupted, punctuation lost

# spaCy tokenizer (best)
import spacy
nlp = spacy.load('en_core_web_sm')
doc = nlp(text)
tokens_spacy = [token.text for token in doc]
# Result: ['Dr', '.', 'Smith', 'works', 'at', 'IBM', ',', 'Inc', '.', 
#          'The', 'project', 'cost', '$', '100,000', '!']
# Excellent: Handles punctuation, abbreviations, numbers
```

**Challenges:**

```
Abbreviations:
"Dr. Smith" → ["Dr.", "Smith"] or ["Dr", ".", "Smith"]?
"U.S.A." → ["U.S.A."] or ["U", ".", "S", ".", "A", "."]?

Contractions:
"don't" → ["don't"] or ["do", "n't"]?
"it's" → ["it's"] or ["it", "'s"]?

Hyphenated:
"mother-in-law" → ["mother-in-law"] or ["mother", "-", "in", "-", "law"]?
"state-of-the-art" → ["state-of-the-art"] or ["state", "-", "of", "-", "the", "-", "art"]?

Numbers:
"1,000.50" → ["1,000.50"] or ["1", ",", "000", ".", "50"]?
"3.14" → ["3.14"] or ["3", ".", "14"]?

URLs/Emails:
"john@example.com" → ["john@example.com"] or ["john", "@", "example", ".", "com"]?
"https://example.com" → ["https://example.com"] or split further?
```

### Subword Tokenization

Split words into smaller pieces (BPE, WordPiece):

```python
from tokenizers import Tokenizer
from tokenizers.models import BPE

# Byte Pair Encoding (BPE)
# Invented by: Sennrich et al. 2016
# Used in: GPT models

# Instead of word vocabulary, use subword vocabulary
vocab_size = 50000

# Training data: [word, frequency]
# "low": 5, "lower": 2, "newest": 6, "widest": 3

# Step 1: Initialize character vocabulary
# Vocabulary: 'l', 'o', 'w', 'e', 'r', 'n', 's', 't', 'd', 'i', '</w>'
# (</w> marks word boundary)

# "low" → ['l', 'o', 'w', '</w>']

# Step 2: Iteratively merge most frequent pairs
# Iteration 1: Most frequent pair: 'o' + 'w' = 'ow'
#   Vocabulary: {..., 'ow', ...}
#   "low" → ['l', 'ow', '</w>']

# Iteration 2: Most frequent pair: 'l' + 'ow' = 'low'
#   Vocabulary: {..., 'low', ...}
#   "low" → ['low', '</w>']

# Continue until vocab_size = 50000

# Result:
text = "lower newer widest"
tokens = ["l", "o", "w", "</w>", "n", "e", "w", "</w>", "w", "i", "d", "e", "s", "t", "</w>"]
#   (This is iteration 0)

# After merging:
tokens = ["low", "</w>", "new", "</w>", "wi", "d", "est", "</w>"]
#   (Theoretical, depends on corpus)

Benefits:
✓ Fixed vocabulary size
✓ Handles unknown words
✓ Efficient for GPT-scale models
✓ Language agnostic

Drawbacks:
✗ Tokens lose semantic meaning
✗ Longer token sequences
✗ Training overhead
```

**WordPiece (BERT):**

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')

text = "unhappy"
tokens = tokenizer.tokenize(text)
# Result: ['un', '##happy']
# '##' prefix means subword continuation

# Full example:
text = "The quick brown fox jumps"
tokens = tokenizer.tokenize(text)
# Result: ['the', 'quick', 'brown', 'fox', 'jumps']

text = "unbelievable"
tokens = tokenizer.tokenize(text)
# Result: ['un', '##believ', '##able']

# WordPiece algorithm:
# 1. Start with character-level vocabulary
# 2. Greedily merge to largest word-piece possible
# 3. Use ## prefix for continuations

text = "subdermatoglyphics"  # Longest English word
tokens = tokenizer.tokenize(text)
# Result: ['sub', '##der', '##mat', '##o', '##glyph', '##ics']
# Each token must be in vocabulary
```

### Sentence Tokenization

Split text into sentences:

```python
from nltk.tokenize import sent_tokenize

text = """Dr. Smith works at IBM, Inc. He has 20+ years of experience. 
He earned his Ph.D. from MIT. What's next?"""

sentences = sent_tokenize(text)
# Result:
# ['Dr. Smith works at IBM, Inc.',
#  'He has 20+ years of experience.',
#  'He earned his Ph.D. from MIT.',
#  "What's next?"]

# Challenges:
# - "Dr.", "Ph.D." have periods but aren't sentence boundaries
# - "Mr.", "Mrs.", "Ms.", "Prof.", etc.
# - Abbreviations: "U.S.", "e.g.", "i.e."
# - Decimal numbers: "3.14 is approximately pi"
# - URLs: "Visit example.com. More info" (period in URL)

# spaCy handles better:
import spacy
nlp = spacy.load('en_core_web_sm')
doc = nlp(text)
sentences = [sent.text for sent in doc.sents]
# Better handling of edge cases
```

---

## 📊 Word Embeddings

**Word Embeddings** = Convert words to dense vectors capturing semantic meaning.

### One-Hot Encoding

Baseline representation:

```python
vocabulary = ['cat', 'dog', 'runs', 'sleeps', 'the']

# 'cat' → [1, 0, 0, 0, 0]
# 'dog' → [0, 1, 0, 0, 0]
# 'the' → [0, 0, 0, 0, 1]

import numpy as np

vocab_size = 50000  # Typical vocabulary
one_hot_vector = np.zeros(vocab_size)
one_hot_vector[42] = 1  # Word at index 42

# Properties:
# - Orthogonal: all word vectors perpendicular
# - Distance: all word pairs equally far apart
# - Size: 50000 dimensions (sparse)
# - Storage: 50000 words × 50000 dims × 4 bytes = 10 GB!

# Problems:
✗ No semantic relationship captured
✗ "cat" and "dog" equally different
✗ Massive memory footprint
✗ Every pair has same similarity
```

### Word2Vec (Mikolov et al., 2013)

Learn dense vectors where similar words are close:

```python
# Idea: "You shall know a word by the company it keeps"
# Distributional hypothesis: Words in similar contexts have similar meanings

# Example sentence: "The cat sat on the mat"
# Context window: 2 words before/after

Sentence:    "The  cat  sat  on  the  mat"
Target:            cat
Context:      The  sat
           (2 words window)

# Skip-gram model learns:
# input: 'cat' → output: ['The', 'sat']
# input: 'sat' → output: ['cat', 'on', 'the']
# etc.

# Network:
# input layer (one-hot): [0, 1, 0, ..., 0]  (vocab_size)
#        ↓
# embedding layer: [0.5, -0.2, 0.8, ..., 0.1]  (embedding_dim, e.g., 300)
#        ↓
# output layer: logits for context words
#        ↓
# softmax: probabilities

# After training:
# word_embedding['cat']  = [0.5, -0.2, 0.8, ...]  (300 dims)
# word_embedding['dog']  = [0.6, -0.1, 0.9, ...]  (similar!)
# word_embedding['king'] = [-0.2, 0.7, 0.1, ...]  (different)

# Training from scratch:
from gensim.models import Word2Vec

sentences = [
    ['the', 'cat', 'sat', 'on', 'the', 'mat'],
    ['the', 'dog', 'ran', 'in', 'the', 'park'],
    # ... millions more sentences
]

model = Word2Vec(
    sentences,
    vector_size=300,      # Embedding dimension
    window=5,             # Context window: 5 words before/after
    min_count=2,          # Minimum word frequency
    workers=4,            # Parallel training
    sg=1                  # Skip-gram (0 = CBOW)
)

# Access embeddings:
vector = model.wv['cat']  # Shape: (300,)

# Similarity:
similarity = model.wv.similarity('cat', 'dog')  # 0.8 (high, same context)
similarity = model.wv.similarity('cat', 'king')  # 0.1 (low, different context)

# Analogy: king - man + woman = queen
result = model.wv.most_similar(positive=['king', 'woman'], negative=['man'], topn=1)
# Result: [('queen', 0.95)]

# Pre-trained:
import gensim.downloader as api
model = api.load('word2vec-google-news-300')  # 3B training data

vector = model.wv['cat']  # Pre-trained vector
```

**Two variants:**

| Feature | Skip-gram | CBOW |
|---------|-----------|------|
| **Input** | Target word | Context words |
| **Output** | Context words | Target word |
| **Training** | Slow (many pairs) | Fast |
| **Small data** | Better | Faster |
| **Large data** | Better | Fast |
| **Rare words** | Better | Weaker |
| **Usage** | Default, recommended | Fast baseline |

### GloVe (Pennington et al., 2014)

Combine global context with local context:

```python
# Problem with Word2Vec:
# - Only uses local context (window)
# - Ignores global word frequency statistics
# - Example: "the" appears everywhere but shouldn't mean everything is related

# GloVe solution:
# Construct word co-occurrence matrix, then factor it

# Co-occurrence matrix (how often words appear together):
#        cat  dog  king  queen
# cat  [ 100  80   5     3   ]
# dog  [ 80   120  4     2   ]
# king [ 5    4    150   120 ]
# queen[ 3    2    120   130 ]

# GloVe factorizes this matrix:
# M ≈ W × W_context^T
# where W and W_context are word embeddings we want to learn

# Learning objective:
# Minimize: sum over all word pairs (i,j):
#   [w_i · w_j + b_i + b_j - log(X_ij)]^2
# 
# w_i · w_j: dot product of embeddings (similarity)
# log(X_ij): log of co-occurrence frequency
# Goal: Make similar words (high co-occurrence) have high dot product

# Training:
from glove import Corpus, Glove

# Build corpus
corpus = Corpus()
corpus.fit(sentences, window=5)

# Train GloVe
glove = Glove(no_components=300, learning_rate=0.05)
glove.fit(corpus.matrix, epochs=30, no_threads=4, verbose=True)
glove.add_dictionary(corpus.dictionary)

vector = glove.word_vectors[glove.dictionary['cat']]

# Pre-trained:
# GloVe vectors available (trained on Common Crawl, Wikipedia)
```

**Word2Vec vs GloVe:**

| Aspect | Word2Vec | GloVe |
|--------|----------|-------|
| **Global context** | ✗ (local window) | ✓ (co-occurrence matrix) |
| **Training speed** | Fast | Medium |
| **Interpretability** | Local relationships | Global relationships |
| **Performance** | Good | Slightly better |
| **Recommended** | Start here | Comparison |

### FastText (Bojanowski et al., 2017)

Subword embeddings for better rare word handling:

```python
# Problem with Word2Vec/GloVe:
# - OOV (out-of-vocabulary) words: "unbelievable" if not in training
# - Misspellings: "cat" vs "catt"
# - Morphologically related: "running", "run", "runs"

# Solution: Use character n-grams

# Word: "cat"
# Character bigrams: <c, ca, at, t>  (< and > are boundaries)
# Character trigrams: <ca, cat, at>, <c, ca, cat, at, t>

# Embedding of "cat":
# e_cat = (e_<c + e_ca + e_cat + e_at + e_t>) / 5

# If "unbelievable" not in training but contains bigrams:
# "un", "nb", "be", "el", "li", "ie", "ev", "va", "ab", "bl", "le"
# which appear in similar words like "unknown", "reliable"
# Then e_unbelievable ≈ average of these bigram embeddings

# Implementation:
from fasttext import FastText
import gensim.models

model = FastText(
    sentences,
    vector_size=300,
    window=5,
    min_count=2,
    epochs=5,
    min_n=3,        # Minimum n-gram length
    max_n=6         # Maximum n-gram length
)

# Out-of-vocabulary word:
vector = model.wv['unbelievable']  # Works even if not in training!

# Pre-trained:
model = gensim.models.fasttext.load_facebook_model('cc.en.300.bin')
# Trained on Common Crawl in 157 languages!

vector = model['unbelievable']  # Always works (never OOV)
```

### Contextual Embeddings

Different representation per context (BERT, ELMo):

```python
# Problem with static embeddings:
# "bank" in "river bank" vs "financial bank" have same embedding
# Context doesn't affect representation

# Solution: Compute embeddings conditioned on context

# ELMo (Embeddings from Language Models):
from allennlp.commands.elmo import ElmoEmbedder

elmo = ElmoEmbedder()

sentence1 = "I went to the bank to withdraw money"
sentence2 = "The river bank was beautiful"

# Get ELMo embeddings (context-dependent)
embeddings1 = elmo.embed_sentence(sentence1)
embeddings2 = elmo.embed_sentence(sentence2)

# embeddings1[-1][3] = bank vector in sentence 1 (financial context)
# embeddings2[-1][3] = bank vector in sentence 2 (river context)
# These will be different!

# BERT (Bidirectional Encoder Representations from Transformers):
from transformers import AutoTokenizer, AutoModel
import torch

model_name = 'bert-base-uncased'
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

text = "The bank account was empty"
tokens = tokenizer(text, return_tensors='pt')
outputs = model(**tokens)

# Last hidden states = contextual embeddings
embeddings = outputs.last_hidden_state  # Shape: (batch_size=1, seq_len=8, hidden_dim=768)

# embeddings[0][2] = "bank" embedding in this context
# Different text → different "bank" embedding

# Use case: Contextual similarity
sentence1_bank = embeddings_sent1[0, token_idx_bank]
sentence2_bank = embeddings_sent2[0, token_idx_bank]
similarity = torch.cosine_similarity(sentence1_bank, sentence2_bank)
```

**Comparison of Embedding Methods:**

```
                Size  Speed  Context  OOV   Biasing
One-Hot         50K   Fast   None     ✗     No
Word2Vec        300   Fast   Local    ✗     Yes
GloVe           300   Fast   Global   ✗     Yes
FastText        300   Fast   Local    ✓     Yes
ELMo            1024  Slow   Full     ✓     Variable
BERT            768   Slow   Full     ✓     Variable (pre-trained)

Recommendation:
- Simple tasks: Word2Vec
- Semantic tasks: GloVe
- Rare words: FastText
- State-of-the-art: BERT, GPT
```

---

## 💻 Text Representation

### Bag of Words (BoW)

Sum or average word vectors:

```python
from gensim.models import Word2Vec
import numpy as np

# Word2Vec model trained
model = Word2Vec([...])

# Sentence
sentence = "the cat sat on the mat"
tokens = sentence.split()

# Get embeddings
embeddings = [model.wv[token] for token in tokens if token in model.wv]

# Bag of Words: sum (or average)
bow_vector = np.sum(embeddings, axis=0)  # Shape: (300,)
bow_vector_avg = np.mean(embeddings, axis=0)  # Normalized

# Properties:
✓ Simple
✓ Fast
✓ Works okay for classification
✗ Loses word order
✗ "The cat ate the mouse" = "The mouse ate the cat"
```

### TF-IDF (Term Frequency - Inverse Document Frequency)

Weight words by importance:

```python
from sklearn.feature_extraction.text import TfidfVectorizer

documents = [
    "the cat sat on the mat",
    "the dog ran in the park",
    "cats and dogs are animals"
]

vectorizer = TfidfVectorizer(max_features=100)
tfidf_matrix = vectorizer.fit_transform(documents)

# TF (Term Frequency):
# How often does word appear in document?
# TF("the", doc1) = 3 / 6 = 0.5

# IDF (Inverse Document Frequency):
# How rare is the word across documents?
# IDF("the") = log(3 / 3) = 0  (appears in all docs, common)
# IDF("cat") = log(3 / 1) = 1.1 (appears in 1 doc, rare)

# TF-IDF:
# TFIDF("the", doc1) = TF × IDF = 0.5 × 0 = 0 (not important)
# TFIDF("cat", doc1) = TF × IDF = 0.17 × 1.1 = 0.19 (important)

# Result is sparse matrix:
# 3 documents × ~15 unique words → 3×15 matrix
# Most values are 0 (word doesn't appear in document)

print(tfidf_matrix.shape)  # (3, 100)
print(tfidf_matrix.toarray())
```

### N-gram Models

Capture word sequences:

```python
from sklearn.feature_extraction.text import CountVectorizer

documents = ["the cat sat", "the dog ran"]

# Unigrams (single words):
vec1 = CountVectorizer(ngram_range=(1, 1))
matrix1 = vec1.fit_transform(documents)
# Vocabulary: {'the', 'cat', 'sat', 'dog', 'ran'}

# Bigrams (2 word sequences):
vec2 = CountVectorizer(ngram_range=(2, 2))
matrix2 = vec2.fit_transform(documents)
# Vocabulary: {'the cat', 'cat sat', 'the dog', 'dog ran'}

# Trigrams (3 word sequences):
vec3 = CountVectorizer(ngram_range=(3, 3))
matrix3 = vec3.fit_transform(documents)
# Vocabulary: {'the cat sat', 'the dog ran'}

# Usage:
# - n=1: Unigrams, simple but weak
# - n=2: Bigrams, captures some context
# - n=3,4,5: More context but sparse
# - Mixed: (1,3) uses 1-grams, 2-grams, and 3-grams

vec_mixed = CountVectorizer(ngram_range=(1, 3))
matrix = vec_mixed.fit_transform(documents)
# Combines all levels
```

---

## 💡 Interview Questions

### Conceptual Questions

**1. What's the difference between stemming and lemmatization? When would you use each?**

*Good Answer:*
"Stemming and lemmatization both reduce words to simpler forms, but differ in approach:

**Stemming:**
- Removes suffixes using rules
- Fast but error-prone
- Result may not be real word

Example:
```
running  → run
running  → run  
walked   → walk
better   → better (fails)
consistency → consist (wrong!)
```

Implementation (Porter Stemmer):
```python
from nltk.stem import PorterStemmer

stemmer = PorterStemmer()
stemmer.stem('running')  # 'run'
stemmer.stem('consistent')  # 'consist'
```

Accuracy: 70-80%

**Lemmatization:**
- Uses dictionary to find base form
- Accurate but slower
- Result is actual word

Example:
```
running  → run
walked   → walk
better   → good (with pos='a')
consistency → consistency
```

Implementation:
```python
from nltk.lemmatize import WordNetLemmatizer

lemmatizer = WordNetLemmatizer()
lemmatizer.lemmatize('running', pos='v')  # 'run'
lemmatizer.lemmatize('better', pos='a')   # 'good'
```

Accuracy: 95%+

**When to use:**

Stemming:
✓ Fast processing needed
✓ Information retrieval (search engines)
✓ Traditional ML (speed matters)
✓ Prototyping

Lemmatization:
✓ Accuracy important
✓ NLP tasks (translation, QA)
✓ Deep learning (speed not bottleneck)
✓ Production systems

**Modern Deep Learning:**
- Neither! Pre-trained models handle morphology automatically
- BERT learns 'running' and 'run' are related without explicit reduction
- Subword tokenization (BPE) handles variation
- Avoids information loss from stemming

**Code example:**
```python
# Task: Sentiment analysis

# Option 1: Stemming (fast, okay accuracy)
text = "I am running to the beautiful park"
tokens = text.split()
stemmed = [stemmer.stem(t) for t in tokens]
# 'beauti' doesn't convey sentiment well

# Option 2: Lemmatization (slower, better)
lemmatized = [lemmatizer.lemmatize(t) for t in tokens]
# 'beautiful' preserved, sentiment clear

# Option 3: BERT (best, no reduction)
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
tokens = tokenizer.tokenize(text)
# Handles all variations automatically
```

**Recommendation:**
- Start with lemmatization for accuracy
- Use stemming if speed critical
- For deep learning, skip both and use pre-trained models"

**2. Explain the difference between Word2Vec, GloVe, and FastText.**

*Good Answer:*
"All three learn word embeddings where similar words are close, but use different approaches:

**Word2Vec (Skip-gram):**
- Learning method: Neural network with embedding layer
- Training: Predict context from target word
- Context: Local window (e.g., 5 words before/after)
- Captures: Local semantic relationships

```
Sentence: "the quick brown fox jumps over"
Target: "brown"
Context window (2): "quick" and "fox"

Training: Predict "quick" and "fox" from "brown"
Result: "brown" embedding similar to "quick", "fox"
```

Code:
```python
from gensim.models import Word2Vec

model = Word2Vec(sentences, vector_size=300, window=5, sg=1)
vector = model.wv['cat']
similarity = model.wv.similarity('cat', 'dog')
```

Pros: ✓ Fast, ✓ Simple, ✓ Works well
Cons: ✗ No global statistics, ✗ OOV words fail

**GloVe:**
- Learning method: Matrix factorization
- Data: Word co-occurrence matrix
- Context: Global corpus statistics
- Captures: Global + local relationships

```
Co-occurrence matrix:
       cat dog king
cat  [ 100 80  5  ]
dog  [ 80  120 4  ]
king [ 5   4   150]

GloVe learns: word_i · word_j ≈ log(frequency they appear together)

Result: "cat" and "dog" close (co-occur often)
        "cat" and "king" far (rarely co-occur)
```

Code:
```python
from glove import Corpus, Glove

corpus = Corpus()
corpus.fit(sentences, window=5)

glove = Glove(no_components=300)
glove.fit(corpus.matrix, epochs=30)
```

Pros: ✓ Uses global statistics, ✓ Better quality
Cons: ✗ Slower, ✗ OOV still fails

**FastText:**
- Learning method: Neural network (like Word2Vec)
- Subwords: Uses character n-grams
- Context: Local window
- Captures: Morphological relationships

```
Word: "running"
Subwords: <r, ru, un, nn, ni, in, ng, g>
           (plus full word: running)

Embedding of "running" = average of all subword embeddings

Benefits:
- Similar words "running", "run", "runs" share subwords
- OOV word "unbelievable" = average of its subwords
  which appear in "believe", "able", "un"

Result:
```python
# Even if not in training data, similar word exists:
embeddings_similar = embedding("believe") + embedding("able")
```

Code:
```python
from fasttext import FastText

model = FastText(sentences, vector_size=300, min_n=3, max_n=6)
vector = model['unbelievable']  # Works even if OOV!
```

Pros: ✓ Handles OOV, ✓ Better morphology, ✓ Fast
Cons: ✗ Slightly larger model, ✗ Slower than Word2Vec

**Comparison Table:**

| Feature | Word2Vec | GloVe | FastText |
|---------|----------|-------|----------|
| Training | NN (fast) | Factorization | NN (fast) |
| Global context | No | Yes | No |
| OOV handling | ✗ Fails | ✗ Fails | ✓ Works |
| Morphology | Weak | Weak | ✓ Strong |
| Language | Any | Any | Any |
| Speed | ⭐⭐⭐ Fast | ⭐⭐ Medium | ⭐⭐⭐ Fast |
| Quality | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ |
| **Best for** | Baseline | Semantic tasks | Morphology, rare words |

**When to choose:**

```
Task: Word similarity
- Use: Word2Vec (fast, adequate)

Task: Semantic search
- Use: GloVe (better quality)

Task: With rare/misspelled words
- Use: FastText (only option)

Task: Multiple languages
- Use: FastText (better coverage)

Task: Production, speed critical
- Use: Word2Vec or FastText

Task: Accuracy most important
- Use: GloVe or contextual (BERT)

Task: Modern NLP system
- Use: Pre-trained contextual embeddings (BERT, GPT)
```

**Modern approach:**

```python
# For most tasks, static embeddings insufficient
# Use contextual embeddings instead:

from transformers import AutoTokenizer, AutoModel

tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
model = AutoModel.from_pretrained('bert-base-uncased')

# Get embeddings
text = "the bank account"
inputs = tokenizer(text, return_tensors='pt')
outputs = model(**inputs)
embeddings = outputs.last_hidden_state

# "account" embedding depends on "bank" context
# Much better than static embeddings!
```"

### Implementation Questions

**3. Implement a text preprocessing pipeline.**

*Good Answer:*
```python
import re
import string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import nltk

# Download required data
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')

class TextPreprocessor:
    def __init__(self, remove_stopwords=True, lemmatize=True):
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
    
    def lowercase(self, text):
        """Convert to lowercase"""
        return text.lower()
    
    def remove_urls(self, text):
        """Remove URLs"""
        pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        return re.sub(pattern, '', text)
    
    def remove_email(self, text):
        """Remove email addresses"""
        pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}'
        return re.sub(pattern, '', text)
    
    def remove_html_tags(self, text):
        """Remove HTML tags"""
        pattern = r'<.*?>'
        return re.sub(pattern, '', text)
    
    def expand_contractions(self, text):
        """Expand contractions"""
        contractions_dict = {
            "ain't": "am not",
            "aren't": "are not",
            "can't": "cannot",
            "could've": "could have",
            "couldn't": "could not",
            "didn't": "did not",
            "doesn't": "does not",
            "don't": "do not",
            "hadn't": "had not",
            "hasn't": "has not",
            "haven't": "have not",
            "he'd": "he would",
            "he'll": "he will",
            "he's": "he is",
            "how'd": "how did",
            "how'll": "how will",
            "how's": "how is",
            "i'd": "i would",
            "i'll": "i will",
            "i'm": "i am",
            "i've": "i have",
            "isn't": "is not",
            "it'd": "it would",
            "it'll": "it will",
            "it's": "it is",
            "let's": "let us",
            "shouldn't": "should not",
            "that's": "that is",
            "there's": "there is",
            "they'd": "they would",
            "they'll": "they will",
            "they're": "they are",
            "they've": "they have",
            "wasn't": "was not",
            "we'd": "we would",
            "we'll": "we will",
            "we're": "we are",
            "we've": "we have",
            "weren't": "were not",
            "what's": "what is",
            "won't": "will not",
            "wouldn't": "would not",
            "you'd": "you would",
            "you'll": "you will",
            "you're": "you are",
            "you've": "you have",
        }
        
        pattern = re.compile(r'\\b(' + '|'.join(contractions_dict.keys()) + r')\\b')
        return pattern.sub(lambda m: contractions_dict[m.group(0)], text)
    
    def remove_special_characters(self, text):
        """Remove special characters except spaces"""
        pattern = r'[^a-zA-Z0-9\\s]'
        return re.sub(pattern, '', text)
    
    def remove_numbers(self, text):
        """Remove numbers"""
        return re.sub(r'\\b\\d+\\b', '', text)
    
    def remove_extra_whitespace(self, text):
        """Remove extra whitespace"""
        return ' '.join(text.split())
    
    def tokenize(self, text):
        """Tokenize text"""
        return word_tokenize(text)
    
    def remove_stopwords_fn(self, tokens):
        """Remove stopwords"""
        if not self.remove_stopwords:
            return tokens
        return [token for token in tokens if token.lower() not in self.stop_words]
    
    def lemmatize_fn(self, tokens):
        """Lemmatize tokens"""
        if not self.lemmatize:
            return tokens
        return [self.lemmatizer.lemmatize(token) for token in tokens]
    
    def process(self, text):
        """Full preprocessing pipeline"""
        # Step 1: Remove URLs and emails
        text = self.remove_urls(text)
        text = self.remove_email(text)
        text = self.remove_html_tags(text)
        
        # Step 2: Lowercase
        text = self.lowercase(text)
        
        # Step 3: Expand contractions
        text = self.expand_contractions(text)
        
        # Step 4: Remove special characters
        text = self.remove_special_characters(text)
        
        # Step 5: Remove numbers
        text = self.remove_numbers(text)
        
        # Step 6: Remove extra whitespace
        text = self.remove_extra_whitespace(text)
        
        # Step 7: Tokenize
        tokens = self.tokenize(text)
        
        # Step 8: Remove stopwords
        tokens = self.remove_stopwords_fn(tokens)
        
        # Step 9: Lemmatize
        tokens = self.lemmatize_fn(tokens)
        
        return tokens

# Usage:
preprocessor = TextPreprocessor(remove_stopwords=True, lemmatize=True)

raw_text = """
Check out https://example.com for more info!
Contact me at john@example.com.
Dr. Smith earned his Ph.D. from MIT. He's the best!
The project costs $100,000 and will run for 2-3 years.
"""

processed = preprocessor.process(raw_text)
print(processed)
# Output: ['check', 'example.com', 'john@example.com', 'dr.', 'smith', 'earned', 
#          'ph.d.', 'mit', 'best', 'project', 'cost', 'run', 'year']
# (depends on settings)

# For different tasks:
# Task: Sentiment analysis (keep more)
prep_sentiment = TextPreprocessor(remove_stopwords=False, lemmatize=True)

# Task: Information retrieval (aggressive cleaning)
prep_retrieval = TextPreprocessor(remove_stopwords=True, lemmatize=True)

# Task: NER (keep most information)
prep_ner = TextPreprocessor(remove_stopwords=False, lemmatize=False)
```

**4. Implement Word2Vec from scratch and compare with gensim.**

*Good Answer:*
```python
import numpy as np
from nltk.tokenize import word_tokenize
from collections import defaultdict, Counter
import math

class Word2VecSkipGram:
    """Skip-gram model with negative sampling"""
    
    def __init__(self, vector_size=100, window=5, negative=5, min_count=5):
        self.vector_size = vector_size
        self.window = window
        self.negative = negative
        self.min_count = min_count
        self.word2idx = {}
        self.idx2word = {}
        self.word_vectors = None
        self.context_vectors = None
    
    def build_vocab(self, sentences):
        """Build vocabulary from sentences"""
        # Count word frequencies
        word_counts = Counter()
        for sentence in sentences:
            for word in sentence:
                word_counts[word] += 1
        
        # Filter by min_count
        vocab = [word for word, count in word_counts.items() if count >= self.min_count]
        
        # Create mappings
        self.word2idx = {word: idx for idx, word in enumerate(vocab)}
        self.idx2word = {idx: word for word, idx in self.word2idx.items()}
        
        vocab_size = len(self.word2idx)
        
        # Initialize vectors randomly
        self.word_vectors = np.random.randn(vocab_size, self.vector_size) / math.sqrt(self.vector_size)
        self.context_vectors = np.random.randn(vocab_size, self.vector_size) / math.sqrt(self.vector_size)
        
        # Compute negative sampling probabilities (unigram distribution)
        self.sampling_probs = np.zeros(vocab_size)
        for idx in range(vocab_size):
            word = self.idx2word[idx]
            # Probability proportional to frequency^0.75
            self.sampling_probs[idx] = word_counts[word] ** 0.75
        self.sampling_probs /= self.sampling_probs.sum()
    
    def negative_sampling(self, target_idx, num_negative=5):
        """Sample negative examples"""
        # Don't sample the target word itself
        negatives = []
        while len(negatives) < num_negative:
            neg_idx = np.random.choice(
                len(self.word2idx),
                p=self.sampling_probs
            )
            if neg_idx != target_idx:
                negatives.append(neg_idx)
        return negatives
    
    def train(self, sentences, epochs=5, lr=0.025):
        """Train with skip-gram and negative sampling"""
        
        self.build_vocab(sentences)
        
        for epoch in range(epochs):
            print(f"Epoch {epoch + 1}/{epochs}")
            loss = 0
            
            for sentence in sentences:
                # Convert words to indices
                indices = [self.word2idx[word] for word in sentence if word in self.word2idx]
                
                for i, target_idx in enumerate(indices):
                    # Define context window
                    start = max(0, i - self.window)
                    end = min(len(indices), i + self.window + 1)
                    
                    for j in range(start, end):
                        if i == j:
                            continue  # Skip target itself
                        
                        context_idx = indices[j]
                        
                        # Positive pair
                        target_vec = self.word_vectors[target_idx]
                        context_vec = self.context_vectors[context_idx]
                        
                        # Sigmoid(w · c)
                        dot_product = np.dot(target_vec, context_vec)
                        sigmoid_val = 1 / (1 + np.exp(-np.clip(dot_product, -500, 500)))
                        
                        # Gradient for positive pair (label = 1)
                        grad = (sigmoid_val - 1) * lr * context_vec
                        self.word_vectors[target_idx] -= grad
                        
                        grad_context = (sigmoid_val - 1) * lr * target_vec
                        self.context_vectors[context_idx] -= grad_context
                        
                        loss += -np.log(sigmoid_val + 1e-10)
                        
                        # Negative pairs (labels = 0)
                        negative_indices = self.negative_sampling(target_idx, self.negative)
                        
                        for neg_idx in negative_indices:
                            neg_vec = self.context_vectors[neg_idx]
                            
                            dot_product = np.dot(target_vec, neg_vec)
                            sigmoid_val = 1 / (1 + np.exp(-np.clip(dot_product, -500, 500)))
                            
                            # Gradient for negative pair (label = 0)
                            grad = sigmoid_val * lr * neg_vec
                            self.word_vectors[target_idx] -= grad
                            
                            grad_context = sigmoid_val * lr * target_vec
                            self.context_vectors[neg_idx] -= grad_context
                            
                            loss += -np.log(1 - sigmoid_val + 1e-10)
            
            print(f"Loss: {loss:.4f}")
    
    def get_vector(self, word):
        """Get word vector"""
        if word not in self.word2idx:
            raise KeyError(f"Word '{word}' not in vocabulary")
        idx = self.word2idx[word]
        return self.word_vectors[idx]
    
    def most_similar(self, word, topn=5):
        """Find most similar words"""
        target_vec = self.get_vector(word)
        
        # Compute similarities
        similarities = []
        for idx in range(len(self.word2idx)):
            if idx == self.word2idx[word]:
                continue
            
            other_vec = self.word_vectors[idx]
            # Cosine similarity
            sim = np.dot(target_vec, other_vec) / (
                np.linalg.norm(target_vec) * np.linalg.norm(other_vec) + 1e-10
            )
            similarities.append((self.idx2word[idx], sim))
        
        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:topn]

# Usage and comparison:
from gensim.models import Word2Vec as GensimWord2Vec

# Prepare data
sentences = [
    ['the', 'cat', 'sat', 'on', 'the', 'mat'],
    ['the', 'dog', 'ran', 'in', 'the', 'park'],
    ['cats', 'and', 'dogs', 'are', 'animals'],
]

# Our implementation
print("Training custom Word2Vec...")
our_model = Word2VecSkipGram(vector_size=100, window=2, negative=5)
our_model.train(sentences, epochs=10, lr=0.025)

print("\\nOur results:")
print("cat neighbors:", our_model.most_similar('cat', topn=3))

# Gensim implementation
print("\\nTraining Gensim Word2Vec...")
gensim_model = GensimWord2Vec(
    sentences=sentences,
    vector_size=100,
    window=2,
    negative=5,
    epochs=10,
    min_count=1,
    sg=1
)

print("Gensim results:")
print("cat neighbors:", gensim_model.wv.most_similar('cat', topn=3))

# Comparison:
# Our implementation: Educational, shows algorithm details
# Gensim: Production-ready, optimized, more features
```

---

## ✅ Best Practices

1. **Preprocessing Pipeline**
   - Lowercase for most tasks
   - Expand contractions (don't → do not)
   - Remove URLs, emails
   - Tokenize appropriately
   - Lemmatize or stem if needed
   - Task-specific choices

2. **Tokenization Strategy**
   - Word tokenization: Most tasks
   - Subword (BPE): Large models, multiple languages
   - Sentence tokenization: Multi-sentence tasks
   - Character: Morphology-heavy languages

3. **Embedding Selection**
   - Static embeddings: Fast, adequate for simple tasks
   - Word2Vec: Good baseline
   - GloVe: Better semantic quality
   - FastText: Rare/OOV words
   - Contextual: State-of-the-art performance

4. **Vocabulary Management**
   - Set min_count to avoid rare words
   - Keep OOV handling strategy
   - Monitor vocabulary size
   - Use subword tokens for large vocabularies

5. **Data Preparation**
   - Consistent preprocessing
   - Handle special cases (URLs, numbers, dates)
   - Preserve important information
   - Balance speed vs quality

6. **Testing & Validation**
   - Validate preprocessing doesn't destroy meaning
   - Compare different approaches
   - Measure impact on downstream task
   - Monitor information loss

7. **Efficiency**
   - Pre-tokenize if processing many documents
   - Cache embeddings
   - Use efficient vectorization (NumPy, PyTorch)
   - Consider spaCy for speed

---

## ✨ Key Takeaways

1. **Preprocessing** reduces noise, normalizes text for modeling

2. **Tokenization** breaks text into meaningful units (words, subwords)

3. **Word embeddings** convert words to vectors capturing semantic meaning

4. **Word2Vec** learns from local context using neural networks (fast)

5. **GloVe** incorporates global word co-occurrence statistics (better quality)

6. **FastText** handles rare words and morphology using subword n-grams

7. **Lemmatization** more accurate than stemming but slower

8. **Contextual embeddings** (BERT) provide context-dependent representations

9. **N-grams** capture word sequences and dependencies

10. **TF-IDF** weights terms by rarity and document importance

11. **Modern systems** use pre-trained contextual embeddings over static ones

12. **Task matters** - preprocessing choices depend on downstream task

---

[← Back to NLP](./README.md)
