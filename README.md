# GRU From Scratch for Text Generation

## Overview
This project implements a **Gated Recurrent Unit (GRU) neural network from scratch** using PyTorch tensors, without relying on high-level abstractions like `nn.GRU`.  
The model is trained on real-world **Amazon review text data** to learn sequential language patterns and generate coherent text.

The goal of this project was **deep understanding**, not speed or shortcuts:
- Build GRU internals manually
- Handle text preprocessing and embeddings
- Train a language model
- Generate text from learned representations

---

## Key Objectives
- Understand GRU internals at the mathematical and implementation level
- Learn how text is converted into numerical form for neural networks
- Train a sequence model on real textual data
- Generate meaningful text using the trained model

---

## Text Processing Pipeline

### 1. Text Preprocessing
Raw text is first cleaned and normalized:
- Converted to lowercase
- Special characters and punctuation removed
- Split into word-level tokens

This reduces vocabulary size and removes noise that does not help learning.

---

### 2. Vocabulary Construction
A vocabulary is built from all unique tokens in the dataset.

Each word is assigned:
- a unique integer index (`token_to_idx`)
- a reverse mapping for decoding predictions (`idx_to_token`)

This step converts language into a numerical space usable by neural networks.

---

### 3. Text to Index Conversion
Each review is converted into a sequence of integers using the vocabulary mapping.


At this stage, text has no semantic meaning yet, only identifiers.

---

### 4. Input–Target Pair Creation
To train a language model, a **sliding window** approach is used.

For a sequence length `T`:
- Input: words `[t₁, t₂, ..., t_T]`
- Target: words `[t₂, t₃, ..., t_{T+1}]`

This teaches the model to predict the **next word at every time step**.

---

## Embedding Layer

Instead of one-hot encoding, a **trainable embedding matrix** is used.

- Shape: `(vocab_size, embedding_dim)`
- Each word index maps to a dense vector
- Embeddings are learned during training via backpropagation

Embeddings allow:
- semantic similarity between words
- lower dimensional input
- efficient and meaningful representations

---

## GRU Architecture (From Scratch)

The GRU is implemented manually using the following components:

### 1. Update Gate
Controls how much of the previous hidden state is retained.

---

### 2. Reset Gate
Controls how much past information is used when computing new memory.


---

### 3. Candidate Hidden State
Computes new candidate memory using gated past information.

---

### 4. Hidden State Update
Blends old memory with new candidate memory.

---

### 5. Output Layer
Maps the hidden state to vocabulary logits for next-word prediction.

---

## Training Procedure

- Loss function: **CrossEntropyLoss**
- Optimization: Manual **Stochastic Gradient Descent**
- Backpropagation Through Time (handled automatically by PyTorch)
- Hidden state detached between sequences to prevent graph explosion
- Training performed on increasing dataset sizes to validate learning

Loss steadily decreased across epochs, confirming correct gradient flow and model learning.

---

## Text Generation

After training, the model is used to generate text:

1. A prefix sentence initializes the hidden state
2. The model predicts the next word
3. The predicted word is fed back as input
4. This process repeats to generate a full sequence

Example output:

"this is such a great product for my parents it"

This demonstrates that the model learned:
- word ordering
- sentiment patterns
- review-style language structure

---

## Results and Observations
- The model successfully learned language patterns from a small dataset
- Generated text is grammatically coherent and contextually relevant
- Embeddings played a critical role in semantic learning
- GRU gates effectively controlled memory and information flow

---

## Key Learnings
- RNNs are fundamentally sequential models with explicit time dependencies
- GRU gates solve vanishing gradient issues without LSTM complexity
- Embeddings are essential for meaningful NLP models
- Training from scratch builds strong intuition for modern architectures

---

## Conclusion
This project demonstrates a complete **from-scratch implementation of a GRU-based language model**, trained on real textual data and capable of generating coherent text.  
It provides a strong foundation for understanding advanced NLP models such as LSTMs and Transformers.

---

## Future Improvements
- Mini-batch training
- Gradient clipping
- Temperature-based sampling
- Sentiment classification instead of generation
- Transition to Transformer architectures


