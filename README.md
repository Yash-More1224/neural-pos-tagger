# INLP Assignment 2

## Overview

Every word in a sentence plays a grammatical role — noun, verb, adjective, and so on. **Part-of-speech (POS) tagging** is the task of automatically labelling each word in a sentence with its correct grammatical role. This project builds a neural POS tagger and studies how the quality of the underlying word representations affects tagging accuracy.

### Methodology

The pipeline has two stages: learning word representations, then using them to tag.

**Stage 1 — Word Embeddings (two from-scratch implementations + one pre-trained baseline)**

| Method | Implementation |
|---|---|
| **SVD** (`svd_embeddings.py`) | Builds a sparse word–word co-occurrence matrix over the Brown corpus with a distance-weighted context window of 5. PPMI reweighting is applied before truncated SVD (`scipy.sparse.linalg.svds`) reduces the matrix to 300-dimensional dense vectors. Words appearing fewer than 5 times are excluded. |
| **CBOW Word2Vec** (`word2vec.py`) | Trains a two-embedding-table neural model (`CBOWModel`, `nn.Embedding`) with noise-contrastive (negative sampling, k=5) loss and word subsampling (threshold 1e-3). Context vectors are the mean of the surrounding window embeddings; the model is trained with Adam (lr=0.025) for 5 epochs. |
| **GloVe** (baseline) | Pre-trained 300-d GloVe vectors (`glove-wiki-gigaword-300`) loaded via `gensim`, filtered down to the Brown corpus vocabulary to minimise memory footprint. |

**Stage 2 — POS Tagger (`pos_tagger.py`)**

Each token is represented by concatenating the embeddings of itself and its ±2 neighbours (context window = 2), yielding a 1 500-d input vector (5 × 300). Out-of-vocabulary and padding positions use a zero vector.

This fixed-size vector is fed into `POSTaggerMLP`, a two-hidden-layer feedforward network:

```
Linear(1500 → 512) → ReLU → Dropout(0.3)
→ Linear(512 → 256) → ReLU → Dropout(0.3)
→ Linear(256 → 12)
```

The 12 output classes correspond to the Universal POS tagset applied to the NLTK Brown corpus. The model is trained with cross-entropy loss and Adam optimisation, selecting the checkpoint with the best validation accuracy across 20 epochs. Final evaluation reports token-level accuracy and macro-averaged F1 on a held-out test set (80/10/10 split).

---

## Directory Structure

```
2024114004_A2/
├── embeddings/                  # Saved embedding files
│   ├── svd.pt                  # SVD embeddings
│   └── cbow.pt                 # CBOW embeddings
├── svd_embeddings.py           # SVD embedding implementation
├── word2vec.py                 # Word2Vec CBOW implementation
├── pos_tagger.py               # POS tagger with MLP
├── README.md                   # This file
└── report.pdf                  # Detailed analysis and results
```

## Requirements

```bash
pip install numpy scipy torch nltk scikit-learn gensim matplotlib seaborn tqdm
```

## Running the Code

#### 1. Train SVD Embeddings

```bash
python svd_embeddings.py
```

**Output:**
- `embeddings/svd.pt` - Saved SVD embeddings

#### 2. Train Word2Vec CBOW Embeddings

```bash
python word2vec.py
```

**Output:**
- `embeddings/cbow.pt` - Saved CBOW embeddings

#### 3. Run POS Tagging Experiments

```bash
python pos_tagger.py
```
**Output:**
- Confusion matrices saved to `results/confusion_matrix_*.png`
