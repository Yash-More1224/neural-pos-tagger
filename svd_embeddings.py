"""
SVD-based Word Embeddings
Implements word embeddings using co-occurrence matrix and SVD decomposition.
"""

import numpy as np
import torch
import nltk
from nltk.corpus import brown
from collections import defaultdict
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import svds
import pickle
import os

# Download required NLTK data
try:
    nltk.data.find('corpora/brown')
except LookupError:
    nltk.download('brown')


class SVDEmbeddings:
    """
    SVD-based word embeddings using co-occurrence matrix.
    
    Hyperparameters:
    - context_window: 5 (captures both local and broader context)
    - embedding_dim: 300 (standard dimension for word embeddings)
    - min_count: 5 (filters rare words to reduce noise)
    - weighting: PPMI (Positive Pointwise Mutual Information)
    """
    
    def __init__(self, context_window=5, embedding_dim=300, min_count=5):
        self.context_window = context_window
        self.embedding_dim = embedding_dim
        self.min_count = min_count
        self.word2idx = {}
        self.idx2word = {}
        self.embeddings = None
        
    def build_vocabulary(self, sentences):
        """Build vocabulary from sentences, filtering by min_count."""
        word_counts = defaultdict(int)
        
        # Count word frequencies
        for sent in sentences:
            for word in sent:
                word_counts[word.lower()] = word_counts[word.lower()] + 1
        
        # Filter by min_count and build word2idx
        vocab = [word for word, count in word_counts.items() if count >= self.min_count]
        self.word2idx = {word: idx for idx, word in enumerate(vocab)}
        self.idx2word = {idx: word for word, idx in self.word2idx.items()}
        
        print(f"Vocabulary size: {len(self.word2idx)}")
        return len(self.word2idx)
    
    def build_cooccurrence_matrix(self, sentences):
        
        vocab_size = len(self.word2idx)
        # stores the co-occurrence counts in a sparse format efficiently, since most word pairs will not co-occur frequently
        cooc_matrix = lil_matrix((vocab_size, vocab_size), dtype=np.float32) 
        
        print("Building co-occurrence matrix...")
        for sent_idx, sent in enumerate(sentences):
            if sent_idx % 5000 == 0:
                print(f"Processed {sent_idx}/{len(sentences)} sentences")
            
            sent_lower = [word.lower() for word in sent] # convert sent to lowercase 
            
            for i, target_word in enumerate(sent_lower):
                if target_word not in self.word2idx:
                    continue
                
                target_idx = self.word2idx[target_word]
                
                # Look at context window
                start = max(0, i - self.context_window)
                end = min(len(sent_lower), i + self.context_window + 1) # +1 because end index is exclusive in range()
                
                for j in range(start, end):
                    if i == j:
                        continue
                    
                    context_word = sent_lower[j]
                    if context_word not in self.word2idx:
                        continue
                    
                    context_idx = self.word2idx[context_word]
                    # Weight by distance
                    distance = abs(i - j)
                    cooc_matrix[target_idx, context_idx] += 1.0 / distance
        
        return cooc_matrix.tocsr() # Convert to Compressed Sparse Row format for efficient arithmetic operations and slicing
    
    def apply_ppmi(self, cooc_matrix):
        """Apply Positive Pointwise Mutual Information weighting."""
        print("Applying PPMI weighting...")
        
        # Calculate probabilities
        word_counts = np.array(cooc_matrix.sum(axis=1)).flatten() # axis=1 : change this axis as we want to sum over rows (target words) to get total counts for each word, and flatten to convert from 2D array to 1D array
        # we get shape (vocab_size, 1) from sum(axis=1), and flatten() converts it to shape (vocab_size,)
        total_count = word_counts.sum()
        
        ppmi_matrix = cooc_matrix.copy().tolil() # list of lists format for efficient construction of sparse matrix, since we will be updating individual entries based on the PPMI calculation
        
        for i in range(cooc_matrix.shape[0]): # iterate over each target word (row in co-occurrence matrix)
            if i % 1000 == 0:
                print(f"PPMI: {i}/{cooc_matrix.shape[0]}")
            
            for j in cooc_matrix[i].nonzero()[1]:
                p_ij = cooc_matrix[i, j] / total_count
                p_i = word_counts[i] / total_count
                p_j = word_counts[j] / total_count
                
                pmi = np.log2(p_ij / (p_i * p_j))
                ppmi_matrix[i, j] = max(0, pmi)
        
        return ppmi_matrix.tocsr()
    
    def train(self, sentences):
        
        print("Training SVD embeddings...")
        
        # Build vocabulary
        vocab_size = self.build_vocabulary(sentences)
        
        # Build co-occurrence matrix
        cooc_matrix = self.build_cooccurrence_matrix(sentences)
        
        # Apply PPMI weighting
        ppmi_matrix = self.apply_ppmi(cooc_matrix)
        
        # Apply SVD
        print(f"Applying SVD with dimension {self.embedding_dim}...")

        U, Sigma, VT = svds(ppmi_matrix, k=self.embedding_dim)
        
        # Use U * sqrt(Sigma) as embeddings
        self.embeddings = U @ np.diag(np.sqrt(Sigma))
        
        print(f"Embeddings shape: {self.embeddings.shape}")
        
    def get_embedding(self, word):
        
        word = word.lower()
        if word in self.word2idx:
            return self.embeddings[self.word2idx[word]]
        return None
    
    def save(self, filepath):
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        save_dict = {
            'embeddings': torch.FloatTensor(self.embeddings),
            'word2idx': self.word2idx,
            'idx2word': self.idx2word,
            'context_window': self.context_window,
            'embedding_dim': self.embedding_dim,
            'min_count': self.min_count
        }
        
        torch.save(save_dict, filepath)
        print(f"Saved embeddings to {filepath}")
    
    def load(self, filepath):
        
        save_dict = torch.load(filepath)
        
        self.embeddings = save_dict['embeddings'].numpy()
        self.word2idx = save_dict['word2idx']
        self.idx2word = save_dict['idx2word']
        self.context_window = save_dict['context_window']
        self.embedding_dim = save_dict['embedding_dim']
        self.min_count = save_dict['min_count']
        
        print(f"Loaded embeddings from {filepath}")


def cosine_similarity(vec1, vec2):
    
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))


def analogy_test(model, word_a, word_b, word_c, top_k=5):

    vec_a = model.get_embedding(word_a)
    vec_b = model.get_embedding(word_b)
    vec_c = model.get_embedding(word_c)
    
    if vec_a is None or vec_b is None or vec_c is None:
        print(f"One or more words not in vocabulary: {word_a}, {word_b}, {word_c}")
        return []
    
    # Calculate target vector: vec(B) - vec(A) + vec(C)
    target_vec = vec_b - vec_a + vec_c
    
    # Find closest words
    similarities = []
    for word, idx in model.word2idx.items():
        if word in [word_a.lower(), word_b.lower(), word_c.lower()]:
            continue
        
        vec = model.embeddings[idx]
        sim = cosine_similarity(target_vec, vec)
        similarities.append((word, sim))
    
    # Sort by similarity
    similarities.sort(key=lambda x: x[1], reverse=True)
    
    return similarities[:top_k]


def main():
    
    print("Loading Brown corpus...")
    sentences = brown.sents()
    print(f"Total sentences: {len(sentences)}")
    
    # Train SVD embeddings
    model = SVDEmbeddings(context_window=5, embedding_dim=300, min_count=5)
    model.train(sentences)
    
    # Save embeddings
    model.save('embeddings/svd.pt')
    
    # Test analogies
    print("Testing Analogies:")
    
    analogies = [
        ("Paris", "France", "Delhi"),
        ("King", "Man", "Queen"),
        ("Swim", "Swimming", "Run")
    ]
    
    for word_a, word_b, word_c in analogies:
        print(f"\n{word_a} : {word_b} :: {word_c} : ?")
        results = analogy_test(model, word_a, word_b, word_c, top_k=5)
        for i, (word, sim) in enumerate(results, 1):
            print(f"  {i}. {word} (similarity: {sim:.4f})")


if __name__ == "__main__":
    main()
