import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import nltk
from nltk.corpus import brown
from collections import defaultdict
import random
import os


try:
    nltk.data.find('corpora/brown')
except LookupError:
    nltk.download('brown')


class CBOWDataset(Dataset):
    
    def __init__(self, sentences, word2idx, idx2word, context_window=5, 
                 negative_samples=5, subsample_threshold=1e-3):
        self.word2idx = word2idx
        self.idx2word = idx2word
        self.context_window = context_window
        self.negative_samples = negative_samples
        self.vocab_size = len(word2idx)
        
        # Calculate word frequencies for subsampling
        word_counts = defaultdict(int)
        for sent in sentences:
            for word in sent:
                if word.lower() in word2idx:
                    word_counts[word.lower()] += 1
        
        total_words = sum(word_counts.values())
        self.word_freq = {word: count / total_words for word, count in word_counts.items()}
        
        # Calculate subsampling probabilities
        self.subsample_prob = {}
        for word, freq in self.word_freq.items():
            self.subsample_prob[word] = 1 - np.sqrt(subsample_threshold / freq)
        
        # Build training pairs
        self.training_pairs = []
        
        for sent_idx, sent in enumerate(sentences):
            
            sent_lower = [word.lower() for word in sent if word.lower() in word2idx]
            
            # Apply subsampling
            sent_filtered = []
            for word in sent_lower:
                if random.random() > self.subsample_prob.get(word, 0):
                    sent_filtered.append(word)
            
            # Create context-target pairs
            for i, target_word in enumerate(sent_filtered):
                context = []
                start = max(0, i - context_window)
                end = min(len(sent_filtered), i + context_window + 1)
                
                for j in range(start, end):
                    if i != j:
                        context.append(self.word2idx[sent_filtered[j]])
                
                if len(context) > 0:
                    target_idx = self.word2idx[target_word]
                    self.training_pairs.append((context, target_idx))
        
        print(f"  Training pairs built: {len(self.training_pairs)}")
        
        # Prepare negative sampling distribution (unigram^0.75)
        freq_array = np.zeros(self.vocab_size)
        for word, idx in word2idx.items():
            freq_array[idx] = word_counts.get(word, 1)
        
        self.sampling_weights = np.power(freq_array, 0.75)
        self.sampling_weights /= self.sampling_weights.sum()
    
    def __len__(self):
        return len(self.training_pairs)
    
    def __getitem__(self, idx):
        context, target = self.training_pairs[idx]
        
        # Pad context to fixed size
        context_padded = context + [0] * (2 * self.context_window - len(context))
        context_padded = context_padded[:2 * self.context_window]
        
        # Sample negative examples
        negative_samples = []
        while len(negative_samples) < self.negative_samples:
            neg = np.random.choice(self.vocab_size, p=self.sampling_weights)
            if neg != target:
                negative_samples.append(neg)
        
        return (torch.LongTensor(context_padded), 
                torch.LongTensor([len(context)]),
                torch.LongTensor([target]), 
                torch.LongTensor(negative_samples))


class CBOWModel(nn.Module):
    
    def __init__(self, vocab_size, embedding_dim=300):
        super(CBOWModel, self).__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        
        # Input and output embeddings
        self.in_embeddings = nn.Embedding(vocab_size, embedding_dim)
        self.out_embeddings = nn.Embedding(vocab_size, embedding_dim)
        
        # Initialize embeddings
        self.in_embeddings.weight.data.uniform_(-0.5/embedding_dim, 0.5/embedding_dim)
        self.out_embeddings.weight.data.uniform_(-0.5/embedding_dim, 0.5/embedding_dim)
    
    def forward(self, context, context_len, target, negative_samples):
        # context: Context word indices [batch_size, context_window*2]
        # context_len: Actual length of context [batch_size, 1]
        # target: Target word index [batch_size, 1]
        # negative_samples: Negative sample indices [batch_size, negative_samples]
        batch_size = context.size(0)
        
        # Get context embeddings and average them
        context_embeds = self.in_embeddings(context)  # [batch_size, context_size, embed_dim]
        context_len = context_len.unsqueeze(2).float()  # [batch_size, 1, 1]
        context_vec = context_embeds.sum(dim=1) / context_len.squeeze(2)  # [batch_size, embed_dim]
        
        # Positive sample
        target_embeds = self.out_embeddings(target.squeeze(1))  # [batch_size, embed_dim]
        pos_score = torch.sum(context_vec * target_embeds, dim=1)  # [batch_size]
        pos_loss = -torch.log(torch.sigmoid(pos_score))
        
        # Negative samples
        neg_embeds = self.out_embeddings(negative_samples)  # [batch_size, neg_samples, embed_dim]
        neg_score = torch.bmm(neg_embeds, context_vec.unsqueeze(2)).squeeze(2)  # [batch_size, neg_samples]
        neg_loss = -torch.log(torch.sigmoid(-neg_score)).sum(dim=1)  # [batch_size]
        
        # Total loss
        loss = (pos_loss + neg_loss).mean()
        
        return loss
    
    def get_embedding(self, word_idx):
        """Get embedding for a word index."""
        return self.in_embeddings.weight[word_idx].detach().cpu().numpy()


class Word2VecCBOW:
    
    def __init__(self, embedding_dim=300, context_window=5, min_count=5,
                 negative_samples=5, subsample_threshold=1e-3, 
                 learning_rate=0.025, epochs=5, batch_size=512):
        self.embedding_dim = embedding_dim
        self.context_window = context_window
        self.min_count = min_count
        self.negative_samples = negative_samples
        self.subsample_threshold = subsample_threshold
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        
        self.word2idx = {}
        self.idx2word = {}
        self.model = None
        
    def build_vocabulary(self, sentences):
        word_counts = defaultdict(int)
        
        for sent in sentences:
            for word in sent:
                word_counts[word.lower()] += 1
        
        # Filter by min_count
        vocab = ['<PAD>'] + [word for word, count in word_counts.items() if count >= self.min_count]
        self.word2idx = {word: idx for idx, word in enumerate(vocab)}
        self.idx2word = {idx: word for word, idx in self.word2idx.items()}
        
        print(f"Vocabulary size: {len(self.word2idx)}")
        return len(self.word2idx)
    
    def train(self, sentences):
        print("Training Word2Vec CBOW...")
        
        # Build vocabulary
        vocab_size = self.build_vocabulary(sentences)
        
        # Create dataset
        dataset = CBOWDataset(sentences, self.word2idx, self.idx2word,
                             self.context_window, self.negative_samples,
                             self.subsample_threshold)
        
        dataloader = DataLoader(dataset, batch_size=self.batch_size, 
                               shuffle=True, num_workers=0)
        
        # Initialize model
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {device}")
        
        self.model = CBOWModel(vocab_size, self.embedding_dim).to(device)
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        
        # Training loop
        for epoch in range(self.epochs):
            total_loss = 0
            self.model.train()
            
            for context, context_len, target, negative_samples in dataloader:
                context = context.to(device)
                context_len = context_len.to(device)
                target = target.to(device)
                negative_samples = negative_samples.to(device)
                
                optimizer.zero_grad()
                loss = self.model(context, context_len, target, negative_samples)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            avg_loss = total_loss / len(dataloader)
            print(f"Epoch [{epoch+1}/{self.epochs}]  Loss: {avg_loss:.4f}")
    
    def get_embedding(self, word):
        word = word.lower()
        if word in self.word2idx:
            idx = self.word2idx[word]
            return self.model.get_embedding(idx)
        return None
    
    def save(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        save_dict = {
            'embeddings': self.model.in_embeddings.weight.detach().cpu(),
            'word2idx': self.word2idx,
            'idx2word': self.idx2word,
            'embedding_dim': self.embedding_dim,
            'context_window': self.context_window,
            'min_count': self.min_count
        }
        
        torch.save(save_dict, filepath)
        print(f"Saved embeddings to {filepath}")
    
    def load(self, filepath):
        save_dict = torch.load(filepath)
        
        embeddings = save_dict['embeddings']
        self.word2idx = save_dict['word2idx']
        self.idx2word = save_dict['idx2word']
        self.embedding_dim = save_dict['embedding_dim']
        self.context_window = save_dict['context_window']
        self.min_count = save_dict['min_count']
        
        vocab_size = len(self.word2idx)
        self.model = CBOWModel(vocab_size, self.embedding_dim)
        self.model.in_embeddings.weight.data = embeddings
        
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
    
    # Calculate target vector
    target_vec = vec_b - vec_a + vec_c
    
    # Find closest words
    similarities = []
    for word, idx in model.word2idx.items():
        if word in [word_a.lower(), word_b.lower(), word_c.lower(), '<PAD>']:
            continue
        
        vec = model.get_embedding(word)
        if vec is not None:
            sim = cosine_similarity(target_vec, vec)
            similarities.append((word, sim))
    
    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:top_k]


def main():
    print("Loading Brown corpus...")
    sentences = brown.sents()
    print(f"Total sentences: {len(sentences)}")
    
    # Train CBOW model
    model = Word2VecCBOW(
        embedding_dim=300,
        context_window=5,
        min_count=5,
        negative_samples=5,
        subsample_threshold=1e-3,
        learning_rate=0.001,
        epochs=5,
        batch_size=512
    )
    
    model.train(sentences)
    model.save('embeddings/cbow.pt')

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
