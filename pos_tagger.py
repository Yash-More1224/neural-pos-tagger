import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import nltk
from nltk.corpus import brown
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import gensim.downloader as api
import random
import os
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns

# Download required NLTK data
try:
    nltk.data.find('corpora/brown')
except LookupError:
    nltk.download('brown')


class POSDataset(Dataset):

    def __init__(self, sentences, embeddings, word2idx, tag2idx, context_window=2):
        self.embeddings = embeddings
        self.word2idx = word2idx
        self.tag2idx = tag2idx
        self.context_window = context_window
        self.embedding_dim = embeddings.shape[1]
        self.pad_idx = word2idx.get('<PAD>', 0)
        
        # Store (context_word_indices, tag_idx) — tiny footprint vs pre-computed vectors
        self.examples = []
        
        total_tokens = 0
        oov_count = 0
        
        for sent in sentences:
            words = [word.lower() for word, tag in sent]
            tags = [tag for word, tag in sent]
            total_tokens += len(words)
            
            for i in range(len(words)):
                # Track OOV at center (target) position
                if word2idx.get(words[i], None) is None:
                    oov_count += 1
                
                context_indices = []
                for j in range(i - context_window, i + context_window + 1):
                    if j < 0 or j >= len(words):
                        context_indices.append(self.pad_idx)
                    else:
                        context_indices.append(word2idx.get(words[j], self.pad_idx))
                
                tag_idx = tag2idx[tags[i]]
                self.examples.append((context_indices, tag_idx))
        
        oov_rate = 100.0 * oov_count / total_tokens if total_tokens > 0 else 0.0
        print(f"  OOV stats: {oov_count}/{total_tokens} tokens are OOV ({oov_rate:.2f}%)")
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        context_indices, tag_idx = self.examples[idx]
        # Look up embeddings on the fly — no pre-computed matrix stored
        context_vec = np.concatenate([self.embeddings[i] for i in context_indices])
        return torch.FloatTensor(context_vec), torch.LongTensor([tag_idx])



class POSTaggerMLP(nn.Module):
    
    def __init__(self, input_dim, hidden_dim1=512, hidden_dim2=256, 
                 num_classes=12, dropout=0.3):
        super(POSTaggerMLP, self).__init__()
        
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim2, num_classes)
        )
    
    def forward(self, x):
        return self.network(x)


def load_embeddings(embedding_type='svd'):
    if embedding_type == 'svd':
        print("Loading SVD embeddings...")
        save_dict = torch.load('embeddings/svd.pt')
        embeddings = save_dict['embeddings'].numpy()
        word2idx = save_dict['word2idx']
        
        # Add PAD token if not present
        if '<PAD>' not in word2idx:
            pad_idx = len(word2idx)
            word2idx['<PAD>'] = pad_idx
            pad_embed = np.zeros((1, embeddings.shape[1]))
            embeddings = np.vstack([embeddings, pad_embed])
        
        return embeddings, word2idx
    
    elif embedding_type == 'cbow':
        print("Loading CBOW embeddings...")
        save_dict = torch.load('embeddings/cbow.pt')
        embeddings = save_dict['embeddings'].numpy()
        word2idx = save_dict['word2idx']
        return embeddings, word2idx
    
    elif embedding_type == 'glove':
        print("Loading GloVe embeddings...")
        glove_model = api.load('glove-wiki-gigaword-300')
        
        # Only keep GloVe vectors for words in the Brown corpus
        # This reduces ~400K vocab to ~50K, saving ~420MB of RAM
        print("Filtering GloVe to Brown corpus vocabulary...")
        brown_words = set()
        for sent in brown.sents():
            for word in sent:
                brown_words.add(word.lower())
        
        word2idx = {'<PAD>': 0}
        embeddings_list = [np.zeros(300)]  # PAD embedding
        
        for word in brown_words:
            if word in glove_model:
                word2idx[word] = len(word2idx)
                embeddings_list.append(glove_model[word])
        
        embeddings = np.array(embeddings_list, dtype=np.float32)
        print(f"GloVe vocabulary (Brown-filtered): {len(word2idx)} words")
        
        # Free gensim model from RAM immediately
        del glove_model
        import gc; gc.collect()
        
        return embeddings, word2idx
    
    else:
        raise ValueError(f"Unknown embedding type: {embedding_type}")


def prepare_data():
    print("Loading Brown corpus with universal tagset...")
    tagged_sents = list(brown.tagged_sents(tagset='universal'))
    
    # Build tag vocabulary
    tags = set()
    for sent in tagged_sents:
        for word, tag in sent:
            tags.add(tag)
    
    tag2idx = {tag: idx for idx, tag in enumerate(sorted(tags))}
    idx2tag = {idx: tag for tag, idx in tag2idx.items()}
    
    print(f"Total sentences: {len(tagged_sents)}")
    print(f"Number of tags: {len(tag2idx)}")
    print(f"Tags: {sorted(tags)}")
    
    # Shuffle and split
    random.seed(42)
    random.shuffle(tagged_sents)
    
    n = len(tagged_sents)
    train_size = int(0.8 * n)
    val_size = int(0.1 * n)
    
    train_data = tagged_sents[:train_size]
    val_data = tagged_sents[train_size:train_size + val_size]
    test_data = tagged_sents[train_size + val_size:]
    
    print(f"Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")
    
    return train_data, val_data, test_data, tag2idx, idx2tag


def train_model(train_data, val_data, embeddings, word2idx, tag2idx, 
                context_window=2, epochs=20, batch_size=256, learning_rate=0.001):
    embedding_dim_info = embeddings.shape[1]
    input_dim_info = embedding_dim_info * (2 * context_window + 1)

    print("Creating datasets...")
    train_dataset = POSDataset(train_data, embeddings, word2idx, tag2idx, context_window)
    val_dataset = POSDataset(val_data, embeddings, word2idx, tag2idx, context_window)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    # Initialize model
    embedding_dim = embeddings.shape[1]
    input_dim = embedding_dim * (2 * context_window + 1)
    num_classes = len(tag2idx)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = POSTaggerMLP(input_dim, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Training loop
    best_val_acc = 0
    best_model_state = None
    import time
    epoch_start = time.time()
    LOG_EVERY = 5  # print every 5 epochs (~15 min on CPU)
    
    for epoch in range(epochs):
        # Train
        model.train()
        train_loss = 0
        
        for context, tags in train_loader:
            context = context.to(device)
            tags = tags.squeeze(1).to(device)
            
            optimizer.zero_grad()
            outputs = model(context)
            loss = criterion(outputs, tags)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        # Validate
        model.eval()
        val_preds = []
        val_true = []
        
        with torch.no_grad():
            for context, tags in val_loader:
                context = context.to(device)
                tags = tags.squeeze(1)
                
                outputs = model(context)
                preds = torch.argmax(outputs, dim=1).cpu()
                
                val_preds.extend(preds.numpy())
                val_true.extend(tags.numpy())
        
        val_acc = accuracy_score(val_true, val_preds)
        avg_train_loss = train_loss / len(train_loader)
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
        
        # Log every LOG_EVERY epochs
        if (epoch + 1) % LOG_EVERY == 0 or epoch == 0:
            elapsed = (time.time() - epoch_start) / 60
            print(f"  Epoch [{epoch+1}/{epochs}]  Loss: {avg_train_loss:.4f}  Val Acc: {val_acc:.4f}  ({elapsed:.1f} min elapsed)")
    
    # Load best model
    model.load_state_dict(best_model_state)
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    
    return model


def evaluate_model(model, test_data, embeddings, word2idx, tag2idx, idx2tag, context_window=2):
    print("Evaluating on test set...")
    
    test_dataset = POSDataset(test_data, embeddings, word2idx, tag2idx, context_window)
    test_loader = DataLoader(test_dataset, batch_size=256)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()
    
    all_preds = []
    all_true = []
    
    with torch.no_grad():
        for context, tags in test_loader:
            context = context.to(device)
            tags = tags.squeeze(1)
            
            outputs = model(context)
            preds = torch.argmax(outputs, dim=1).cpu()
            
            all_preds.extend(preds.numpy())
            all_true.extend(tags.numpy())
    
    # Calculate metrics
    accuracy = accuracy_score(all_true, all_preds)
    f1 = f1_score(all_true, all_preds, average='macro')
    f1_per_class = f1_score(all_true, all_preds, average=None)
    
    print(f"\nTest Accuracy: {accuracy:.4f}")
    print(f"Test Macro-F1: {f1:.4f}")
    print("Per-class F1:")
    for i, score in enumerate(f1_per_class):
        print(f"  {idx2tag[i]:10s}: {score:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(all_true, all_preds)
    
    return accuracy, f1, cm, all_preds, all_true


def plot_confusion_matrix(cm, idx2tag, embedding_type):
    plt.figure(figsize=(12, 10))
    
    tags = [idx2tag[i] for i in range(len(idx2tag))]
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=tags, yticklabels=tags)
    
    plt.title(f'Confusion Matrix - {embedding_type.upper()} Embeddings')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    os.makedirs('results', exist_ok=True)
    plt.savefig(f'results/confusion_matrix_{embedding_type}.png', dpi=300, bbox_inches='tight')
    print(f"Saved confusion matrix to results/confusion_matrix_{embedding_type}.png")
    plt.close()


def cosine_similarity(vec1, vec2):
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))


def analogy_test(embeddings, word2idx, word_a, word_b, word_c, top_k=5):
    word_a, word_b, word_c = word_a.lower(), word_b.lower(), word_c.lower()
    
    if word_a not in word2idx or word_b not in word2idx or word_c not in word2idx:
        return []
    
    vec_a = embeddings[word2idx[word_a]]
    vec_b = embeddings[word2idx[word_b]]
    vec_c = embeddings[word2idx[word_c]]
    
    target_vec = vec_b - vec_a + vec_c
    
    # Find closest words
    similarities = []
    for word, idx in word2idx.items():
        if word in [word_a, word_b, word_c, '<PAD>']:
            continue
        
        vec = embeddings[idx]
        sim = cosine_similarity(target_vec, vec)
        similarities.append((word, sim))
    
    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:top_k]


def bias_check(embeddings, word2idx):
    print("Checking for Bias in embeddings...")
    
    professions = ['doctor', 'nurse', 'homemaker']
    genders = ['man', 'woman']
    
    results = {}
    
    for profession in professions:
        if profession not in word2idx:
            print(f"{profession} not in vocabulary")
            continue
        
        prof_vec = embeddings[word2idx[profession]]
        
        print(f"\n{profession.upper()}:")
        for gender in genders:
            if gender not in word2idx:
                print(f"  {gender} not in vocabulary")
                continue
            
            gender_vec = embeddings[word2idx[gender]]
            sim = cosine_similarity(prof_vec, gender_vec)
            print(f"  cos({profession}, {gender}) = {sim:.4f}")
            
            if profession not in results:
                results[profession] = {}
            results[profession][gender] = sim
    
    return results


def error_analysis(model, test_data, embeddings, word2idx, tag2idx, idx2tag, context_window=2):
    print("Performing error analysis on test set...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()
    
    # Define test sentences (5 tough, 5 moderate)
    test_sentences = [
        # Tough sentences (ambiguous words, rare constructions)
        [("They", "PRON"), ("can", "VERB"), ("can", "NOUN"), ("cans", "NOUN"), (".", ".")],
        [("The", "DET"), ("bear", "NOUN"), ("could", "VERB"), ("not", "ADV"), ("bear", "VERB"), ("it", "PRON"), (".", ".")],
        [("Flying", "VERB"), ("planes", "NOUN"), ("can", "VERB"), ("be", "VERB"), ("dangerous", "ADJ"), (".", ".")],
        [("Time", "NOUN"), ("flies", "VERB"), ("like", "ADP"), ("an", "DET"), ("arrow", "NOUN"), (".", ".")],
        [("The", "DET"), ("old", "ADJ"), ("man", "NOUN"), ("the", "DET"), ("boat", "NOUN"), (".", ".")],
        
        # Moderate difficulty
        [("She", "PRON"), ("will", "VERB"), ("will", "VERB"), ("her", "DET"), ("property", "NOUN"), (".", ".")],
        [("I", "PRON"), ("saw", "VERB"), ("her", "DET"), ("duck", "NOUN"), (".", ".")],
        [("The", "DET"), ("complex", "ADJ"), ("houses", "NOUN"), ("married", "VERB"), ("soldiers", "NOUN"), (".", ".")],
        [("He", "PRON"), ("used", "VERB"), ("to", "PRT"), ("work", "VERB"), ("here", "ADV"), (".", ".")],
        [("They", "PRON"), ("are", "VERB"), ("looking", "VERB"), ("glasses", "NOUN"), (".", ".")],
    ]
    
    results = []
    
    for sent_idx, sent in enumerate(test_sentences, 1):
        words = [word.lower() for word, tag in sent]
        true_tags = [tag for word, tag in sent]
        pred_tags = []
        
        for i in range(len(words)):
            # Get context
            context = []
            for j in range(i - context_window, i + context_window + 1):
                if j < 0 or j >= len(words):
                    context.append('<PAD>')
                else:
                    context.append(words[j])
            
            # Get embeddings
            context_embeds = []
            embedding_dim = embeddings.shape[1]
            for word in context:
                if word in word2idx:
                    idx = word2idx[word]
                    context_embeds.append(embeddings[idx])
                else:
                    context_embeds.append(np.zeros(embedding_dim))
            
            context_vec = np.concatenate(context_embeds)
            context_tensor = torch.FloatTensor(context_vec).unsqueeze(0).to(device)
            
            with torch.no_grad():
                output = model(context_tensor)
                pred_idx = torch.argmax(output, dim=1).item()
                pred_tags.append(idx2tag[pred_idx])
        
        # Check errors
        errors = []
        for i, (word, true_tag, pred_tag) in enumerate(zip(words, true_tags, pred_tags)):
            if true_tag != pred_tag:
                errors.append((i, word, true_tag, pred_tag))
        
        results.append({
            'sentence': ' '.join(words),
            'true_tags': true_tags,
            'pred_tags': pred_tags,
            'errors': errors
        })
        
        # Print results
        difficulty = "TOUGH" if sent_idx <= 5 else "MODERATE"
        print(f"\n{difficulty} Sentence {sent_idx}:")
        print(f"Sentence: {' '.join(words)}")
        print(f"True tags: {' '.join(true_tags)}")
        print(f"Pred tags: {' '.join(pred_tags)}")
        
        if errors:
            print(f"Errors ({len(errors)}):")
            for idx, word, true_tag, pred_tag in errors:
                print(f"  - '{word}' at position {idx}: predicted {pred_tag}, expected {true_tag}")
        else:
            print("No errors!")
    
    return results


def run_experiment(embedding_type='svd'):
    # Run complete experiment for one embedding type
    print(f"Experiment with {embedding_type.upper()} embeddings")
    
    # Load embeddings
    embeddings, word2idx = load_embeddings(embedding_type)
    
    # Prepare data
    train_data, val_data, test_data, tag2idx, idx2tag = prepare_data()
    
    # Run analogy tests
    print("Analogy Tests:")
    
    analogies = [
        ("Paris", "France", "Delhi"),
        ("King", "Man", "Queen"),
        ("Swim", "Swimming", "Run")
    ]
    
    analogy_results = {}
    for word_a, word_b, word_c in analogies:
        print(f"\n{word_a} : {word_b} :: {word_c} : ?")
        results = analogy_test(embeddings, word2idx, word_a, word_b, word_c, top_k=5)
        
        if results:
            for i, (word, sim) in enumerate(results, 1):
                print(f"  {i}. {word} (similarity: {sim:.4f})")
            analogy_results[f"{word_a}:{word_b}::{word_c}:?"] = results
        else:
            print("  Could not perform analogy (words not in vocabulary)")
            analogy_results[f"{word_a}:{word_b}::{word_c}:?"] = []
    
    # Bias check (only for GloVe)
    bias_results = None
    if embedding_type == 'glove':
        bias_results = bias_check(embeddings, word2idx)
    
    # Train POS tagger
    print("Training POS tagger...")
    
    model = train_model(train_data, val_data, embeddings, word2idx, tag2idx,
                       context_window=2, epochs=20, batch_size=256, learning_rate=0.001)
    
    # Evaluate
    accuracy, f1, cm, all_preds, all_true = evaluate_model(
        model, test_data, embeddings, word2idx, tag2idx, idx2tag, context_window=2
    )
    
    # Error analysis (run for each model so report covers all three)
    error_results = error_analysis(model, test_data, embeddings, word2idx,
                                   tag2idx, idx2tag, context_window=2)
    
    return {
        'embedding_type': embedding_type,
        'accuracy': accuracy,
        'f1': f1,
        'confusion_matrix': cm,
        'idx2tag': idx2tag,
        'analogy_results': analogy_results,
        'bias_results': bias_results,
        'error_analysis': error_results
    }


def main():
    # Run experiments with all embedding types
    results = {}
    
    for embedding_type in ['svd', 'cbow', 'glove']:
        try:
            result = run_experiment(embedding_type)
            results[embedding_type] = result
        except Exception as e:
            print(f"\nError with {embedding_type}: {e}")
            import traceback
            traceback.print_exc()
    
    # Summary
    print("Summary of Results:")
    
    best_type = max(results, key=lambda k: results[k]['accuracy'])
    
    for embedding_type, result in results.items():
        marker = " <-- BEST" if embedding_type == best_type else ""
        print(f"\n{embedding_type.upper()} Embeddings:{marker}")
        print(f"  Accuracy: {result['accuracy']:.4f}")
        print(f"  Macro-F1: {result['f1']:.4f}")
    
    # Save confusion matrix only for best model
    print(f"\nSaving confusion matrix for best model ({best_type.upper()})...")
    plot_confusion_matrix(results[best_type]['confusion_matrix'],
                         results[best_type]['idx2tag'], best_type)

if __name__ == "__main__":
    main()
