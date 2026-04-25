"""Natural Language Processing

Companion code for USAAIO Prep, Volume 2, edition 1.2.
Source: chapters-vol2/ch14-nlp.md
Each code block is preceded by a comment showing its location in the book.
"""

# ======================================================================
# Chapter 14: Natural Language Processing > 14.2 Byte Pair Encoding > Variants: WordPiece and SentencePiece > BUILD IT: BPE Tokenizer from Scratch
# ======================================================================

"""
Byte Pair Encoding tokenizer — built from scratch.
Learns merge rules from a corpus, then tokenizes new text.
"""
from collections import Counter

def get_pair_counts(corpus: list[list[str]]) -> Counter:
    """Count frequency of adjacent token pairs across all words."""
    pairs = Counter()
    for word_tokens, freq in corpus:
        for i in range(len(word_tokens) - 1):
            pairs[(word_tokens[i], word_tokens[i + 1])] += freq
    return pairs

def merge_pair(corpus: list, pair: tuple[str, str]) -> list:
    """Apply a single merge rule to the entire corpus."""
    merged_token = pair[0] + pair[1]
    new_corpus = []
    for word_tokens, freq in corpus:
        new_tokens = []
        i = 0
        while i < len(word_tokens):
            # Check if current position matches the pair
            if (i < len(word_tokens) - 1
                    and word_tokens[i] == pair[0]
                    and word_tokens[i + 1] == pair[1]):
                new_tokens.append(merged_token)
                i += 2  # skip both tokens
            else:
                new_tokens.append(word_tokens[i])
                i += 1
        new_corpus.append((new_tokens, freq))
    return new_corpus

def train_bpe(word_freqs: dict[str, int],
              num_merges: int) -> list[tuple[str, str]]:
    """
    Train BPE on a word frequency dictionary.

    Args:
        word_freqs: {"low": 5, "lower": 2, "newest": 6, ...}
        num_merges: Number of merge operations to learn

    Returns:
        List of merge rules in order: [("e","s"), ("es","t"), ...]
    """
    # Initialize: split each word into characters
    corpus = [(list(word), freq) for word, freq in word_freqs.items()]
    merges = []

    for step in range(num_merges):
        pairs = get_pair_counts(corpus)
        if not pairs:
            break  # no more pairs to merge

        # Find the most frequent pair
        best_pair = pairs.most_common(1)[0][0]
        merges.append(best_pair)

        # Apply the merge to the entire corpus
        corpus = merge_pair(corpus, best_pair)

        print(f"Merge {step + 1}: {best_pair[0]} + {best_pair[1]}"
              f" -> {best_pair[0] + best_pair[1]}")

    return merges

def tokenize(word: str,
             merges: list[tuple[str, str]]) -> list[str]:
    """Tokenize a word using learned BPE merge rules."""
    tokens = list(word)
    for pair in merges:
        i = 0
        while i < len(tokens) - 1:
            if tokens[i] == pair[0] and tokens[i + 1] == pair[1]:
                tokens[i:i + 2] = [pair[0] + pair[1]]
            else:
                i += 1
    return tokens

# --- Train on a small corpus ---
word_freqs = {"low": 5, "lower": 2, "newest": 6, "widest": 3}
merges = train_bpe(word_freqs, num_merges=10)

# --- Tokenize new words ---
print("\nTokenization results:")
for test_word in ["lowest", "newer", "wide"]:
    tokens = tokenize(test_word, merges)
    print(f"  {test_word} -> {tokens}")

# Output (approximate — depends on tie-breaking):
# Merge 1: e + s -> es
# Merge 2: es + t -> est
# Merge 3: l + o -> lo
# Merge 4: lo + w -> low
# ...
# lowest -> ['low', 'est']
# newer  -> ['n', 'e', 'w', 'e', 'r']
# wide   -> ['w', 'i', 'd', 'e']


# ======================================================================
# Chapter 14: Natural Language Processing > 14.3 Word Embeddings > SEE IT: From One-Hot to Dense Embeddings
# ======================================================================

import torch
import torch.nn as nn

# Create an embedding layer: 1000 words, each mapped to 64 dims
embed = nn.Embedding(num_embeddings=1000, embedding_dim=64)

# Look up embeddings for token IDs [5, 12, 89]
token_ids = torch.tensor([5, 12, 89])
vectors = embed(token_ids)   # shape: (3, 64)
print(vectors.shape)         # torch.Size([3, 64])

# Cosine similarity between two embeddings
cos_sim = nn.functional.cosine_similarity(
    vectors[0].unsqueeze(0), vectors[1].unsqueeze(0)
)
# Before training, similarity is random
# After training on a language task, similar words will
# have cosine similarity close to 1.0


# ======================================================================
# Chapter 14: Natural Language Processing > 14.6 Fine-tuning in Practice > Feature Extraction vs. Full Fine-tuning > BUILD IT: Fine-tune a Pretrained Model for Sentiment Analysis
# ======================================================================

"""
Fine-tune DistilBERT for binary sentiment classification.
Uses the Hugging Face transformers library on Google Colab.
DistilBERT is a smaller, faster version of BERT — ideal for
competition time limits.
"""
# !pip install transformers datasets  # run once in Colab

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModel

# --- Device setup: use GPU if available ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --- Load tokenizer and pretrained model ---
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
base_model = AutoModel.from_pretrained("distilbert-base-uncased")
base_model = base_model.to(device)

# --- Toy dataset (replace with real data for actual training) ---
texts = [
    "This movie was absolutely wonderful and heartwarming",
    "A terrible waste of time and money",
    "Brilliant performances from the entire cast",
    "The worst film I have seen this year",
    "Loved every minute of this masterpiece",
    "Boring and predictable plot throughout",
    "An outstanding achievement in cinema",
    "Dreadful acting and awful screenplay",
]
labels = [1, 0, 1, 0, 1, 0, 1, 0]  # 1 = positive, 0 = negative

# --- Tokenize all texts ---
encoded = tokenizer(
    texts,
    padding=True,           # pad to same length
    truncation=True,        # truncate to max_length
    max_length=64,
    return_tensors="pt",    # return PyTorch tensors
)

input_ids = encoded["input_ids"].to(device)
attention_mask = encoded["attention_mask"].to(device)
labels_tensor = torch.tensor(labels, dtype=torch.long).to(device)


class SentimentClassifier(nn.Module):
    """DistilBERT + linear classification head."""

    def __init__(self, base, num_classes: int = 2):
        super().__init__()
        self.base = base
        hidden_size = base.config.hidden_size  # 768 for base
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, input_ids: torch.Tensor,
                attention_mask: torch.Tensor) -> torch.Tensor:
        # Get DistilBERT outputs
        outputs = self.base(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        # Use the [CLS] token representation (first token)
        cls_output = outputs.last_hidden_state[:, 0, :]
        # Classify
        logits = self.classifier(cls_output)
        return logits


# --- Initialize model, loss, optimizer ---
model = SentimentClassifier(base_model, num_classes=2).to(device)
loss_fn = nn.CrossEntropyLoss()

# Small learning rate to preserve pretrained knowledge
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

# --- Training loop ---
model.train()
num_epochs = 5

for epoch in range(num_epochs):
    optimizer.zero_grad()
    logits = model(input_ids, attention_mask)
    loss = loss_fn(logits, labels_tensor)
    loss.backward()
    optimizer.step()

    # Compute training accuracy
    preds = torch.argmax(logits, dim=1)
    accuracy = (preds == labels_tensor).float().mean().item()
    print(f"Epoch {epoch + 1}/{num_epochs} | "
          f"Loss: {loss.item():.4f} | Acc: {accuracy:.2%}")

# --- Inference on new text ---
model.eval()
test_texts = ["A fantastic and moving story", "Utterly disappointing"]
test_encoded = tokenizer(
    test_texts, padding=True, truncation=True,
    max_length=64, return_tensors="pt",
)
test_ids = test_encoded["input_ids"].to(device)
test_mask = test_encoded["attention_mask"].to(device)

with torch.no_grad():
    test_logits = model(test_ids, test_mask)
    test_preds = torch.argmax(test_logits, dim=1)

sentiment_map = {0: "Negative", 1: "Positive"}
for text, pred in zip(test_texts, test_preds):
    print(f"  '{text}' -> {sentiment_map[pred.item()]}")

# Expected output (approximate — depends on random init of classifier head):
# Epoch 1/5 | Loss: ... | Acc: ...
# Epoch 5/5 | Loss: ... | Acc: ...
# 'A fantastic and moving story' -> Positive
# 'Utterly disappointing' -> Negative


# ======================================================================
# Chapter 14: Natural Language Processing > 14.8 Using HuggingFace Transformers > Loading Pretrained Models
# ======================================================================

from transformers import BertTokenizer, BertModel

# Load pretrained weights — downloads once, then cached
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertModel.from_pretrained("bert-base-uncased")


# ======================================================================
# Chapter 14: Natural Language Processing > 14.8 Using HuggingFace Transformers > Loading Pretrained Models
# ======================================================================

from transformers import ViTModel, ViTImageProcessor

# Load pretrained ViT — same API pattern as BERT
processor = ViTImageProcessor.from_pretrained(
    "google/vit-base-patch16-224"
)
vit_model = ViTModel.from_pretrained(
    "google/vit-base-patch16-224"
)


# ======================================================================
# Chapter 14: Natural Language Processing > 14.8 Using HuggingFace Transformers > Tokenization: From Text to Tensors > SEE IT: BERT Tokenization Pipeline
# ======================================================================

import torch
from transformers import BertTokenizer

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

# Tokenize a single sentence
text = "The cat sat on the mat"
encoded = tokenizer(
    text,
    padding="max_length",   # pad to max_length
    max_length=10,           # sequence length
    truncation=True,         # truncate if too long
    return_tensors="pt",     # return PyTorch tensors
)

print("input_ids:     ", encoded["input_ids"])
print("attention_mask:", encoded["attention_mask"])
# input_ids:      tensor([[ 101, 1996, 4937, 2938, 2006, 1996,
#                          13523,  102,    0,    0]])
# attention_mask: tensor([[1, 1, 1, 1, 1, 1, 1, 1, 0, 0]])


# ======================================================================
# Chapter 14: Natural Language Processing > 14.8 Using HuggingFace Transformers > Extracting Embeddings
# ======================================================================

from transformers import BertTokenizer, BertModel
import torch

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertModel.from_pretrained("bert-base-uncased")
model.eval()  # set to evaluation mode — disables dropout

text = "Machine learning is powerful"
encoded = tokenizer(
    text, return_tensors="pt", padding=True, truncation=True
)

with torch.no_grad():
    outputs = model(**encoded)

# All token hidden states: (batch, seq_len, 768)
last_hidden = outputs.last_hidden_state
print("All tokens shape:", last_hidden.shape)

# CLS embedding: (batch, 768) — sentence representation
cls_embedding = last_hidden[:, 0, :]
print("CLS embedding shape:", cls_embedding.shape)

# Pooled output: CLS + linear + tanh — pretrained pooler
pooled = outputs.pooler_output
print("Pooled output shape:", pooled.shape)
# All tokens shape: torch.Size([1, 7, 768])
# CLS embedding shape: torch.Size([1, 768])
# Pooled output shape: torch.Size([1, 768])


# ======================================================================
# Chapter 14: Natural Language Processing > 14.8 Using HuggingFace Transformers > Vision Transformer Embeddings
# ======================================================================

from transformers import ViTModel, ViTImageProcessor
import torch
from PIL import Image
import numpy as np

# Create a synthetic 224x224 RGB image for demonstration
# (in practice, load a real image with Image.open("photo.jpg"))
dummy_image = Image.fromarray(
    np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
)

processor = ViTImageProcessor.from_pretrained(
    "google/vit-base-patch16-224"
)
vit_model = ViTModel.from_pretrained(
    "google/vit-base-patch16-224"
)
vit_model.eval()

# Process image into pixel values tensor
inputs = processor(images=dummy_image, return_tensors="pt")

with torch.no_grad():
    outputs = vit_model(**inputs)

# All patch hidden states: (batch, 197, 768)
# 197 = 1 CLS token + 196 patches (14x14 grid of 16x16 patches)
print("All patches shape:", outputs.last_hidden_state.shape)

# CLS token: global image representation
cls_image = outputs.last_hidden_state[:, 0, :]
print("CLS image embedding:", cls_image.shape)
# All patches shape: torch.Size([1, 197, 768])
# CLS image embedding: torch.Size([1, 768])


# ======================================================================
# Chapter 14: Natural Language Processing > 14.8 Using HuggingFace Transformers > Fine-tuning: Freeze Base, Train Head
# ======================================================================

# Step 1: Freeze all pretrained parameters
for param in model.parameters():
    param.requires_grad = False

# Step 2: Add a trainable classification head
classifier = torch.nn.Linear(768, num_classes)

# Step 3: Only classifier parameters update during training
optimizer = torch.optim.Adam(classifier.parameters(), lr=1e-3)


# ======================================================================
# Chapter 14: Natural Language Processing > 14.8 Using HuggingFace Transformers > Fine-tuning: Freeze Base, Train Head > BUILD IT: Complete Fine-tuning Pipeline with BERT and ViT
# ======================================================================

"""
Complete fine-tuning pipeline: load pretrained BERT and ViT,
freeze their weights, add classification heads, and train.
Runs in Google Colab with: !pip install transformers pillow
"""
import torch
import torch.nn as nn
from transformers import (
    BertTokenizer, BertModel,
    ViTModel, ViTImageProcessor,
)
from PIL import Image
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available()
                      else "cpu")


# ====================================================
# PART 1: BERT text classifier with frozen base
# ====================================================

class BertTextClassifier(nn.Module):
    """Frozen BERT + trainable classification head."""

    def __init__(self, num_classes: int = 2):
        super().__init__()
        # Load pretrained BERT
        self.bert = BertModel.from_pretrained(
            "bert-base-uncased"
        )
        # Freeze all BERT parameters
        for param in self.bert.parameters():
            param.requires_grad = False

        # Trainable classification head
        self.classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes),
        )

    def forward(self, input_ids: torch.Tensor,
                attention_mask: torch.Tensor) -> torch.Tensor:
        # Extract CLS embedding from frozen BERT
        with torch.no_grad():
            outputs = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
        cls_emb = outputs.last_hidden_state[:, 0, :]
        # Pass through trainable head
        return self.classifier(cls_emb)


# --- Prepare text data ---
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

texts = [
    "This approach achieves state of the art results",
    "The method fails to converge on larger datasets",
    "Strong empirical performance across all benchmarks",
    "Poor generalization due to overfitting",
    "Significant improvement over previous baselines",
    "Weak results with high variance between runs",
]
labels = [1, 0, 1, 0, 1, 0]  # 1 = positive, 0 = negative

encoded = tokenizer(
    texts, padding=True, truncation=True,
    max_length=32, return_tensors="pt",
)

input_ids = encoded["input_ids"].to(device)
attention_mask = encoded["attention_mask"].to(device)
y = torch.tensor(labels, dtype=torch.long).to(device)

# --- Train the text classifier ---
text_clf = BertTextClassifier(num_classes=2).to(device)
optimizer = torch.optim.Adam(
    text_clf.classifier.parameters(), lr=1e-3
)
loss_fn = nn.CrossEntropyLoss()

text_clf.train()
for epoch in range(20):
    logits = text_clf(input_ids, attention_mask)
    loss = loss_fn(logits, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 5 == 0:
        preds = logits.argmax(dim=1)
        acc = (preds == y).float().mean().item()
        print(f"[BERT] Epoch {epoch+1:2d} | "
              f"Loss: {loss.item():.4f} | Acc: {acc:.0%}")

# Expected output (approximate):
# [BERT] Epoch  5 | Loss: ... | Acc: ...
# [BERT] Epoch 10 | Loss: ... | Acc: ...
# [BERT] Epoch 15 | Loss: ... | Acc: ...
# [BERT] Epoch 20 | Loss: ... | Acc: 100%

print()

# ====================================================
# PART 2: ViT image classifier with frozen base
# ====================================================

class ViTImageClassifier(nn.Module):
    """Frozen ViT + trainable classification head."""

    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.vit = ViTModel.from_pretrained(
            "google/vit-base-patch16-224"
        )
        # Freeze all ViT parameters
        for param in self.vit.parameters():
            param.requires_grad = False

        # Trainable classification head
        self.classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes),
        )

    def forward(
        self, pixel_values: torch.Tensor
    ) -> torch.Tensor:
        # Extract CLS embedding from frozen ViT
        with torch.no_grad():
            outputs = self.vit(pixel_values=pixel_values)
        cls_emb = outputs.last_hidden_state[:, 0, :]
        return self.classifier(cls_emb)


# --- Prepare image data ---
processor = ViTImageProcessor.from_pretrained(
    "google/vit-base-patch16-224"
)

# Create synthetic images (replace with real data in practice)
# 6 random 224x224 images with 3 class labels
np.random.seed(42)
images = [
    Image.fromarray(
        np.random.randint(0, 255, (224, 224, 3),
                          dtype=np.uint8)
    )
    for _ in range(6)
]
img_labels = [0, 1, 2, 0, 1, 2]

# Process images into a batch of pixel tensors
inputs = processor(images=images, return_tensors="pt")
pixel_values = inputs["pixel_values"].to(device)
y_img = torch.tensor(img_labels, dtype=torch.long).to(device)

# --- Train the image classifier ---
img_clf = ViTImageClassifier(num_classes=3).to(device)
optimizer = torch.optim.Adam(
    img_clf.classifier.parameters(), lr=1e-3
)

img_clf.train()
for epoch in range(20):
    logits = img_clf(pixel_values)
    loss = loss_fn(logits, y_img)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 5 == 0:
        preds = logits.argmax(dim=1)
        acc = (preds == y_img).float().mean().item()
        print(f"[ViT]  Epoch {epoch+1:2d} | "
              f"Loss: {loss.item():.4f} | Acc: {acc:.0%}")

# Expected output (approximate):
# [ViT]  Epoch  5 | Loss: ... | Acc: ...
# [ViT]  Epoch 10 | Loss: ... | Acc: ...
# [ViT]  Epoch 15 | Loss: ... | Acc: ...
# [ViT]  Epoch 20 | Loss: ... | Acc: 100%

# --- Count trainable vs frozen parameters ---
def count_params(model: nn.Module) -> tuple:
    """Return (trainable, frozen) parameter counts."""
    trainable = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )
    frozen = sum(
        p.numel() for p in model.parameters()
        if not p.requires_grad
    )
    return trainable, frozen

t, f = count_params(text_clf)
print(f"\nBERT classifier: {t:,} trainable, "
      f"{f:,} frozen ({t/f:.2%} of total)")
t, f = count_params(img_clf)
print(f"ViT  classifier: {t:,} trainable, "
      f"{f:,} frozen ({t/f:.2%} of total)")

# Expected output:
# BERT classifier: 197,378 trainable,
#   109,482,240 frozen (0.18% of total)
# ViT  classifier: 197,635 trainable,
#   85,798,656 frozen (0.23% of total)


# ======================================================================
# Chapter 14: Natural Language Processing > 14.9 NLP Pipeline Debugging > 🔵 DEBUG IT: Spot the Masking Bug (12 min)
# ======================================================================

from transformers import BertModel, BertTokenizer
import torch
import torch.nn as nn

tok = BertTokenizer.from_pretrained("bert-base-uncased")
bert = BertModel.from_pretrained("bert-base-uncased")
head = nn.Linear(768, 2)
opt = torch.optim.AdamW(
    list(bert.parameters()) + list(head.parameters()),
    lr=2e-5,
)

texts = ["this movie was great", "terrible experience overall"]
labels = torch.tensor([1, 0])

enc = tok(texts, padding=True, return_tensors="pt")
out = bert(input_ids=enc["input_ids"])
logits = head(out.last_hidden_state[:, 0, :])
loss = nn.functional.cross_entropy(logits, labels)
loss.backward()
opt.step()


# ======================================================================
# Chapter 14: Natural Language Processing > 14.9 NLP Pipeline Debugging > 🔵 DEBUG IT: Spot the Masking Bug (12 min)
# ======================================================================

out = bert(
    input_ids=enc["input_ids"],
    attention_mask=enc["attention_mask"],
)


# ======================================================================
# Chapter 14: Natural Language Processing > 14.9 NLP Pipeline Debugging > 🔵 DEBUG IT: Spot the Masking Bug (12 min) > 🔵 DEBUG IT: Tokenization Mismatch (10 min)
# ======================================================================

tok = BertTokenizer.from_pretrained("bert-base-uncased")
VOCAB_SIZE = 30000                           # <-- bug
model = CustomBertClassifier(vocab_size=VOCAB_SIZE, n_classes=3)


# ======================================================================
# Chapter 14: Natural Language Processing > 14.9 NLP Pipeline Debugging > 🔵 DEBUG IT: Spot the Masking Bug (12 min) > 🔵 DEBUG IT: Tokenization Mismatch (10 min)
# ======================================================================

VOCAB_SIZE = len(tok)
model = CustomBertClassifier(vocab_size=VOCAB_SIZE, n_classes=3)


# ======================================================================
# Chapter 14: Natural Language Processing > 14.10 Practice Problems > EXERCISE: BPE by Hand (20 minutes) > EXERCISE: Tokenizer Comparison (20 minutes)
# ======================================================================

# !pip install transformers
from transformers import AutoTokenizer

sentence = "The transformer architecture revolutionized NLP"

for model_name in ["bert-base-uncased", "gpt2", "t5-base"]:
    tok = AutoTokenizer.from_pretrained(model_name)
    tokens = tok.tokenize(sentence)
    ids = tok.encode(sentence)
    print(f"{model_name:25s} | {len(tokens)} tokens | {tokens}")

