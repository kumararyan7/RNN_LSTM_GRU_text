# dataset.py
import torch
from datasets import load_dataset
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from collections import Counter
import re

# 1. Load IMDB dataset using HuggingFace
def load_imdb():
    dataset = load_dataset("imdb")
    return dataset["train"], dataset["test"]

# 2. Simple tokenizer (regex-based)
def basic_tokenizer(text):
    text = text.lower()
    return re.findall(r"\b\w+\b", text)

# 3. Build vocabulary
def build_vocab(train_data, max_size=25000):
    counter = Counter()
    for example in train_data:
        counter.update(basic_tokenizer(example["text"]))
    vocab = {"<unk>": 0, "<pad>": 1}
    for idx, (word, _) in enumerate(counter.most_common(max_size - 2), start=2):
        vocab[word] = idx
    return vocab

# 4. Pipelines
def text_pipeline(text, vocab):
    return [vocab.get(token, vocab["<unk>"]) for token in basic_tokenizer(text)]

def label_pipeline(label):
    return 1 if label == "pos" else 0

# 5. Collate function with padding + lengths
def collate_batch(batch, vocab):
    text_list, label_list, lengths = [], [], []
    for example in batch:
        tokens = text_pipeline(example["text"], vocab)
        tensor = torch.tensor(tokens, dtype=torch.long)
        text_list.append(tensor)
        lengths.append(len(tokens))
        label_list.append(torch.tensor(label_pipeline(example["label"]), dtype=torch.long))

    text_list = pad_sequence(text_list, batch_first=True, padding_value=vocab["<pad>"])
    label_list = torch.stack(label_list)
    lengths = torch.tensor(lengths, dtype=torch.long)

    return text_list, label_list, lengths

# 6. Get vocab and loaders
def get_vocab_and_loaders(batch_size=64, max_size=25000):
    train_data, test_data = load_imdb()
    vocab = build_vocab(train_data, max_size=max_size)

    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True,
        collate_fn=lambda b: collate_batch(b, vocab)
    )
    test_loader = DataLoader(
        test_data, batch_size=batch_size, shuffle=False,
        collate_fn=lambda b: collate_batch(b, vocab)
    )
    return vocab, train_loader, test_loader
