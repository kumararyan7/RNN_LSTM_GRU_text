# main.py
import torch
import torch.nn as nn
from dataset import get_vocab_and_loaders
from model import LSTMClassifier

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load data
vocab, train_loader, test_loader = get_vocab_and_loaders(batch_size=64)

# Model
model = LSTMClassifier(
    vocab_size=len(vocab),
    embed_dim=100,
    hidden_dim=128,
    output_dim=2,
    n_layers=2,
    dropout=0.5
).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Training loop
for epoch in range(3):  # keep small for testing
    model.train()
    total_loss = 0
    for text, labels, lengths in train_loader:
        text, labels, lengths = text.to(device), labels.to(device), lengths.to(device)

        optimizer.zero_grad()
        output = model(text, lengths)
        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}, Train Loss: {total_loss/len(train_loader):.4f}")

# Evaluation
model.eval()
correct, total = 0, 0
with torch.no_grad():
    for text, labels, lengths in test_loader:
        text, labels, lengths = text.to(device), labels.to(device), lengths.to(device)
        outputs = model(text, lengths)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f"Accuracy on test set: {100 * correct / total:.2f}%")
