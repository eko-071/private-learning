"""
Visualize federated learning convergence
"""
import sys
sys.path.append('..')

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import numpy as np
import matplotlib.pyplot as plt

from src.model import SimpleNet

# Load MNIST
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
train_data = datasets.MNIST('./data', train=True, download=True, transform=transform)
test_data = datasets.MNIST('./data', train=False, download=True, transform=transform)

# Split into 3 clients
indices = np.random.permutation(len(train_data))
client_data = [Subset(train_data, indices[i::3]) for i in range(3)]

# Global model
model = SimpleNet()

def train(model, data):
    model.train()
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    for X, y in DataLoader(data, batch_size=32, shuffle=True):
        optimizer.zero_grad()
        nn.CrossEntropyLoss()(model(X), y).backward()
        optimizer.step()

def test(model):
    model.eval()
    correct = 0
    with torch.no_grad():
        for X, y in DataLoader(test_data, batch_size=1000):
            correct += model(X).argmax(1).eq(y).sum().item()
    return 100.0 * correct / len(test_data)

# Track accuracy over rounds
accuracies = []
rounds = 20

print("Training federated model...")
for round in range(rounds):
    # Each client trains
    params = []
    for data in client_data:
        client_model = SimpleNet()
        client_model.load_state_dict(model.state_dict())
        train(client_model, data)
        params.append([p.data for p in client_model.parameters()])
    
    # Average parameters
    avg = [sum(p[i] for p in params) / 3 for i in range(len(params[0]))]
    for p, avg_p in zip(model.parameters(), avg):
        p.data = avg_p
    
    acc = test(model)
    accuracies.append(acc)
    print(f"Round {round+1}/{rounds}: {acc:.1f}%")

# Create plot
plt.figure(figsize=(10, 6))
plt.plot(range(1, rounds+1), accuracies, marker='o', linewidth=2, markersize=6)
plt.xlabel('Communication Round', fontsize=12)
plt.ylabel('Test Accuracy (%)', fontsize=12)
plt.title('Federated Learning Convergence on MNIST (3 Clients)', fontsize=14)
plt.grid(True, alpha=0.3)
plt.ylim([0, 100])

# Save
plt.savefig('../docs/convergence.png', dpi=300, bbox_inches='tight')
print("\nPlot saved to docs/convergence.png")
plt.show()