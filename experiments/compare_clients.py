"""
Compare federated learning with different numbers of clients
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

# Load data
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
train_data = datasets.MNIST('./data', train=True, download=True, transform=transform)
test_data = datasets.MNIST('./data', train=False, download=True, transform=transform)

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

def run_federated(num_clients, rounds=15):
    """Run federated learning with specified number of clients"""
    print(f"\nRunning with {num_clients} clients...")
    
    # Split data
    indices = np.random.permutation(len(train_data))
    client_data = [Subset(train_data, indices[i::num_clients]) for i in range(num_clients)]
    
    # Initialize model
    model = SimpleNet()
    accuracies = []
    
    for round in range(rounds):
        # Each client trains
        params = []
        for data in client_data:
            client_model = SimpleNet()
            client_model.load_state_dict(model.state_dict())
            train(client_model, data)
            params.append([p.data for p in client_model.parameters()])
        
        # Average
        avg = [sum(p[i] for p in params) / num_clients for i in range(len(params[0]))]
        for p, avg_p in zip(model.parameters(), avg):
            p.data = avg_p
        
        acc = test(model)
        accuracies.append(acc)
        print(f"  Round {round+1}: {acc:.1f}%")
    
    return accuracies

# Test different numbers of clients
client_counts = [1, 3, 5, 10]
results = {}

for num_clients in client_counts:
    results[num_clients] = run_federated(num_clients)

# Plot comparison
plt.figure(figsize=(12, 6))
for num_clients in client_counts:
    plt.plot(range(1, len(results[num_clients])+1), results[num_clients], 
             marker='o', label=f'{num_clients} client(s)', linewidth=2)

plt.xlabel('Communication Round', fontsize=12)
plt.ylabel('Test Accuracy (%)', fontsize=12)
plt.title('Federated Learning: Effect of Number of Clients', fontsize=14)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.ylim([0, 100])

plt.savefig('../docs/client_comparison.png', dpi=300, bbox_inches='tight')
print("\nPlot saved to docs/client_comparison.png")
plt.show()