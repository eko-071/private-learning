"""
Visualize how data is distributed among clients
"""
import sys
sys.path.append('..')

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import numpy as np
import matplotlib.pyplot as plt

# Load data
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
train_data = datasets.MNIST('./data', train=True, download=True, transform=transform)

# Split into 3 clients
num_clients = 3
indices = np.random.permutation(len(train_data))
client_data = [Subset(train_data, indices[i::num_clients]) for i in range(num_clients)]

# Count digit distribution for each client
def count_labels(dataset):
    """Count how many of each digit (0-9) in dataset"""
    counts = [0] * 10
    loader = DataLoader(dataset, batch_size=1000)
    for _, labels in loader:
        for label in labels:
            counts[label.item()] += 1
    return counts

# Get distributions
client_distributions = []
for i, data in enumerate(client_data):
    counts = count_labels(data)
    client_distributions.append(counts)
    print(f"Client {i+1} distribution: {counts}")

# Plot
fig, axes = plt.subplots(1, num_clients, figsize=(15, 4))
digits = list(range(10))

for i, ax in enumerate(axes):
    ax.bar(digits, client_distributions[i], color='steelblue', alpha=0.7)
    ax.set_xlabel('Digit', fontsize=11)
    ax.set_ylabel('Count', fontsize=11)
    ax.set_title(f'Client {i+1} Data Distribution', fontsize=12)
    ax.set_xticks(digits)
    ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('../docs/data_distribution.png', dpi=300, bbox_inches='tight')
print("\nPlot saved to docs/data_distribution.png")
plt.show()