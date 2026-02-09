import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import pandas as pd

# Load data
threshold=330
dataset = "ham"
ds = f"{dataset}/{threshold}/{dataset}_train"
df = pd.read_csv(f"{ds}.csv")
labels = df.aug_label
# labels = df.label
label_counts = Counter(labels)

# Sort labels for consistent display
sorted_labels = list(map(int, sorted(label_counts.keys())))
counts = [label_counts[label] for label in sorted_labels]

# Plot
plt.figure(figsize=(15, 5))
ax = sns.barplot(x=sorted_labels, y=counts, palette='pastel')

# Add count annotations on top of bars
for i, count in enumerate(counts):
    ax.text(i, count + max(counts)*0.01, str(count), ha='center', va='bottom', fontsize=9)

# Formatting
plt.title("Class Distribution")
plt.xlabel("Class")
plt.ylabel("Count")
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()

# Save
plt.savefig(f"{dataset}/{threshold}/{dataset}_rg.png")
# plt.show()


## origional distribution as below -------------------

# labels = df.aug_label
labels = df.label
label_counts = Counter(labels)

# Sort labels for consistent display
sorted_labels = list(map(int, sorted(label_counts.keys())))
counts = [label_counts[label] for label in sorted_labels]

# Plot
plt.figure(figsize=(15, 5))
ax = sns.barplot(x=sorted_labels, y=counts, palette='pastel')

# Add count annotations on top of bars
for i, count in enumerate(counts):
    ax.text(i, count + max(counts)*0.01, str(count), ha='center', va='bottom', fontsize=9)

# Formatting
plt.title("Class Distribution")
plt.xlabel("Class")
plt.ylabel("Count")
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()

# Save
plt.savefig(f"{dataset}/{threshold}/{dataset}_orig.png")
# plt.show()
