import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os

# Set style
sns.set_theme(style="whitegrid")
plt.rcParams.update({'font.size': 12, 'figure.figsize': (10, 6)})

# Data from Benchmarks
data = {
    'Architecture': ['ResNet-18', 'TCN', 'InceptionTime', 'Inception-ResNet', 'Quantum-NN'],
    'Accuracy (%)': [81.5, 87.2, 85.8, 72.1, 68.2],
    'Epoch Time (s)': [90, 42, 24, 36, 12]
}

df = pd.DataFrame(data)

# Create documentation folder if not exists
os.makedirs('documentation', exist_ok=True)

# Graph 1: Accuracy Comparison
plt.figure(figsize=(10, 6))
sns.barplot(x='Architecture', y='Accuracy (%)', data=df, palette='viridis')
plt.title('Architecture vs Initial Training Accuracy (Epoch 1)', fontweight='bold')
plt.ylim(0, 100)
for i, v in enumerate(df['Accuracy (%)']):
    plt.text(i, v + 1, f"{v}%", ha='center', fontweight='bold')
plt.savefig('documentation/accuracy_comparison.png', dpi=300, bbox_inches='tight')
print("Saved documentation/accuracy_comparison.png")

# Graph 2: Training Speed Comparison
plt.figure(figsize=(10, 6))
sns.barplot(x='Architecture', y='Epoch Time (s)', data=df, palette='magma')
plt.title('Architecture vs Training Time per Epoch', fontweight='bold')
for i, v in enumerate(df['Epoch Time (s)']):
    plt.text(i, v + 0.5, f"{v}s", ha='center', fontweight='bold')
plt.savefig('documentation/time_comparison.png', dpi=300, bbox_inches='tight')
print("Saved documentation/time_comparison.png")

# Graph 3: Efficiency Score (Accuracy per Second)
df['Efficiency'] = df['Accuracy (%)'] / df['Epoch Time (s)']
plt.figure(figsize=(10, 6))
sns.barplot(x='Architecture', y='Efficiency', data=df, palette='coolwarm')
plt.title('Computational Efficiency (Accuracy per Second)', fontweight='bold')
plt.ylabel('Score (Higher is Better)')
plt.savefig('documentation/efficiency_score.png', dpi=300, bbox_inches='tight')
print("Saved documentation/efficiency_score.png")
