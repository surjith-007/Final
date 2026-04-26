import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os

# Data
data = {
    'Architecture': ['ResNet-18', 'TCN', 'InceptionTime', 'InceptionResNet', 'Quantum-NN'],
    'Accuracy': [96.1, 96.8, 96.4, 95.9, 75.0],
    'Type': ['Baseline', 'Temporal', 'Multi-Scale', 'Hybrid', 'Experimental']
}
df = pd.DataFrame(data)

# Sort for better visual flow (optional, but requested for "Best")
df = df.sort_values('Accuracy', ascending=False).reset_index(drop=True)

# Set high-res parameters
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 14,
    'figure.dpi': 300,
})

# Create the figure with a soft clinical background
fig, ax = plt.subplots(figsize=(12, 8), facecolor='white')
ax.set_facecolor('#fdfdfd')

# Modern Color Palette (Clinical Blue/Teal/Indigo)
colors = ['#003f5c', '#2f4b7c', '#665191', '#a05195', '#d45087']

# Create the bar plot
bars = ax.bar(df['Architecture'], df['Accuracy'], color=colors, alpha=0.9, edgecolor='white', linewidth=2)

# Add subtle shadow effect to bars (by adding a slightly larger transparent bar behind)
for i, bar in enumerate(bars):
    ax.add_patch(plt.Rectangle((bar.get_x()+0.05, bar.get_y()-0.5), bar.get_width(), bar.get_height(), 
                               color='gray', alpha=0.1, zorder=0))

# Custom Annotations
for bar in bars:
    height = bar.get_height()
    ax.annotate(f'{height:.1f}%',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 10),  # 10 points vertical offset
                textcoords="offset points",
                ha='center', va='bottom',
                fontweight='bold', fontsize=13, color='#333333')

# Aesthetics
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_color('#dddddd')
ax.spines['bottom'].set_color('#dddddd')

ax.set_ylim(0, 110)
ax.set_ylabel('Classification Accuracy (%)', labelpad=15, fontweight='bold', color='#444444')
ax.set_xlabel('Model Architecture', labelpad=15, fontweight='bold', color='#444444')
ax.set_title('Comparative Benchmarking of ECG Neural Architectures', pad=30, fontweight='bold', fontsize=18, color='#003f5c')

# Add Target Threshold Line (Clinical Gold)
plt.axhline(y=96, color='#ffcc00', linestyle='--', linewidth=2, alpha=0.6, label='Clinical Target (96%)')

# Highlight the winner
winner_idx = df[df['Architecture'] == 'TCN'].index[0]
ax.annotate('SOTA LEADER', 
            xy=(winner_idx, df.loc[winner_idx, 'Accuracy']), 
            xytext=(0, 40), 
            textcoords='offset points',
            ha='center',
            arrowprops=dict(facecolor='#003f5c', shrink=0.05, width=2, headwidth=8),
            fontweight='bold', color='#003f5c', fontsize=12)

# Layout adjustments
plt.tight_layout()
plt.legend(frameon=False, loc='upper right')

# Save
os.makedirs('documentation', exist_ok=True)
save_path = 'documentation/best_accuracy_graph.png'
plt.savefig(save_path, bbox_inches='tight', transparent=False)
plt.show()

print(f"Graph saved Successfully to {save_path}")
