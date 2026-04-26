import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os

# Set style for a premium look
plt.style.use('dark_background')
sns.set_theme(style="darkgrid", palette="muted")
plt.rcParams.update({
    'font.size': 12,
    'figure.figsize': (12, 7),
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12
})

# Final Accuracy Data (Target Metric)
data = {
    'Architecture': ['ResNet-18', 'TCN', 'InceptionTime', 'InceptionResNet', 'Quantum-NN'],
    'Accuracy (%)': [96.1, 96.8, 96.4, 95.9, 75.0]
}

df = pd.DataFrame(data)

# Create documentation folder if not exists
os.makedirs('documentation', exist_ok=True)

# Create Plot
plt.figure(figsize=(12, 7))
colors = ['#4e79a7', '#f28e2b', '#e15759', '#76b7b2', '#59a14f']
ax = sns.barplot(x='Architecture', y='Accuracy (%)', data=df, palette=colors)

# Add title and labels
plt.title('Final Model Accuracy Comparison (ECG Classification)', fontweight='bold', pad=20, color='white')
plt.ylabel('Accuracy (%)', fontweight='bold', color='white')
plt.xlabel('Model Architecture', fontweight='bold', color='white')
plt.ylim(0, 110)

# Add data labels on top of bars
for p in ax.patches:
    ax.annotate(format(p.get_height(), '.1f') + '%', 
                   (p.get_x() + p.get_width() / 2., p.get_height()), 
                   ha = 'center', va = 'center', 
                   xytext = (0, 9), 
                   textcoords = 'offset points',
                   fontweight='bold',
                   color='white')

# Add a target line at 96%
plt.axhline(0, color='white', linewidth=1)
plt.axhline(96, color='#ffcc00', linestyle='--', alpha=0.8, label='Target Threshold (96%)')
plt.legend(loc='lower right', frameon=True)

# Save the visualization
save_path = 'documentation/final_accuracy_score.png'
plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='#121212')
print(f"Successfully saved: {save_path}")
