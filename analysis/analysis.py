# Compare 'Type' and 'label' from merged_labels.csv using a confusion matrix
import pandas as pd
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

import krippendorff
import numpy as np

# Load merged labels
df = pd.read_csv('merged_labels.csv')

df = df[df['label'].astype(str).str.fullmatch(r'[0-3]')]
df['label'] = df['label'].astype(int)

# Map 'Type' to 0-3 (handle both numeric and string labels)
def map_type(val):
	val = str(val).strip()
	if val.startswith('0'): return 0
	if val.startswith('1'): return 1
	if val.startswith('2'): return 2
	if val.startswith('3'): return 3
	return -1
df['type_mapped'] = df['Type'].apply(map_type)
df['label'] = df['label'].astype(int)

# Only keep valid rows
df = df[df['type_mapped'].isin([0,1,2,3]) & df['label'].isin([0,1,2,3])]

# Print label distributions
label_names = {0: 'acceptable', 1: 'inappropriate', 2: 'offensive', 3: 'violent'}
def print_label_stats(series, dataset_name):
	print(f"\nLabel distribution in {dataset_name}:")
	total = len(series)
	for label in [0, 1, 2, 3]:
		count = (series == label).sum()
		percent = (count / total * 100) if total > 0 else 0
		print(f"  {label} ({label_names[label]}): {count} ({percent:.2f}%)")

print_label_stats(df['type_mapped'], 'Human Type')
print_label_stats(df['label'], 'LLM Label')

print(f"\nTotal valid samples: {len(df)}")


def compute_krippendorff_alpha(true_labels, predictions):
    """
    Computes ordinal Krippendorff's Alpha.
    This is the primary metric used in Kralj Novak et al. 2022.
    Ordinal is used because labels have an order: acceptable < inappropriate < offensive < violent
    """
    # krippendorff expects a matrix of shape (annotators, items)
    data = np.array([true_labels, predictions])
    alpha = krippendorff.alpha(
        reliability_data=data,
        level_of_measurement='ordinal'
    )
    return alpha

alpha_human_llm_training = compute_krippendorff_alpha(df['type_mapped'], df['label'])

print(f"Krippendorff's ordinal Alpha between human labels and LLM training labels: {alpha_human_llm_training:.4f}")

# Confusion matrix
y_true = df['type_mapped']
y_pred = df['label']
cm = confusion_matrix(y_true, y_pred, labels=[0,1,2,3])
class_names = ['appropriate', 'inappropriate', 'offensive', 'violent']
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
fig, ax = plt.subplots(figsize=(6, 6))
disp.plot(cmap='Blues', ax=ax)
ax.set_title('Final: Human vs Claude labels')
ax.set_ylabel('Human Label')
ax.set_xlabel('Claude Label')
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()
