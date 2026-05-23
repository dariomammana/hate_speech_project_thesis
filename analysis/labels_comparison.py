import pandas as pd
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from utils.unique_comments import get_all_unique_comments_with_type

# Load LLM labels
llm_df = pd.read_csv('labels_LLM.csv')

# Only keep rows where label is a valid integer 0,1,2,3
llm_df = llm_df[llm_df['label'].astype(str).str.fullmatch(r'[0-3]')]
llm_df['label'] = llm_df['label'].astype(int)

# Get ground truth labels from unique_comments
comments_with_type = get_all_unique_comments_with_type()
gt_df = pd.DataFrame(comments_with_type, columns=['comment', 'true_label'])

# Only keep rows where true_label is a valid integer 0,1,2,3
# (true_label may be like '0.appropriate', so take only the first character)
gt_df = gt_df[gt_df['true_label'].astype(str).str[0].isin(['0','1','2','3'])]
gt_df['true_label'] = gt_df['true_label'].astype(str).str[0].astype(int)

# Print counts and percentages for each type in both datasets
label_names = {
	0: 'acceptable',
	1: 'inappropriate',
	2: 'offensive',
	3: 'violent'
}

def print_label_stats(series, dataset_name):
	print(f"\nLabel distribution in {dataset_name}:")
	total = len(series)
	for label in [0, 1, 2, 3]:
		count = (series == label).sum()
		percent = (count / total * 100) if total > 0 else 0
		print(f"  {label} ({label_names[label]}): {count} ({percent:.2f}%)")

print_label_stats(gt_df['true_label'], 'Ground Truth (unique 51k)')
print_label_stats(llm_df['label'], 'LLM Labels')

# Merge on comment text
merged = pd.merge(llm_df, gt_df, left_on='comment', right_on='comment', how='inner')

# Compute confusion matrix
y_true = merged['true_label']
y_pred = merged['label']
cm = confusion_matrix(y_true, y_pred, labels=[0,1,2,3])

# Display confusion matrix
ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0,1,2,3]).plot(cmap='Blues')
plt.title('Confusion Matrix: LLM vs True Labels')
plt.show()
