import pandas as pd
from sklearn.metrics import cohen_kappa_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Import the selection logic for the first 100 unique comments with all categories
from first_100_texts import get_first_100_texts_from_excel

# --- Load Claude labels ---
claude_df = pd.read_csv('labels_claude_3.csv')

# --- Load Excel and apply the same filtering as first_100_texts.py ---

# Use the same logic as first_100_texts.py to get the filtered DataFrame
filtered_excel = get_first_100_texts_from_excel()

# --- Parse human labels from "0. appropriate" f
# ormat to just "0" ---
filtered_excel['human_label'] = (
    filtered_excel['Type']
    .astype(str)
    .str.strip()
    .str[0]  # take just the first character
    .astype(int)
)

# --- Merge with Claude labels ---
merged = pd.DataFrame({
    'Comment_ID': filtered_excel['Comment_ID'],
    'text': claude_df['comment'],
    'human_label': filtered_excel['human_label'],
    'claude_label': claude_df['label'].astype(int)
})

# --- Save merged file ---
merged.to_csv('comparison_3.csv', index=False)
print("Saved comparison_3.csv")

# --- Basic stats ---
print(f"\nTotal comments compared: {len(merged)}")
print(f"\nHuman label distribution:\n{merged['human_label'].value_counts().sort_index()}")
print(f"\nClaude label distribution:\n{merged['claude_label'].value_counts().sort_index()}")

# --- Agreement ---
exact_match = (merged['human_label'] == merged['claude_label']).mean()
print(f"\nExact agreement: {exact_match:.1%}")

# --- Cohen's Kappa ---
kappa = cohen_kappa_score(merged['human_label'], merged['claude_label'])
print(f"Cohen's Kappa: {kappa:.3f}")

# --- Classification report ---
print("\nClassification Report:")
print(classification_report(
    merged['human_label'],
    merged['claude_label'],
    labels=[0, 1, 2, 3],
    target_names=['appropriate', 'inappropriate', 'offensive', 'violent']))

# --- Confusion matrix ---
cm = confusion_matrix(merged['human_label'], merged['claude_label'], labels=[0, 1, 2, 3])
plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['appropriate', 'inappropriate', 'offensive', 'violent'],
    yticklabels=['appropriate', 'inappropriate', 'offensive', 'violent'],
    annot_kws={"size": 18}
)
plt.title('Confusion Matrix: Human vs Claude Labels', fontsize=22)
plt.ylabel('Human Label', fontsize=18)
plt.xlabel('Claude Label', fontsize=18)
plt.xticks(fontsize=15)
plt.xticks(rotation=40)
plt.yticks(fontsize=15, rotation=0)
plt.tight_layout()
plt.savefig('confusion_matrix_3.png', dpi=150)
plt.show()
print("Saved confusion_matrix_3.png")