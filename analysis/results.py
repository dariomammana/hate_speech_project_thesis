import pandas as pd
import numpy as np

import krippendorff

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score
)
import matplotlib.pyplot as plt

results_df = pd.read_csv('annotated_test_set.csv')

true_labels = results_df['true_label'].tolist()
preds_human = results_df['pred_human'].values
preds_llm = results_df['pred_llm'].values

label_names = {0: 'acceptable', 1: 'inappropriate', 2: 'offensive', 3: 'violent'}

def evaluate_model(preds, true_labels, model_name):
    print(f'\n{"="*60}')
    print(f'  {model_name}')
    print(f'{"="*60}')

    # Overall accuracy
    acc = accuracy_score(true_labels, preds)
    print(f'\nOverall Accuracy: {acc:.4f}')

    # Macro F1 — treats all classes equally regardless of frequency
    f1_macro = f1_score(true_labels, preds, average='macro')
    print(f'Macro F1:         {f1_macro:.4f}')

    # Weighted F1 — weights each class by its frequency in the data
    f1_weighted = f1_score(true_labels, preds, average='weighted')
    print(f'Weighted F1:      {f1_weighted:.4f}')

    # Per-class precision, recall, F1

    print(f'\nPer-class report:')
    print(classification_report(true_labels, preds, target_names=list(label_names.values())))

    # Confusion matrix
    cm = confusion_matrix(true_labels, preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(label_names.values()))
    fig, ax = plt.subplots(figsize=(7, 7))
    disp.plot(ax=ax, cmap='Blues', colorbar=False)
    # Set bigger font sizes
    ax.set_title(f'{model_name}', fontsize=22)
    ax.set_xlabel('Predicted label', fontsize=18)
    ax.set_ylabel('Human label', fontsize=18)
    ax.tick_params(axis='both', which='major', labelsize=15)
    plt.xticks(fontsize=15)
    plt.xticks(rotation=40)
    plt.yticks(fontsize=15, rotation=0)
    # Set font size for matrix values (text annotations)
    for text in ax.texts:
        text.set_fontsize(16)
    # Set font size for colorbar if present
    if fig.axes and len(fig.axes) > 1:
        fig.axes[1].tick_params(labelsize=15)
    plt.tight_layout()
    plt.savefig(f'results_{model_name.replace(" ", "_")}.png', dpi=300)
    plt.show()

evaluate_model(preds_human, true_labels, 'Human annotations model (IMSyPP)')
evaluate_model(preds_llm, true_labels, 'LLM annotations model')

# Side by side summary for easy comparison
print('\nSUMMARY COMPARISON')
print(f'{"Metric":<20} {"Human Model":>15} {"LLM Model":>15}')
print('-' * 52)

metrics = {
    'Accuracy':    (accuracy_score(true_labels, preds_human),    accuracy_score(true_labels, preds_llm)),
    'Macro F1':    (f1_score(true_labels, preds_human, average='macro'),    f1_score(true_labels, preds_llm, average='macro')),
    'Weighted F1': (f1_score(true_labels, preds_human, average='weighted'), f1_score(true_labels, preds_llm, average='weighted')),
}

for metric, (h, l) in metrics.items():
    winner = '<-- better' if h > l else '<-- better' if l > h else '  (tie)'
    better = 'Human' if h > l else 'LLM' if l > h else ''
    print(f'{metric:<20} {h:>15.4f} {l:>15.4f}   {better} {winner if better else ""}')


def compute_krippendorff_alpha(true_labels, predictions):
    """
    Computes ordinal Krippendorff's Alpha.
    Ordinal is used because labels have an order: acceptable < inappropriate < offensive < violent
    """
    # krippendorff expects a matrix of shape (annotators, items)
    data = np.array([true_labels, predictions])
    alpha = krippendorff.alpha(
        reliability_data=data,
        level_of_measurement='ordinal'
    )
    return alpha

alpha_human = compute_krippendorff_alpha(true_labels, preds_human)
alpha_llm   = compute_krippendorff_alpha(true_labels, preds_llm)
alpha_claude_vs_human = compute_krippendorff_alpha(preds_human, preds_llm)

print(f"Krippendorff's ordinal Alpha:")
print(f"  Human model and human labels: {alpha_human:.4f}")
print(f"  LLM model and human labels  : {alpha_llm:.4f}")
print(f"  LLM model vs Human model     : {alpha_claude_vs_human:.4f}")
