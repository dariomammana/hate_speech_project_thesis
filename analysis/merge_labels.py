# Print comments in labels_LLM.csv not in data.xlsx
import pandas as pd

# Load data
data = pd.read_excel('data.xlsx')
llm = pd.read_csv('labels_LLM.csv')

# Clean up whitespace
data['Text'] = data['Text'].astype(str).str.strip()
llm['comment'] = llm['comment'].astype(str).str.strip()

# Find comments in labels_LLM.csv not in data.xlsx
not_in_data = llm[~llm['comment'].isin(data['Text'])]
print('Comments in labels_LLM.csv not in data.xlsx:', len(not_in_data))
print(not_in_data[['comment', 'label']].head(20))


# For your second request: merge all rows from data.xlsx with their LLM label if available
merged = pd.merge(data, llm[['comment', 'label']], left_on='Text', right_on='comment', how='left')
print('Rows in merged:', len(merged))
print('Rows with LLM label:', merged['label'].notna().sum())

print(merged.head())
# Eliminate rows without both labels (Type and label must be present and non-null)
filtered = merged.dropna(subset=['Type', 'label'])

# Ensure 'Type' column contains only 0,1,2,3 (extract first character if string)
filtered['Type'] = filtered['Type'].astype(str).str[0]
filtered = filtered[filtered['Type'].isin(['0', '1', '2', '3'])]
filtered['Type'] = filtered['Type'].astype(int)

# Ensure 'label' column contains only 0,1,2,3 (cast to int, filter invalid)
filtered['label'] = filtered['label'].astype(str).str[0]
filtered = filtered[filtered['label'].isin(['0', '1', '2', '3'])]
filtered['label'] = filtered['label'].astype(int)

# Export only the required columns
filtered[['Comment_ID', 'Text', 'Type', 'label']].to_csv('merged_labels.csv', index=False)
filtered[['Comment_ID', 'Text', 'label']].to_csv('total_llm_labels.csv', index=False)

print('Exported to total_llm_labels.csv:', len(filtered))
