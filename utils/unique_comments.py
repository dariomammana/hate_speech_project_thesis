import os
import pandas as pd

# Helper to get the absolute path to data.xlsx
def _get_excel_path():
	base_dir = os.path.dirname(os.path.abspath(__file__))
	excel_path = os.path.join(base_dir, 'data.xlsx')
	if not os.path.exists(excel_path):
		# Try parent directory (for prompt_design/ usage)
		excel_path = os.path.join(os.path.dirname(base_dir), 'data.xlsx')
	return excel_path

# Returns a list of all unique comments (by 'Text')
def get_all_unique_comments():
	df = pd.read_excel(_get_excel_path())
	# Only keep rows with both Text and Type present and non-empty
	df = df.dropna(subset=['Text', 'Type'])
	df['Text'] = df['Text'].astype(str).str.strip()
	df['Type'] = df['Type'].astype(str).str.strip()
	df = df[(df['Text'] != '') & (df['Type'] != '')]
	unique_df = df.drop_duplicates(subset=['Text'])
	return unique_df['Text'].tolist()

# Returns a list of (comment, Type) tuples for all unique comments (by 'Text')
def get_all_unique_comments_with_type():
	df = pd.read_excel(_get_excel_path())
	# Only keep rows with both Text and Type present and non-empty
	df = df.dropna(subset=['Text', 'Type'])
	df['Text'] = df['Text'].astype(str).str.strip()
	df['Type'] = df['Type'].astype(str).str.strip()
	df = df[(df['Text'] != '') & (df['Type'] != '')]
	unique_df = df.drop_duplicates(subset=['Text'])
	return list(zip(unique_df['Text'], unique_df['Type']))
