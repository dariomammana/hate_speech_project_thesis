
import os
import pandas as pd

def get_first_100_texts_from_excel():
    # Get the absolute path to data.xlsx in the thesis_code folder
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    excel_path = os.path.join(base_dir, 'data.xlsx')
    df = pd.read_excel(excel_path)
    # Clean up and filter unique, non-null, non-empty comments
    df = df.dropna(subset=['Text', 'Type'])
    df['Text'] = df['Text'].astype(str).str.strip()
    df = df[df['Text'] != '']
    df = df.drop_duplicates(subset=['Text'])

    # Extract numeric category from 'Type' column (e.g., '0.appropriate' -> 0)
    df['Type_num'] = df['Type'].astype(str).str.strip().str[0].astype(int)

    # Ensure at least 2 from each of the 4 categories (0,1,2,3)
    categories = [0, 1, 2, 3]
    selected = []
    for cat in categories:
        cat_df = df[df['Type_num'] == cat]
        if len(cat_df) >= 2:
            selected.append(cat_df.sample(2, random_state=42))
        elif len(cat_df) > 0:
            selected.append(cat_df)
    selected_df = pd.concat(selected) if selected else pd.DataFrame(columns=df.columns)

    # Remove already selected from df
    remaining_df = df[~df['Text'].isin(selected_df['Text'])]
    # Fill up to 100 with remaining unique comments
    needed = 100 - len(selected_df)
    if needed > 0:
        fill_df = remaining_df.head(needed)
        final_df = pd.concat([selected_df, fill_df])
    else:
        final_df = selected_df.head(100)


    # Return the DataFrame with the selected 100 comments (including Comment_ID, Text, Type)
    return final_df[['Comment_ID', 'Text', 'Type']].reset_index(drop=True)


# Utility function to get just the list of 100 selected comments (Text column only)
def get_first_100_texts_only():
    df = get_first_100_texts_from_excel()
    return df['Text'].tolist()
