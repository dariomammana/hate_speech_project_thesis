
import pandas as pd

# Read the Excel file
df = pd.read_excel('data.xlsx')

# Calculate the percentage of each category in the 'Type' column
type_counts = df['Type'].value_counts(normalize=True) * 100

print("Percentage of each category in the 'Type' column:")
for category, percentage in type_counts.items():
	print(f"{category}: {percentage:.2f}%")