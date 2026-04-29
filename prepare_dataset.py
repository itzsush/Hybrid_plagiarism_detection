import pandas as pd

# Load your dataset
df = pd.read_csv("C:/Users/itzsu/Downloads/archive (2)/questions.csv")
df = df.sample(5000) 

# Check column names
print(df.columns)

# Rename columns if needed
df = df[['question1', 'question2', 'is_duplicate']]
df.columns = ['Text1', 'Text2', 'Label']

# Remove empty rows
df.dropna(inplace=True)

# Save cleaned dataset
df.to_csv("dataset.csv", index=False)

print("dataset.csv created successfully!")
print(df.head())