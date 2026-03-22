import pandas as pd

# Load data
train = pd.read_csv("../data/train.csv")

# Basic info
print("Shape:", train.shape)
print("\nColumns:\n", train.columns)

# Preview
print("\nFirst 5 rows:\n", train.head())

# Missing values
print("\nMissing values:\n", train.isnull().sum())

# Target distribution
print("\nEmotional State Distribution:\n", train['emotional_state'].value_counts())

print("\nIntensity Stats:\n", train['intensity'].describe())