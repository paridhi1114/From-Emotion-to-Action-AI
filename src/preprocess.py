import pandas as pd
import re

# Load data
train = pd.read_csv("../data/train.csv")
test = pd.read_csv("../data/test.csv")

# -------- HANDLE MISSING VALUES --------

# Numerical → fill with median
num_cols = ['sleep_hours', 'energy_level', 'stress_level', 'duration_min']

for col in num_cols:
    train[col] = train[col].fillna(train[col].median())
    test[col] = test[col].fillna(train[col].median())

# Categorical → fill with 'unknown'
cat_cols = [
    'ambience_type',
    'time_of_day',
    'previous_day_mood',
    'face_emotion_hint',
    'reflection_quality'
]

for col in cat_cols:
    train[col] = train[col].fillna('unknown')
    test[col] = test[col].fillna('unknown')

# -------- TEXT CLEANING --------

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

train['clean_text'] = train['journal_text'].apply(clean_text)
test['clean_text'] = test['journal_text'].apply(clean_text)

# Preview
print(train[['journal_text', 'clean_text']].head())

# Optional: Save cleaned data (recommended)
train.to_csv("../data/train_clean.csv", index=False)
test.to_csv("../data/test_clean.csv", index=False)