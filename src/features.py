import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack
from scipy.sparse import csr_matrix

# ---------------- LOAD CLEAN DATA ----------------
train = pd.read_csv("../data/train_clean.csv")
test = pd.read_csv("../data/test_clean.csv")

# ---------------- TEXT FEATURES ----------------
vectorizer = TfidfVectorizer(max_features=3000)

X_text_train = vectorizer.fit_transform(train['clean_text'])
X_text_test = vectorizer.transform(test['clean_text'])

print("Text features shape:", X_text_train.shape)

# ---------------- NUMERICAL FEATURES ----------------
num_cols = ['sleep_hours', 'energy_level', 'stress_level', 'duration_min']

X_num_train = train[num_cols].astype(float)
X_num_test = test[num_cols].astype(float)

# ---------------- CATEGORICAL FEATURES ----------------
cat_cols = [
    'ambience_type',
    'time_of_day',
    'previous_day_mood',
    'face_emotion_hint',
    'reflection_quality'
]

X_cat_train = pd.get_dummies(train[cat_cols], dtype=int)
X_cat_test = pd.get_dummies(test[cat_cols], dtype=int)

# Align columns
X_cat_test = X_cat_test.reindex(columns=X_cat_train.columns, fill_value=0)

print("Categorical features shape:", X_cat_train.shape)

# ---------------- COMBINE ALL FEATURES ----------------
X_train = hstack([
    X_text_train,
    csr_matrix(X_num_train.values),
    csr_matrix(X_cat_train.values)
])

X_test = hstack([
    X_text_test,
    csr_matrix(X_num_test.values),
    csr_matrix(X_cat_test.values)
])

print("Final feature shape:", X_train.shape)

# ---------------- TARGET VARIABLES ----------------
y_emotion = train['emotional_state']
y_intensity = train['intensity']

print("Targets loaded successfully")