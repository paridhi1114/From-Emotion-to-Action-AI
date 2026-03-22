import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack, csr_matrix
from xgboost import XGBClassifier, XGBRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_absolute_error

# ---------------- LOAD DATA ----------------
train = pd.read_csv("../data/train_clean.csv")
test = pd.read_csv("../data/test_clean.csv")

# ---------------- TEXT ----------------
vectorizer = TfidfVectorizer(max_features=3000)

X_text_train = vectorizer.fit_transform(train['clean_text'])
X_text_test = vectorizer.transform(test['clean_text'])

# ---------------- NUM ----------------
num_cols = ['sleep_hours', 'energy_level', 'stress_level', 'duration_min']

X_num_train = train[num_cols].astype(float)
X_num_test = test[num_cols].astype(float)

# ---------------- CAT ----------------
cat_cols = [
    'ambience_type',
    'time_of_day',
    'previous_day_mood',
    'face_emotion_hint',
    'reflection_quality'
]

X_cat_train = pd.get_dummies(train[cat_cols], dtype=int)
X_cat_test = pd.get_dummies(test[cat_cols], dtype=int)

X_cat_test = X_cat_test.reindex(columns=X_cat_train.columns, fill_value=0)

# ---------------- COMBINE ----------------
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

# ---------------- TARGETS ----------------
le = LabelEncoder()
y_emotion = le.fit_transform(train['emotional_state'])
y_intensity = train['intensity']
# -------- SPLIT FOR EVALUATION --------
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_emotion, test_size=0.2, random_state=42
)

X_tr_i, X_val_i, y_tr_i, y_val_i = train_test_split(
    X_train, y_intensity, test_size=0.2, random_state=42
)

# ---------------- MODEL 1: EMOTION ----------------
emotion_model = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')
emotion_model.fit(X_tr, y_tr)
y_pred_val = emotion_model.predict(X_val)
print("Emotion Accuracy:", accuracy_score(y_val, y_pred_val))
# Predict
emotion_preds = emotion_model.predict(X_test)
emotion_probs = emotion_model.predict_proba(X_test)

# Convert back to labels
predicted_states = le.inverse_transform(emotion_preds)

# ---------------- MODEL 2: INTENSITY ----------------
intensity_model = XGBRegressor()
intensity_model.fit(X_tr_i, y_tr_i)
y_pred_i = intensity_model.predict(X_val_i)
print("Intensity MAE:", mean_absolute_error(y_val_i, y_pred_i))

predicted_intensity = intensity_model.predict(X_test)

# ---------------- CONFIDENCE ----------------
confidence = emotion_probs.max(axis=1)

# ---------------- UNCERTAINTY ----------------
uncertain_flag = (confidence < 0.6).astype(int)

# ---------------- SAVE OUTPUT ----------------
output = pd.DataFrame({
    "id": test["id"],
    "predicted_state": predicted_states,
    "predicted_intensity": predicted_intensity.round(2),
    "confidence": confidence.round(3),
    "uncertain_flag": uncertain_flag
})

output.to_csv("../outputs/predictions_step1.csv", index=False)

print("Model training and predictions done ✅")