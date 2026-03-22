from flask import Flask, request, jsonify
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack, csr_matrix
from xgboost import XGBClassifier, XGBRegressor
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)

# ---------------- LOAD DATA ----------------
train = pd.read_csv("../data/train_clean.csv")

# ---------------- TEXT CLEANING ----------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

# ---------------- FEATURE SETUP ----------------
vectorizer = TfidfVectorizer(max_features=3000)
X_text = vectorizer.fit_transform(train['clean_text'])

num_cols = ['sleep_hours', 'energy_level', 'stress_level', 'duration_min']
X_num = train[num_cols].astype(float)

cat_cols = [
    'ambience_type',
    'time_of_day',
    'previous_day_mood',
    'face_emotion_hint',
    'reflection_quality'
]

X_cat = pd.get_dummies(train[cat_cols], dtype=int)

# ---------------- COMBINE FEATURES ----------------
X_train = hstack([
    X_text,
    csr_matrix(X_num.values),
    csr_matrix(X_cat.values)
])

# ---------------- TARGETS ----------------
le = LabelEncoder()
y_emotion = le.fit_transform(train['emotional_state'])
y_intensity = train['intensity']

# ---------------- TRAIN MODELS ----------------
emotion_model = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')
emotion_model.fit(X_train, y_emotion)

intensity_model = XGBRegressor()
intensity_model.fit(X_train, y_intensity)

# ---------------- DECISION FUNCTION ----------------
def decide_action(emotion, intensity, stress, energy, time):
    if stress >= 4:
        return "box_breathing", "now"

    if energy <= 2:
        if time in ["night", "evening"]:
            return "rest", "tonight"
        return "rest", "within_15_min"

    if emotion == "overwhelmed":
        return "light_planning", "now"

    if emotion == "restless":
        return "movement", "within_15_min"

    if emotion == "focused":
        return "deep_work", "now"

    if emotion == "calm":
        return "pause", "later_today"

    return "pause", "later_today"

# ---------------- CORE MODEL FUNCTION ----------------
def run_model(data):
    df = pd.DataFrame([data])
    df['clean_text'] = df['text'].apply(clean_text)

    # TEXT
    X_text_input = vectorizer.transform(df['clean_text'])

    # NUM
    X_num_input = df[num_cols].astype(float)

    # CAT
    X_cat_input = pd.get_dummies(df[cat_cols], dtype=int)
    X_cat_input = X_cat_input.reindex(columns=X_cat.columns, fill_value=0)

    # COMBINE
    X_input = hstack([
        X_text_input,
        csr_matrix(X_num_input.values),
        csr_matrix(X_cat_input.values)
    ])

    # PREDICT
    emotion_pred = emotion_model.predict(X_input)
    emotion = le.inverse_transform(emotion_pred)[0]

    intensity = float(intensity_model.predict(X_input)[0])

    probs = emotion_model.predict_proba(X_input)
    confidence = float(probs.max())

    uncertain_flag = int(confidence < 0.6)

    action, timing = decide_action(
        emotion,
        intensity,
        data.get("stress_level", 3),
        data.get("energy_level", 3),
        data.get("time_of_day", "morning")
    )

    return {
        "predicted_state": emotion,
        "predicted_intensity": round(intensity, 2),
        "confidence": round(confidence, 3),
        "uncertain_flag": uncertain_flag,
        "what_to_do": action,
        "when_to_do": timing
    }

# ---------------- HOME ROUTE ----------------
@app.route("/")
def home():
    return "ArvyaX API is running 🚀 Use POST /predict to get predictions."

# ---------------- DEMO UI ----------------
@app.route("/demo")
def demo():
    return """
    <h2>ArvyaX Demo</h2>
    <form method="post" action="/predict_form">
        <input name="text" placeholder="Enter your thoughts"><br><br>
        Stress (1-5): <input name="stress_level" value="3"><br><br>
        Energy (1-5): <input name="energy_level" value="3"><br><br>
        <button type="submit">Predict</button>
    </form>
    """

# ---------------- FORM HANDLER ----------------
@app.route("/predict_form", methods=["POST"])
def predict_form():
    text = request.form.get("text")
    stress = int(request.form.get("stress_level", 3))
    energy = int(request.form.get("energy_level", 3))

    data = {
        "text": text,
        "sleep_hours": 6,
        "energy_level": energy,
        "stress_level": stress,
        "duration_min": 10,
        "ambience_type": "home",
        "time_of_day": "morning",
        "previous_day_mood": "neutral",
        "face_emotion_hint": "neutral",
        "reflection_quality": "low"
    }

    result = run_model(data)
    return result

# ---------------- API ROUTE ----------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json
        result = run_model(data)
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 400

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)