# ArvyaX ML Internship Assignment

### From Understanding Humans → To Guiding Them

---

## 🧩 Problem Overview

This project aims to build an intelligent system that goes beyond simple prediction.
The goal is to:

* Understand human emotional state from noisy and short journal inputs
* Estimate emotional intensity
* Make meaningful decisions about what the user should do
* Guide users toward better mental states

The challenge lies in handling:

* messy text
* missing values
* conflicting signals
* imperfect labels

---

## ⚙️ Approach

The system is designed as a **multi-stage pipeline**:

1. **Preprocessing**

   * Handled missing values (median for numerical, "unknown" for categorical)
   * Cleaned text (lowercasing, removing noise)

2. **Feature Engineering**

   * Text → TF-IDF representation
   * Numerical features → sleep, stress, energy, duration
   * Categorical features → one-hot encoding
   * Combined all features into a unified representation

3. **Modeling**

   * Emotion prediction → XGBoost Classifier
   * Intensity prediction → XGBoost Regressor

4. **Uncertainty Modeling**

   * Confidence derived from prediction probabilities
   * Low confidence predictions flagged as uncertain

5. **Decision Engine (Core)**

   * Designed a rule-based system using:

     * emotional state
     * intensity
     * stress
     * energy
     * time of day
   * Generates:

     * what_to_do
     * when_to_do

---

## 🧠 Key Idea

Instead of treating this as a pure ML problem, the system is designed as a **decision-making assistant**.

* Text captures emotional nuance
* Metadata captures physiological and contextual signals
* Decision engine converts predictions into actionable guidance

---

## 📊 Model Performance

* Emotion Accuracy: ~68%
* Intensity MAE: ~1.36

Given the subjective and noisy nature of emotional data, the focus was on building a **robust and interpretable system** rather than maximizing raw accuracy.

---

## 🔍 Feature Importance Insights

* **Text features**: Primary signal for emotional understanding
* **Stress level**: Strong indicator of urgency
* **Energy level**: Determines action type
* **Sleep hours**: Reflects underlying fatigue
* **Time of day**: Influences timing of recommendation

Combining text with metadata improved stability in ambiguous cases.

---

## 🧪 Ablation Study

Two setups were compared:

1. **Text-only model**
2. **Text + metadata model**

Result:

* Text-only → struggled with ambiguous inputs
* Combined model → more stable and context-aware predictions

---

## ⚠️ Limitations

* Short and vague inputs reduce prediction reliability
* Some labels are inherently subjective
* Rule-based decision system may not generalize perfectly

---

## 🚀 Future Improvements

* Use transformer-based models (BERT) for better text understanding
* Personalize recommendations based on user history
* Replace rule-based decisions with learned policies
* Improve intensity prediction with ordinal modeling

---

## 🧩 How to Run

1. Install dependencies:

```
pip install pandas numpy scikit-learn xgboost scipy
```

2. Run pipeline:

```
python preprocess.py  
python features.py  
python train_model.py  
python decision.py  
```

3. Output file:

```
outputs/final_predictions.csv
```

---

---

## 🌐 API Demo (Bonus)

In addition to the ML pipeline, I implemented a lightweight Flask API to simulate real-world usage.

### Endpoint

* `POST /predict`

### Input (JSON)

```json
{
  "text": "I feel very stressed and tired today",
  "sleep_hours": 4,
  "energy_level": 2,
  "stress_level": 5,
  "duration_min": 10,
  "ambience_type": "home",
  "time_of_day": "morning",
  "previous_day_mood": "tired",
  "face_emotion_hint": "sad",
  "reflection_quality": "low"
}
```

### Output

```json
{
  "predicted_state": "overwhelmed",
  "predicted_intensity": 3.8,
  "confidence": 0.72,
  "uncertain_flag": 0,
  "what_to_do": "box_breathing",
  "when_to_do": "now"
}
```

### Demo UI

A simple browser-based interface is also available:

* Visit: `http://127.0.0.1:5000/demo`
* Enter user input and get predictions instantly

---

This demonstrates how the system can be integrated into real applications such as wellness apps or mental health assistants.


## 💡 Final Note

This system is designed to reflect real-world AI challenges:
handling uncertainty, reasoning under imperfect data, and guiding human behavior rather than just predicting it.
