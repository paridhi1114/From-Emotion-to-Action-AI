# Edge Deployment Plan

## 📱 Objective

Design a lightweight, efficient system that can run on-device (mobile / edge) with minimal latency while maintaining reasonable performance.

---

## ⚙️ Model Selection

For edge deployment, model size and speed are critical.

* Emotion Model → Logistic Regression (instead of XGBoost)
* Intensity Model → Linear Regression

### Why?

* Smaller memory footprint
* Faster inference
* Easier to deploy on-device

---

## 🧠 Feature Pipeline

* Text → TF-IDF (pre-fitted and stored locally)
* Metadata → simple numerical + categorical encoding

The vectorizer and encoders will be saved and reused during inference.

---

## ⚡ Latency Considerations

* Prediction time target: **<100 ms**
* No network calls (fully offline)
* Preloaded models ensure instant response

---

## 📦 Model Size

* TF-IDF vectorizer + models ≈ **10–20 MB**
* Suitable for mobile deployment

---

## 🔋 Trade-offs

| Factor           | Choice   |
| ---------------- | -------- |
| Accuracy         | Moderate |
| Speed            | High     |
| Interpretability | High     |
| Scalability      | Good     |

We prioritize **speed and reliability** over maximum accuracy.

---

## 🧩 Handling Edge Cases

### 1. Very Short Input ("ok", "fine")

* Fallback to metadata (stress, energy, sleep)

---

### 2. Missing Values

* Use default values (median / "unknown")

---

### 3. Conflicting Signals

* Prioritize stress and energy over text

---

### 4. Low Confidence Predictions

* Use `uncertain_flag`
* Provide safe fallback actions (e.g., "pause", "breathing")

---

## 🔄 System Flow (On Device)

```id="flowedge"
User Input
   ↓
Preprocessing (lightweight)
   ↓
Feature Extraction (TF-IDF + metadata)
   ↓
Model Prediction
   ↓
Confidence Check
   ↓
Decision Engine
   ↓
Action + Timing Output
```

---

## 🚀 Future Edge Improvements

* Quantized models (reduce size further)
* Distilled transformer models (TinyBERT)
* On-device personalization
* Incremental learning based on user behavior

---

## 💡 Final Thought

Edge deployment requires balancing performance with efficiency.
This system is designed to be **fast, reliable, and practical**, making it suitable for real-world wellness applications.
