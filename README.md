# 🧠 Emotion Detector — NLP Project

> A Machine Learning web app that detects **emotions from text** using Natural Language Processing.  
> Built with Python, Scikit-learn, and Streamlit.

🔴 **Live Demo:** [Click here to try it](https://your-app-name.streamlit.app) ← *deploy karne ke baad apna link yahan daalo*

---

## 📸 Features

- 🔍 Real-time emotion detection from any text
- 📊 Probability breakdown for all 6 emotions
- 📋 Prediction history tracking
- 💡 Example sentences to try instantly

---

## 🎭 Detectable Emotions

| Emotion  | Emoji | Training Samples |
|----------|-------|-----------------|
| Joy      | 😄    | 5,362           |
| Sadness  | 😢    | 4,666           |
| Anger    | 😡    | 2,159           |
| Fear     | 😨    | 1,937           |
| Love     | ❤️    | 1,304           |
| Surprise | 😲    | 572             |

---

## 🔧 How It Works

```
User Input Text
      ↓
TF-IDF Vectorizer  →  Converts words into numerical feature vectors
      ↓
Logistic Regression  →  Calculates probability for each emotion
      ↓
Result: Predicted Emotion + Confidence Score
```

---

## 📊 Model Details

| Property | Value |
|----------|-------|
| Algorithm | Logistic Regression |
| Regularization | L2 |
| Vectorizer | TF-IDF (unigrams) |
| Training Accuracy | **93%** |
| Dataset Size | 16,000 sentences |
| Output Classes | 6 emotions |

---

## 🚀 Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/bhupendra-ds27/emotion-detector.git
cd emotion-detector

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

App opens at: **http://localhost:8501**

---

## 📁 Project Structure

```
emotion-detector/
├── app.py              ← Streamlit web app (UI + prediction logic)
├── model.pkl           ← Trained Logistic Regression model
├── vectorizer.pkl      ← Fitted TF-IDF Vectorizer
├── requirements.txt    ← Python dependencies
└── README.md           ← Project documentation
```

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red?logo=streamlit)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-orange?logo=scikit-learn)
![GitHub](https://img.shields.io/badge/GitHub-bhupendra--ds27-black?logo=github)

---

## 👨‍💻 Author

**Bhupendra Chouhan**  
📧 priyanshuchouhan342@gmail.com  
🔗 [LinkedIn](https://www.linkedin.com/in/bhupendra-chouhan-4570663b2) | [GitHub](https://github.com/bhupendra-ds27)

---

*⭐ If you found this project helpful, please give it a star!*
