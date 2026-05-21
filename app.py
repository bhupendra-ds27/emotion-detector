import streamlit as st
import pickle
import numpy as np
import warnings
import pandas as pd

warnings.filterwarnings("ignore")

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Emotion Detector | NLP Project",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ─── Label Mapping ────────────────────────────────────────────────────────────
LABEL_MAP = {0: "sadness", 1: "anger", 2: "love", 3: "surprise", 4: "fear", 5: "joy"}

EMOTION_CONFIG = {
    "joy":      {"emoji": "😄", "color": "#FFD700", "bg": "#FFF9E6", "desc": "Happy & Positive"},
    "sadness":  {"emoji": "😢", "color": "#6495ED", "bg": "#EBF1FF", "desc": "Sad & Down"},
    "anger":    {"emoji": "😡", "color": "#FF4500", "bg": "#FFF0EB", "desc": "Angry & Frustrated"},
    "fear":     {"emoji": "😨", "color": "#9370DB", "bg": "#F5EFFF", "desc": "Scared & Anxious"},
    "love":     {"emoji": "❤️",  "color": "#FF69B4", "bg": "#FFF0F5", "desc": "Loving & Affectionate"},
    "surprise": {"emoji": "😲", "color": "#20B2AA", "bg": "#EAFAF9", "desc": "Surprised & Amazed"},
}

# ─── Load Model ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

model, vectorizer = load_model()

def predict_emotion(text):
    X = vectorizer.transform([text])
    pred_idx = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    emotion = LABEL_MAP[pred_idx]
    proba_dict = {LABEL_MAP[i]: float(p) for i, p in enumerate(proba)}
    return emotion, proba_dict

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .result-card {
        border-radius: 16px;
        padding: 28px;
        margin: 16px 0;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        border-left: 6px solid;
    }
    .emotion-emoji { font-size: 72px; line-height: 1.2; }
    .emotion-label { font-size: 34px; font-weight: 800; text-transform: capitalize; }
    .emotion-desc  { font-size: 16px; color: #666; margin-top: 4px; }
    .confidence-tag {
        display: inline-block;
        background: #E8F5E9;
        color: #2E7D32;
        border-radius: 20px;
        padding: 4px 18px;
        font-size: 15px;
        font-weight: 600;
        margin-top: 12px;
    }
    .history-item {
        background: white;
        border-radius: 10px;
        padding: 10px 16px;
        margin: 6px 0;
        border-left: 4px solid;
        font-size: 14px;
    }
    .stat-box {
        background: white;
        border-radius: 12px;
        padding: 14px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.07);
    }
    .stat-num { font-size: 28px; font-weight: 800; }
    .stat-label { font-size: 12px; color: #888; margin-top: 2px; }
</style>
""", unsafe_allow_html=True)

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 About This Project")
    st.markdown("""
**Emotion Detection using NLP**

Trained on **16,000 text samples** to classify sentences into 6 emotions using classical ML.

---
**🔧 Tech Stack**
| Component | Tool |
|-----------|------|
| Language | Python |
| ML Model | Logistic Regression |
| Vectorizer | TF-IDF |
| UI | Streamlit |

---
**📊 Dataset Distribution**
""")
    dist_data = pd.DataFrame({
        "Emotion": ["joy", "sadness", "anger", "fear", "love", "surprise"],
        "Count": [5362, 4666, 2159, 1937, 1304, 572]
    })
    st.bar_chart(dist_data.set_index("Emotion"), color="#6495ED", height=200)

    st.markdown("""
---
**🎯 Model Performance**
- Training Accuracy: **93%**
- Algorithm: Logistic Regression
- Feature: TF-IDF (unigrams)
- Labels: 6 emotion classes

---
**💡 How It Works**
1. Text → TF-IDF features
2. Features → Logistic Regression
3. Outputs probabilities for all 6 emotions
4. Highest probability = predicted emotion
""")

# ─── Main UI ──────────────────────────────────────────────────────────────────
st.title("🧠 Emotion Detector")
st.markdown("*Detect emotions from text using Natural Language Processing & Machine Learning*")

# Stats row
s1, s2, s3, s4 = st.columns(4)
s1.markdown('<div class="stat-box"><div class="stat-num">16K</div><div class="stat-label">Training Samples</div></div>', unsafe_allow_html=True)
s2.markdown('<div class="stat-box"><div class="stat-num">6</div><div class="stat-label">Emotions</div></div>', unsafe_allow_html=True)
s3.markdown('<div class="stat-box"><div class="stat-num">93%</div><div class="stat-label">Accuracy</div></div>', unsafe_allow_html=True)
s4.markdown('<div class="stat-box"><div class="stat-num">LR</div><div class="stat-label">Algorithm</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Initialize history
if "history" not in st.session_state:
    st.session_state.history = []

# Input area
user_input = st.text_area(
    "✍️ Enter your text here:",
    placeholder="e.g. I feel so excited about this new opportunity!",
    height=110,
)

col_btn, col_clr = st.columns([3, 1])
analyze_btn = col_btn.button("🔍 Analyze Emotion", type="primary", use_container_width=True)
clear_btn   = col_clr.button("🗑️ Clear", use_container_width=True)

if clear_btn:
    st.rerun()

# Example sentences
st.markdown("**💬 Try an example:**")
ec = st.columns(3)
examples = [
    "I feel so happy today!",
    "This makes me so angry",
    "I am really scared",
    "I love spending time with you",
    "I feel really sad and lonely",
    "Oh wow I never expected this!",
]
clicked_example = None
for i, ex in enumerate(examples):
    if ec[i % 3].button(ex, key=f"ex_{i}"):
        clicked_example = ex

if clicked_example:
    user_input = clicked_example
    analyze_btn = True

# ─── Prediction ───────────────────────────────────────────────────────────────
if analyze_btn and user_input.strip():
    text = user_input.strip()
    emotion, proba_dict = predict_emotion(text)
    cfg = EMOTION_CONFIG[emotion]
    confidence = proba_dict[emotion] * 100

    # Save to history
    st.session_state.history.insert(0, {
        "text": text[:65] + ("…" if len(text) > 65 else ""),
        "emotion": emotion,
        "confidence": confidence,
    })
    if len(st.session_state.history) > 8:
        st.session_state.history.pop()

    # Result card
    st.markdown(f"""
    <div class="result-card" style="background:{cfg['bg']}; border-color:{cfg['color']};">
        <div class="emotion-emoji">{cfg['emoji']}</div>
        <div class="emotion-label" style="color:{cfg['color']}">{emotion.upper()}</div>
        <div class="emotion-desc">{cfg['desc']}</div>
        <br>
        <span class="confidence-tag">✅ Confidence: {confidence:.1f}%</span>
    </div>
    """, unsafe_allow_html=True)

    # Probability breakdown using native Streamlit bar chart
    st.markdown("#### 📊 Emotion Probability Breakdown")
    sorted_proba = dict(sorted(proba_dict.items(), key=lambda x: x[1], reverse=True))
    df_proba = pd.DataFrame({
        "Emotion": [f"{EMOTION_CONFIG[e]['emoji']} {e.capitalize()}" for e in sorted_proba],
        "Probability": [round(v * 100, 1) for v in sorted_proba.values()]
    }).set_index("Emotion")

    st.bar_chart(
        df_proba,
        color="#6495ED",
        height=260,
        horizontal=True,
    )

    # Show all probabilities as metric tiles
    mc = st.columns(3)
    for i, (emo, prob) in enumerate(sorted_proba.items()):
        ecfg = EMOTION_CONFIG[emo]
        mc[i % 3].metric(
            label=f"{ecfg['emoji']} {emo.capitalize()}",
            value=f"{prob*100:.1f}%",
            delta="Predicted ✓" if emo == emotion else None,
        )

elif analyze_btn:
    st.warning("⚠️ Please enter some text before analyzing.")

# ─── History ──────────────────────────────────────────────────────────────────
if st.session_state.history:
    st.markdown("---")
    col_h, col_clrhist = st.columns([4, 1])
    col_h.markdown("#### 📋 Recent Predictions")
    if col_clrhist.button("Clear History", key="clrhist"):
        st.session_state.history = []
        st.rerun()

    for item in st.session_state.history:
        cfg = EMOTION_CONFIG[item["emotion"]]
        st.markdown(f"""
        <div class="history-item" style="border-color:{cfg['color']}">
            {cfg['emoji']} <b style="color:{cfg['color']}">{item['emotion'].capitalize()}</b>
            ({item['confidence']:.0f}%) &nbsp;—&nbsp;
            <span style="color:#555">{item['text']}</span>
        </div>
        """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown(
    "<center><small>Built with ❤️ using Streamlit + Scikit-learn &nbsp;|&nbsp; "
    "NLP Emotion Detection Project</small></center>",
    unsafe_allow_html=True
)
