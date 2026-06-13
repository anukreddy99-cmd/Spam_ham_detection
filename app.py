import streamlit as st
import joblib
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from datetime import datetime

# ----------------------------
# PAGE CONFIG
# ----------------------------
st.set_page_config(
    page_title="Spam Shield AI",
    page_icon="🛡️",
    layout="wide"
)

# ----------------------------
# NLTK
# ----------------------------
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# ----------------------------
# PREPROCESS
# ----------------------------
def preprocess_text(text):

    text = text.lower()

    text = re.sub(r'[^a-zA-Z\s]', '', text)

    words = text.split()

    words = [word for word in words if word not in stop_words]

    words = [lemmatizer.lemmatize(word) for word in words]

    return " ".join(words)

# ----------------------------
# LOAD MODEL
# ----------------------------
@st.cache_resource
def load_model():
    saved = joblib.load("spam_detection_bow.pkl")
    return saved["model"], saved["vectorizer"]

model, vectorizer = load_model()

# ----------------------------
# CSS
# ----------------------------
st.markdown("""
<style>

.stApp{
background: linear-gradient(135deg,#0f172a,#1e293b);
}

.title{
text-align:center;
font-size:60px;
font-weight:800;
background:linear-gradient(90deg,#38bdf8,#818cf8);
-webkit-background-clip:text;
-webkit-text-fill-color:transparent;
}

.subtitle{
text-align:center;
font-size:18px;
color:#cbd5e1;
}

.block{
background:rgba(255,255,255,0.05);
padding:20px;
border-radius:20px;
backdrop-filter: blur(10px);
}

.spam{
background:#7f1d1d;
padding:25px;
border-radius:15px;
text-align:center;
font-size:30px;
font-weight:bold;
color:white;
}

.safe{
background:#14532d;
padding:25px;
border-radius:15px;
text-align:center;
font-size:30px;
font-weight:bold;
color:white;
}

</style>
""", unsafe_allow_html=True)

# ----------------------------
# HEADER
# ----------------------------
st.markdown("<div class='title'>🛡️ Spam Shield AI</div>",
            unsafe_allow_html=True)

st.markdown("<div class='subtitle'>Advanced NLP Spam Detection using KNN + Bag of Words</div>",
            unsafe_allow_html=True)

st.write("")

# ----------------------------
# SIDEBAR
# ----------------------------
with st.sidebar:

    st.title("📊 Dashboard")

    st.success("Model Loaded")

    st.info("""
    Model: KNN
    
    Vectorizer: Bag of Words
    
    Status: Active
    """)

    st.divider()

    st.subheader("Quick Samples")

    if st.button("🎁 Spam Example"):
        st.session_state.msg = "Congratulations! You've won a free vacation."

    if st.button("📱 Normal Example"):
        st.session_state.msg = "Let's meet tomorrow at 5 PM."

# ----------------------------
# HISTORY
# ----------------------------
if "history" not in st.session_state:
    st.session_state.history = []

# ----------------------------
# INPUT
# ----------------------------
message = st.text_area(
    "Enter Message",
    value=st.session_state.get("msg", ""),
    height=200
)

# ----------------------------
# ANALYZE
# ----------------------------
if st.button("🔍 Analyze Message", use_container_width=True):

    if message.strip() == "":
        st.warning("Please enter a message.")
    else:

        clean_text = preprocess_text(message)

        st.write("Processed Text:", clean_text)

        X = vectorizer.transform([clean_text])

        prediction = model.predict(X)[0]

        if prediction == 1:

            st.markdown(
                """
                <div class='spam'>
                🚨 SPAM DETECTED
                </div>
                """,
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                """
                <div class='safe'>
                ✅ SAFE MESSAGE
                </div>
                """,
                unsafe_allow_html=True
            )

        st.session_state.history.append({
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Prediction": "Spam" if prediction == 1 else "Safe"
        })

        st.write("")

        col1, col2, col3 = st.columns(3)

        col1.metric("Characters", len(message))
        col2.metric("Words", len(message.split()))
        col3.metric("Prediction",
                    "Spam" if prediction == 1 else "Safe")

# ----------------------------
# HISTORY TABLE
# ----------------------------
if st.session_state.history:

    st.write("")
    st.subheader("📜 Prediction History")

    df = pd.DataFrame(st.session_state.history[::-1])

    st.dataframe(
        df,
        use_container_width=True
    )

# ----------------------------
# FOOTER
# ----------------------------
st.divider()

st.caption(
    "Built with Streamlit • NLP • KNN • Bag of Words"
)