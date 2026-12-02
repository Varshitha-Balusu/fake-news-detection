import joblib
import streamlit as st

MODEL_PATH = "artifacts/fake_news_model.joblib"

st.set_page_config(page_title="Fake News Classifier", page_icon="📰")
st.title("📰 Fake News Classifier")
st.write("Paste an article or headline and article text. The model returns a prediction based on its training data; it does not verify claims against sources.")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except FileNotFoundError:
    st.warning("The model has not been trained yet. Run `python train.py` first.")
    st.stop()

article = st.text_area("Article text", height=260, placeholder="Paste the article text here…")
if st.button("Classify article", type="primary"):
    if not article.strip():
        st.info("Paste some article text first.")
    else:
        prediction = model.predict([article])[0]
        probabilities = model.predict_proba([article])[0]
        confidence = max(probabilities)
        st.subheader(f"Prediction: {prediction.upper()}")
        st.caption(f"Model confidence: {confidence:.1%}. Confidence is not proof that the article is true or false.")
