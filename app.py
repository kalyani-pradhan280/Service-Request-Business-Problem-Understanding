import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

st.set_page_config(page_title="AI Service Request Prioritisation", page_icon="🛠️", layout="centered")

@st.cache_resource
def load_models():
    data = pd.read_csv("data/service_requests.csv")
    category_model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])
    priority_model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])
    category_model.fit(data["request_text"], data["category"])
    priority_model.fit(data["request_text"], data["priority"])
    return category_model, priority_model, data

st.title("AI Service Request Prioritisation System")
st.write("Enter a service request. The demo machine-learning models will suggest its category and priority.")
st.info("Demo note: models are trained on the sample dataset included with this project. Replace it with reviewed, real project data before using predictions for real decisions.")

try:
    category_model, priority_model, data = load_models()
except Exception as e:
    st.error("Could not load the sample dataset. Make sure data/service_requests.csv is present.")
    st.stop()

request = st.text_area("Describe the service request", placeholder="Example: The Wi-Fi is not working in the computer lab...", height=130)

if st.button("Classify and prioritise", type="primary", use_container_width=True):
    if len(request.strip()) < 8:
        st.warning("Please enter a little more detail about the request.")
    else:
        category = category_model.predict([request])[0]
        priority = priority_model.predict([request])[0]
        st.subheader("Prediction")
        col1, col2 = st.columns(2)
        col1.metric("Suggested category", category)
        col2.metric("Suggested priority", priority)
        st.caption("These are model suggestions, not guaranteed decisions. A staff member should review urgent or safety-related requests.")

with st.expander("About this project"):
    st.write("The system uses TF-IDF text features and Logistic Regression classifiers to predict a service-request category and priority.")
    st.write(f"Sample records available: {len(data)}")
    st.write("Categories: " + ", ".join(sorted(data["category"].unique())))
    st.write("Priorities: High, Medium, Low")
