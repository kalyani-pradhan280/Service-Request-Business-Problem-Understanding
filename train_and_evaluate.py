"""Train and evaluate the demo classification and priority models."""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

data = pd.read_csv("data/service_requests.csv")
X_train, X_test, y_cat_train, y_cat_test, y_pri_train, y_pri_test = train_test_split(
    data["request_text"], data["category"], data["priority"],
    test_size=0.25, random_state=42, stratify=data["category"]
)

def make_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])

category_model = make_model()
priority_model = make_model()
category_model.fit(X_train, y_cat_train)
priority_model.fit(X_train, y_pri_train)

cat_pred = category_model.predict(X_test)
pri_pred = priority_model.predict(X_test)

print("CATEGORY MODEL")
print("Accuracy:", round(accuracy_score(y_cat_test, cat_pred), 3))
print(classification_report(y_cat_test, cat_pred, zero_division=0))
print("PRIORITY MODEL")
print("Accuracy:", round(accuracy_score(y_pri_test, pri_pred), 3))
print(classification_report(y_pri_test, pri_pred, zero_division=0))
