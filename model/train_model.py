# train_model.py
# Trains TWO classifiers:
#   1. issue_type_model: predicts the category (Contamination, Leakage, etc.)
#   2. severity_model: predicts the priority (Critical, High, Medium, Low)
# Both use TF-IDF text vectorization + Logistic Regression.

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from train_data import data

texts = [row[0] for row in data]
issue_types = [row[1] for row in data]
severities = [row[2] for row in data]

# Shared TF-IDF vectorizer (fit once, used for both models)
vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),   # unigrams + bigrams capture phrases like "sewage mixing"
    max_features=2000
)
X = vectorizer.fit_transform(texts)

# ---------- Train issue type classifier ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, issue_types, test_size=0.2, random_state=42
)
issue_model = LogisticRegression(max_iter=1000)
issue_model.fit(X_train, y_train)
issue_preds = issue_model.predict(X_test)
print(f"Issue Type Accuracy: {accuracy_score(y_test, issue_preds):.2f}")

# ---------- Train severity classifier ----------
X_train2, X_test2, y_train2, y_test2 = train_test_split(
    X, severities, test_size=0.2, random_state=42
)
severity_model = LogisticRegression(max_iter=1000)
severity_model.fit(X_train2, y_train2)
severity_preds = severity_model.predict(X_test2)
print(f"Severity Accuracy: {accuracy_score(y_test2, severity_preds):.2f}")

# Refit both models on FULL data before saving (better for small datasets / real use)
issue_model_full = LogisticRegression(max_iter=1000)
issue_model_full.fit(X, issue_types)

severity_model_full = LogisticRegression(max_iter=1000)
severity_model_full.fit(X, severities)

# Save vectorizer + both models
joblib.dump(vectorizer, "vectorizer.pkl")
joblib.dump(issue_model_full, "issue_model.pkl")
joblib.dump(severity_model_full, "severity_model.pkl")

print("\nModel training complete. Saved: vectorizer.pkl, issue_model.pkl, severity_model.pkl")
