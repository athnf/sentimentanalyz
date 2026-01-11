import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Mini dataset super sederhana (buat ngetes pipeline dulu)
data = [
    ("I love this product, it's amazing!", "positive"),
    ("Best service ever, highly recommended!", "positive"),
    ("So good, I'm very satisfied.", "positive"),
    ("This is okay, nothing special.", "neutral"),
    ("Not bad, not great.", "neutral"),
    ("It's average.", "neutral"),
    ("I hate this, worst experience.", "negative"),
    ("Terrible service, very disappointed.", "negative"),
    ("This is the worst product I have ever bought.", "negative"),
]

texts = [x[0] for x in data]
labels = [x[1] for x in data]

model = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english")),
    ("clf", LogisticRegression(max_iter=200)),
])

model.fit(texts, labels)

joblib.dump(model, "sentiment_model.pkl")
print("✅ Model trained and saved as sentiment_model.pkl")
import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Mini dataset super sederhana (buat ngetes pipeline dulu)
data = [
    ("I love this product, it's amazing!", "positive"),
    ("Best service ever, highly recommended!", "positive"),
    ("So good, I'm very satisfied.", "positive"),
    ("This is okay, nothing special.", "neutral"),
    ("Not bad, not great.", "neutral"),
    ("It's average.", "neutral"),
    ("I hate this, worst experience.", "negative"),
    ("Terrible service, very disappointed.", "negative"),
    ("This is the worst product I have ever bought.", "negative"),
]

texts = [x[0] for x in data]
labels = [x[1] for x in data]

model = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english")),
    ("clf", LogisticRegression(max_iter=200)),
])

model.fit(texts, labels)

joblib.dump(model, "sentiment_model.pkl")
print("✅ Model trained and saved as sentiment_model.pkl")
