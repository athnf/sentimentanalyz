import joblib

model = joblib.load("sentiment_model.pkl")

tests = [
    "I love it, fantastic quality!",
    "This is the worst thing ever",
    "It's okay, nothing special"
]

for t in tests:
    pred = model.predict([t])[0]
    probs = model.predict_proba([t])[0]
    confidence = probs.max()
    print(f"Text: {t}")
    print(f"Prediction: {pred} (confidence: {confidence:.2f})")
    print("-" * 50)
