import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

DATASET = "data/dataset_id_300.csv"
MODEL_PATH = "sentiment_model.pkl"

def main():
    df = pd.read_csv(DATASET).dropna()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str)

    X = df["text"].tolist()
    y = df["label"].tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )),
        ("clf", LogisticRegression(
            max_iter=3000,
            class_weight="balanced"
        ))
    ])

    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)

    print("✅ Indo retrain finished")
    print("Accuracy:", round(acc, 4))
    print("\nClassification report:\n")
    print(classification_report(y_test, preds))

    joblib.dump(model, MODEL_PATH)
    print("\n✅ Model saved to:", MODEL_PATH)

if __name__ == "__main__":
    main()
