import os
import re
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score


# =========================
# CONFIG
# =========================
BASE_DATASET_PATH = "data/dataset.csv"       # 2000 rows NLTK (pos/neg)
FEEDBACK_DATASET_PATH = "data/feedback.csv"  # your corrections (pos/neg/neutral)
MODEL_PATH = "sentiment_model.pkl"

# How much your feedback should influence learning
FEEDBACK_WEIGHT = 6  # feedback rows duplicated 6x

# Neutral handling
AUTO_GENERATE_NEUTRAL = True
MIN_NEUTRAL_SAMPLES = 150  # minimum neutral samples to stabilize 3-class training


# =========================
# HELPERS
# =========================
def clean_text(s: str) -> str:
    """Simple cleaning to reduce garbage tokens."""
    s = str(s)
    s = s.replace("\n", " ").replace("\r", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def generate_neutral_samples(n: int) -> pd.DataFrame:
    """
    Generate neutral factual statements (synthetic neutral).
    This is VERY useful when your neutral feedback is tiny.
    """
    templates = [
        "The office announced updated operating hours starting next Monday.",
        "The schedule will be applied to selected departments.",
        "The policy will take effect next week.",
        "The information is available on the official website.",
        "Citizens are advised to check the announcement before visiting.",
        "The service is available during standard operating hours.",
        "The update will be rolled out gradually across regions.",
        "The system maintenance is scheduled for this weekend.",
        "The program will continue until the end of the year.",
        "A public notice was released earlier today."
    ]

    # Just repeat templates to reach n
    texts = [templates[i % len(templates)] for i in range(n)]
    return pd.DataFrame({"text": texts, "label": ["neutral"] * n})


def safe_read_csv(path: str) -> pd.DataFrame:
    """
    Robust CSV reader:
    - handles broken rows caused by commas in text
    - uses python engine + skips bad lines
    """
    if not os.path.exists(path):
        return pd.DataFrame(columns=["text", "label"])

    return pd.read_csv(
        path,
        engine="python",
        on_bad_lines="skip"  # skip broken rows
    )



# =========================
# DATA LOADING
# =========================
def load_combined_dataset() -> pd.DataFrame:
    """
    Build training dataset:
    - Base dataset: NLTK movie reviews (positive/negative)
    - Feedback dataset: your corrections (positive/neutral/negative), weighted
    - Neutral samples: auto generated if needed
    """
    # BASE dataset
    base = safe_read_csv(BASE_DATASET_PATH)
    if len(base) == 0:
        raise FileNotFoundError(
            f"Base dataset not found/empty at: {BASE_DATASET_PATH}"
        )

    base = base[["text", "label"]].copy()
    base["text"] = base["text"].apply(clean_text)
    base["label"] = base["label"].astype(str).str.lower()

    # Keep only pos/neg (base doesn't have neutral)
    base = base[base["label"].isin(["positive", "negative"])]

    # FEEDBACK dataset
    fb = safe_read_csv(FEEDBACK_DATASET_PATH)
    if len(fb) > 0:
        # allow feedback.csv columns: text,label,timestamp
        fb = fb.copy()
        fb.columns = [c.strip().lower() for c in fb.columns]

        if "text" not in fb.columns or "label" not in fb.columns:
            raise ValueError("feedback.csv must include at least columns: text,label")

        fb = fb[["text", "label"]].copy()
        fb["text"] = fb["text"].apply(clean_text)
        fb["label"] = fb["label"].astype(str).str.lower()
        fb = fb[fb["label"].isin(["positive", "neutral", "negative"])]

    else:
        fb = pd.DataFrame(columns=["text", "label"])

    # Weight feedback strongly
    if len(fb) > 0:
        fb_weighted = pd.concat([fb] * FEEDBACK_WEIGHT, ignore_index=True)
    else:
        fb_weighted = fb

    # Combine base + feedback
    combined = pd.concat([base, fb_weighted], ignore_index=True)

    # Neutral stabilization
    label_counts = combined["label"].value_counts().to_dict()
    neutral_count = label_counts.get("neutral", 0)

    if AUTO_GENERATE_NEUTRAL and neutral_count < MIN_NEUTRAL_SAMPLES:
        missing = MIN_NEUTRAL_SAMPLES - neutral_count
        neutral_df = generate_neutral_samples(missing)
        combined = pd.concat([combined, neutral_df], ignore_index=True)

    # Final cleanup
    combined = combined.dropna()
    combined["text"] = combined["text"].astype(str)
    combined["label"] = combined["label"].astype(str)

    # Remove duplicates (optional)
    combined = combined.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)

    return combined


# =========================
# TRAINING
# =========================
def train_and_save(df: pd.DataFrame):
    X = df["text"].tolist()
    y = df["label"].tolist()

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),  # huge improvement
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

    print("\n🔥 RETRAIN FINISHED")
    print("Accuracy:", round(acc, 4))
    print("\nClassification report:")
    print(classification_report(y_test, preds))

    joblib.dump(model, MODEL_PATH)
    print(f"\n✅ Model saved to: {MODEL_PATH}")


def main():
    print("=== SentimentAnalyzer: Retrain Upgrade (3-Class) ===\n")

    df = load_combined_dataset()

    print("✅ Total training rows:", len(df))
    print("\nLabel distribution:")
    print(df["label"].value_counts())

    # sanity check
    labels = set(df["label"].unique())
    if not {"positive", "neutral", "negative"}.issubset(labels):
        raise ValueError(f"Dataset missing required labels. Found: {labels}")

    train_and_save(df)


if __name__ == "__main__":
    main()
