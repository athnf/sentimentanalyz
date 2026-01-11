import csv
import nltk
from nltk.corpus import movie_reviews

OUTPUT = "data/dataset.csv"

def main():
    # make sure folder exists
    import os
    os.makedirs("data", exist_ok=True)

    rows = []
    for fileid in movie_reviews.fileids():
        label = movie_reviews.categories(fileid)[0]  # 'pos' or 'neg'
        text = " ".join(movie_reviews.words(fileid))

        # map labels
        label = "positive" if label == "pos" else "negative"

        rows.append((text, label))

    # save
    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label"])
        writer.writerows(rows)

    print(f"✅ Dataset built: {OUTPUT}")
    print(f"Total rows: {len(rows)}")

if __name__ == "__main__":
    main()
