"""
Task 2 — Data Preprocessing Pipeline
=====================================
Loads the Wikipedia Movie Plots dataset, cleans genres, preprocesses
plot text, and produces TF-IDF features ready for model training.

Dataset: https://www.kaggle.com/datasets/jrobischon/wikipedia-movie-plots
Expected file: task2_ml/data/wiki_movie_plots.csv

Usage:
    python task2_ml/src/preprocess.py          # run standalone to inspect
    from preprocess import load_and_preprocess  # import in train.py
"""

import os
import re
import string

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

import nltk

# Download required NLTK data (one-time)
for resource in ["stopwords", "wordnet"]:
    try:
        nltk.data.find(f"corpora/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ── Configuration ────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
DEFAULT_CSV = os.path.join(DATA_DIR, "wiki_movie_plots.csv")

# Top genres to keep (rest are dropped to avoid noise / class imbalance)
TOP_GENRES = [
    "drama", "comedy", "horror", "action", "thriller",
    "romance", "crime", "science fiction", "adventure", "animation",
]

TFIDF_MAX_FEATURES = 10_000
TFIDF_NGRAM_RANGE = (1, 2)
TEST_SIZE = 0.2
RANDOM_STATE = 42

_stop_words = set(stopwords.words("english"))
_lemmatizer = WordNetLemmatizer()


# ── Text cleaning ────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    """Lowercase, remove punctuation/numbers, lemmatize, remove stopwords."""
    text = text.lower()
    text = re.sub(r"\[.*?\]", "", text)           # remove [citations]
    text = re.sub(r"http\S+", "", text)            # remove URLs
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)                # remove numbers
    tokens = text.split()
    tokens = [_lemmatizer.lemmatize(w) for w in tokens if w not in _stop_words and len(w) > 2]
    return " ".join(tokens)


# ── Genre normalization ──────────────────────────────────────────────
def normalize_genre(genre: str) -> str:
    """Map raw genre strings to one of the TOP_GENRES or 'other'."""
    genre = genre.lower().strip()

    # Direct match
    if genre in TOP_GENRES:
        return genre

    # Partial / alias matching
    mapping = {
        "sci-fi": "science fiction",
        "romantic": "romance",
        "romantic comedy": "comedy",
        "romantic drama": "drama",
        "comedy-drama": "comedy",
        "crime fiction": "crime",
        "crime thriller": "thriller",
        "action/adventure": "action",
        "action thriller": "action",
        "mystery": "thriller",
        "suspense": "thriller",
        "animated": "animation",
        "war": "action",
        "western": "adventure",
        "musical": "drama",
        "biographical": "drama",
        "historical": "drama",
        "sports": "drama",
        "family": "comedy",
        "fantasy": "adventure",
    }

    if genre in mapping:
        return mapping[genre]

    # Check if any top genre is a substring
    for tg in TOP_GENRES:
        if tg in genre:
            return tg

    return "other"


# ── Main preprocessing pipeline ─────────────────────────────────────
def load_and_preprocess(csv_path: str = DEFAULT_CSV, verbose: bool = True):
    """
    Full preprocessing pipeline.

    Returns
    -------
    X_train, X_test : sparse matrices (TF-IDF)
    y_train, y_test : numpy arrays (encoded labels)
    vectorizer : fitted TfidfVectorizer
    label_encoder : fitted LabelEncoder
    df : the cleaned DataFrame (for inspection / EDA)
    """
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}\n"
            f"Download from: https://www.kaggle.com/datasets/jrobischon/wikipedia-movie-plots\n"
            f"Place the CSV file in: {DATA_DIR}/"
        )

    # Load
    df = pd.read_csv(csv_path)
    if verbose:
        print(f"[i] Raw dataset: {len(df)} rows, columns: {list(df.columns)}")

    # Standardize column names
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Identify the plot and genre columns
    plot_col = "plot"
    genre_col = "genre"

    # Drop rows with missing plot or genre
    df = df.dropna(subset=[plot_col, genre_col]).copy()

    # Normalize genres
    df["genre_clean"] = df[genre_col].apply(normalize_genre)
    df = df[df["genre_clean"] != "other"].copy()

    if verbose:
        print(f"[i] After genre filtering: {len(df)} rows")
        print(f"[i] Genre distribution:\n{df['genre_clean'].value_counts().to_string()}\n")

    # Clean plot text
    if verbose:
        print("[*] Cleaning plot text (this may take a moment) ...")
    df["plot_clean"] = df[plot_col].astype(str).apply(clean_text)

    # Drop very short plots (< 20 words after cleaning)
    df = df[df["plot_clean"].str.split().str.len() >= 20].copy()

    if verbose:
        print(f"[i] After text cleaning: {len(df)} rows")

    # Encode labels
    label_encoder = LabelEncoder()
    df["label"] = label_encoder.fit_transform(df["genre_clean"])

    # TF-IDF vectorization
    vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        sublinear_tf=True,
    )

    X = vectorizer.fit_transform(df["plot_clean"])
    y = df["label"].values

    if verbose:
        print(f"[i] TF-IDF matrix shape: {X.shape}")
        print(f"[i] Classes: {list(label_encoder.classes_)}")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y,
    )

    if verbose:
        print(f"[i] Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

    return X_train, X_test, y_train, y_test, vectorizer, label_encoder, df


# ── Standalone run ───────────────────────────────────────────────────
if __name__ == "__main__":
    try:
        X_train, X_test, y_train, y_test, vec, le, df = load_and_preprocess()
        print("\n[OK] Preprocessing complete. Ready for training.")
    except FileNotFoundError as e:
        print(f"\n[!] {e}")
