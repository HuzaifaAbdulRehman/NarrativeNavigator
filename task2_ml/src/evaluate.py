"""
Task 2 — Evaluation & Visualization
====================================
Loads the saved best model and produces:
  1. Confusion matrix heatmap
  2. Per-class F1 score bar chart
  3. Top TF-IDF features per genre
  4. Predict genre for custom / A*-generated plots

Usage:
    python task2_ml/src/evaluate.py
"""

import os
import sys
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)

sys.path.insert(0, os.path.dirname(__file__))
from preprocess import load_and_preprocess

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
VIS_DIR = os.path.join(os.path.dirname(__file__), "..", "visualizations")


def load_model():
    """Load the saved best model artifacts."""
    path = os.path.join(MODEL_DIR, "best_genre_classifier.pkl")
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Model not found at {path}. Run train.py first."
        )
    with open(path, "rb") as f:
        return pickle.load(f)


def plot_confusion_matrix(y_true, y_pred, classes, save_path=None):
    """Generate and save a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=classes, yticklabels=classes, ax=ax,
    )
    ax.set_xlabel("Predicted Genre", fontsize=12)
    ax.set_ylabel("Actual Genre", fontsize=12)
    ax.set_title("Confusion Matrix - Genre Classification", fontsize=14, fontweight="bold")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[+] Confusion matrix saved to {save_path}")
    if os.environ.get("SHOW_PLOTS", "0") == "1":
        plt.show()
    plt.close(fig)


def plot_f1_scores(y_true, y_pred, classes, save_path=None):
    """Bar chart of per-class F1 scores."""
    report = classification_report(y_true, y_pred, target_names=classes, output_dict=True, zero_division=0)
    f1_scores = {cls: report[cls]["f1-score"] for cls in classes}

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(f1_scores.keys(), f1_scores.values(), color=sns.color_palette("viridis", len(classes)))
    ax.set_ylabel("F1 Score", fontsize=12)
    ax.set_title("Per-Genre F1 Scores", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 1.0)
    plt.xticks(rotation=45, ha="right")

    for bar, score in zip(bars, f1_scores.values()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{score:.2f}", ha="center", fontsize=9)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[+] F1 scores chart saved to {save_path}")
    if os.environ.get("SHOW_PLOTS", "0") == "1":
        plt.show()
    plt.close(fig)


def plot_top_features(vectorizer, model, classes, n_top=10, save_path=None):
    """Show top TF-IDF features per genre (works for linear models)."""
    if not hasattr(model, "coef_"):
        print("[i] Top features not available for this model type.")
        return

    feature_names = np.array(vectorizer.get_feature_names_out())
    n_classes = min(len(classes), model.coef_.shape[0])

    fig, axes = plt.subplots(2, (n_classes + 1) // 2, figsize=(20, 10))
    axes = axes.flatten()

    for i in range(n_classes):
        top_idx = model.coef_[i].argsort()[-n_top:][::-1]
        top_words = feature_names[top_idx]
        top_scores = model.coef_[i][top_idx]

        axes[i].barh(range(n_top), top_scores, color=sns.color_palette("husl", n_classes)[i])
        axes[i].set_yticks(range(n_top))
        axes[i].set_yticklabels(top_words, fontsize=8)
        axes[i].set_title(classes[i], fontsize=10, fontweight="bold")
        axes[i].invert_yaxis()

    # Hide unused subplots
    for j in range(n_classes, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Top TF-IDF Features per Genre", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[+] Top features chart saved to {save_path}")
    if os.environ.get("SHOW_PLOTS", "0") == "1":
        plt.show()
    plt.close(fig)


def predict_genre(text: str, artifacts: dict) -> str:
    """Predict the genre of a given plot summary text."""
    from preprocess import clean_text
    cleaned = clean_text(text)
    vec = artifacts["vectorizer"].transform([cleaned])
    pred = artifacts["model"].predict(vec)
    genre = artifacts["label_encoder"].inverse_transform(pred)[0]
    return genre


def main():
    print("=" * 60)
    print("  TASK 2: GENRE CLASSIFICATION - EVALUATION")
    print("=" * 60)

    # Load model and data
    artifacts = load_model()
    print(f"[i] Loaded model: {artifacts['model_name']} (accuracy: {artifacts['test_accuracy']:.4f})")

    X_train, X_test, y_train, y_test, _, label_encoder, df = load_and_preprocess(verbose=False)

    model = artifacts["model"]
    vectorizer = artifacts["vectorizer"]
    classes = list(label_encoder.classes_)

    y_pred = model.predict(X_test)

    os.makedirs(VIS_DIR, exist_ok=True)

    # 1. Confusion matrix
    print("\n[1] Generating confusion matrix ...")
    plot_confusion_matrix(y_test, y_pred, classes,
                          save_path=os.path.join(VIS_DIR, "confusion_matrix.png"))

    # 2. F1 scores
    print("[2] Generating F1 score chart ...")
    plot_f1_scores(y_test, y_pred, classes,
                   save_path=os.path.join(VIS_DIR, "f1_scores.png"))

    # 3. Top features
    print("[3] Generating top features chart ...")
    plot_top_features(vectorizer, model, classes,
                      save_path=os.path.join(VIS_DIR, "top_features.png"))

    # 4. Demo: predict genre for a sample A*-generated story
    print("\n[4] Demo - Predicting genre of an A*-generated story:")
    sample_story = (
        "Once, a village healer rose before sunrise each morning "
        "to tend the sick, finding purpose in small acts of care "
        "and asking for nothing in return. Then came the vision - "
        "vivid and unavoidable - a haunting glimpse of a hidden "
        "truth that no amount of sleep could wash away. The call "
        "was real, but so was the fear. Who was this person to "
        "answer it? Surely someone more capable, more prepared, "
        "more worthy - anyone else. But doubt alone is not a "
        "permanent answer. It was an old and weathered figure who "
        "finally broke through the doubt - someone who had "
        "carried this knowledge for decades, waiting for the "
        "right moment to pass it on. With that knowledge finally "
        "in hand, hesitation gave way to resolve. And so, with "
        "fear still present but no longer in charge, the hero "
        "left - stepping past the last familiar boundary and into "
        "the unknown. Not far down the road, a stranger emerged "
        "from the shadows - someone who had been following - and "
        "when the moment came to trust, the hero did. But careful "
        "observation revealed what brute force never would: a "
        "weakness, a crack in the enemy's design, small enough to "
        "miss and large enough to matter. The hardest battle was "
        "not against an enemy but against the hero's own inner "
        "demons - every doubt, every failure, every moment of "
        "shame - faced at last and not flinched from. Facing the "
        "self had taught the hero more than any enemy ever could. "
        "What the hero gained was not a weapon or a relic but "
        "understanding - a clarity about the truth of things that "
        "changed how every next step would be taken. There was no "
        "time to rest. A race had begun against a clock no one "
        "could see, and arriving too late meant all of it had "
        "been for nothing. The final test was not a battle but a "
        "decision: power on one side, love on the other - and "
        "only one could be chosen. Peace came, eventually. But "
        "the cost of it sat heavy, and joy and grief arrived "
        "together, as they often do when something real has been "
        "won."
    )
    predicted = predict_genre(sample_story, artifacts)
    preview = sample_story if len(sample_story) <= 160 else sample_story[:160] + "..."
    print(f"    Story: \"{preview}\"")
    print(f"    Predicted Genre: {predicted.upper()}")

    print(f"\n[OK] All visualizations saved to {VIS_DIR}/")


if __name__ == "__main__":
    main()
