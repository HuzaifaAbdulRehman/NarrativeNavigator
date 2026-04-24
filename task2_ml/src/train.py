"""
Task 2 — Model Training Pipeline
=================================
Trains multiple classifiers on TF-IDF features from movie plot summaries,
performs cross-validation, and saves the best model.

Usage:
    python task2_ml/src/train.py
"""

import os
import sys
import pickle
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report, accuracy_score

warnings.filterwarnings("ignore")

# Ensure src/ is importable
sys.path.insert(0, os.path.dirname(__file__))
from preprocess import load_and_preprocess

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def get_models():
    """Return a dict of model_name -> sklearn estimator."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, C=1.0, class_weight="balanced", random_state=42,
        ),
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.1),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=None, class_weight="balanced",
            random_state=42, n_jobs=-1,
        ),
        "Linear SVM": LinearSVC(
            max_iter=3000, C=1.0, class_weight="balanced", random_state=42,
        ),
    }


def train_and_evaluate():
    """Train all models, cross-validate, and save the best one."""

    # Load data
    print("=" * 60)
    print("  TASK 2: MOVIE GENRE CLASSIFICATION - TRAINING")
    print("=" * 60)

    X_train, X_test, y_train, y_test, vectorizer, label_encoder, df = load_and_preprocess()

    models = get_models()
    results = {}

    print(f"\n{'-' * 60}")
    print(f"  Training {len(models)} models with 5-fold cross-validation")
    print(f"{'-' * 60}\n")

    best_name = None
    best_score = 0.0
    best_model = None

    for name, model in models.items():
        print(f"[*] Training: {name} ...")

        # Cross-validation on training set
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy", n_jobs=-1)
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()

        # Fit on full training set
        model.fit(X_train, y_train)

        # Evaluate on test set
        y_pred = model.predict(X_test)
        test_acc = accuracy_score(y_test, y_pred)
        report = classification_report(
            y_test, y_pred,
            target_names=label_encoder.classes_,
            zero_division=0,
        )

        results[name] = {
            "cv_mean": cv_mean,
            "cv_std": cv_std,
            "test_accuracy": test_acc,
            "report": report,
            "model": model,
        }

        print(f"    CV Accuracy : {cv_mean:.4f} (+/- {cv_std:.4f})")
        print(f"    Test Accuracy: {test_acc:.4f}")

        if test_acc > best_score:
            best_score = test_acc
            best_name = name
            best_model = model

    # Print detailed reports
    print(f"\n{'=' * 60}")
    print(f"  DETAILED CLASSIFICATION REPORTS")
    print(f"{'=' * 60}")

    for name, res in results.items():
        print(f"\n{'-' * 40}")
        print(f"  {name}")
        print(f"{'-' * 40}")
        print(res["report"])

    # Summary table
    print(f"\n{'=' * 60}")
    print(f"  SUMMARY")
    print(f"{'=' * 60}")
    print(f"  {'Model':<30} {'CV Acc':>8} {'Test Acc':>10}")
    print(f"  {'-' * 50}")
    for name, res in results.items():
        marker = " <-- BEST" if name == best_name else ""
        print(f"  {name:<30} {res['cv_mean']:>8.4f} {res['test_accuracy']:>10.4f}{marker}")

    # Save best model + vectorizer + label encoder
    os.makedirs(MODEL_DIR, exist_ok=True)

    artifacts = {
        "model": best_model,
        "vectorizer": vectorizer,
        "label_encoder": label_encoder,
        "model_name": best_name,
        "test_accuracy": best_score,
    }
    save_path = os.path.join(MODEL_DIR, "best_genre_classifier.pkl")
    with open(save_path, "wb") as f:
        pickle.dump(artifacts, f)

    print(f"\n[OK] Best model ({best_name}) saved to {save_path}")
    print(f"     Test accuracy: {best_score:.4f}")

    return results, artifacts


if __name__ == "__main__":
    train_and_evaluate()
