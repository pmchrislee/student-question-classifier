"""
Model evaluation script for student question classification.

Provides detailed analysis including:
- Classification metrics
- Confusion matrices
- Per-class performance analysis
"""

import os
import pandas as pd
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)
import numpy as np

from src.preprocessing import preprocess_questions
from src.feature_engineering import QuestionVectorizer
from src.models import QuestionClassifier

# Paths
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "questions.csv")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")


def load_models():
    """Load trained models from disk."""
    vectorizer = QuestionVectorizer()
    vectorizer.load(os.path.join(MODELS_DIR, "vectorizer.pkl"))

    category_model = QuestionClassifier()
    category_model.load(os.path.join(MODELS_DIR, "category_classifier.pkl"))

    urgency_model = QuestionClassifier()
    urgency_model.load(os.path.join(MODELS_DIR, "urgency_classifier.pkl"))

    return vectorizer, category_model, urgency_model


def print_confusion_matrix(y_true, y_pred, labels, title):
    """Print a formatted confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    print(f"\n{title}")
    print("-" * 60)

    # Header
    header = "Actual \\ Pred"
    for label in labels:
        header += f" | {label[:8]:>8}"
    print(header)
    print("-" * 60)

    # Rows
    for i, label in enumerate(labels):
        row = f"{label[:12]:<12}"
        for j in range(len(labels)):
            row += f" | {cm[i, j]:>8}"
        print(row)


def analyze_errors(X_test, y_true, y_pred, title, n_examples=5):
    """Show examples of misclassified questions."""
    errors = [(x, yt, yp) for x, yt, yp in zip(X_test, y_true, y_pred) if yt != yp]

    if not errors:
        print(f"\n{title}: No errors found!")
        return

    print(f"\n{title} ({len(errors)} total errors)")
    print("-" * 60)

    for i, (question, true_label, pred_label) in enumerate(errors[:n_examples]):
        print(f"\nExample {i+1}:")
        print(f"  Question: {question[:80]}...")
        print(f"  True: {true_label}")
        print(f"  Predicted: {pred_label}")


def main():
    """Run comprehensive model evaluation."""
    print("="*60)
    print("STUDENT QUESTION CLASSIFIER - EVALUATION")
    print("="*60)

    # Check if models exist
    if not os.path.exists(os.path.join(MODELS_DIR, "vectorizer.pkl")):
        print("ERROR: Models not found. Run train.py first.")
        return

    # Load models
    print("\nLoading models...")
    vectorizer, category_model, urgency_model = load_models()

    # Load test data
    print("Loading data...")
    df = pd.read_csv(DATA_PATH)

    # Use a fixed test split for reproducibility
    from sklearn.model_selection import train_test_split
    _, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["category"])

    X_test = preprocess_questions(test_df["question"].tolist())
    X_test_vec = vectorizer.transform(X_test)
    y_cat_test = test_df["category"].tolist()
    y_urg_test = test_df["urgency"].tolist()

    # Category evaluation
    print("\n" + "="*60)
    print("CATEGORY CLASSIFICATION")
    print("="*60)

    y_cat_pred = category_model.predict(X_test_vec)
    cat_acc = accuracy_score(y_cat_test, y_cat_pred)
    cat_conf = category_model.get_confidence(X_test_vec)

    print(f"\nAccuracy: {cat_acc:.2%}")
    print(f"Mean Confidence: {cat_conf.mean():.2%}")

    print("\nClassification Report:")
    print(classification_report(y_cat_test, y_cat_pred))

    cat_labels = sorted(set(y_cat_test))
    print_confusion_matrix(y_cat_test, y_cat_pred, cat_labels, "Confusion Matrix - Categories")

    analyze_errors(test_df["question"].tolist(), y_cat_test, y_cat_pred,
                   "Category Misclassifications")

    # Urgency evaluation
    print("\n" + "="*60)
    print("URGENCY CLASSIFICATION")
    print("="*60)

    y_urg_pred = urgency_model.predict(X_test_vec)
    urg_acc = accuracy_score(y_urg_test, y_urg_pred)
    urg_conf = urgency_model.get_confidence(X_test_vec)

    print(f"\nAccuracy: {urg_acc:.2%}")
    print(f"Mean Confidence: {urg_conf.mean():.2%}")

    print("\nClassification Report:")
    print(classification_report(y_urg_test, y_urg_pred))

    urg_labels = ["Critical", "High", "Normal", "Low"]
    print_confusion_matrix(y_urg_test, y_urg_pred, urg_labels, "Confusion Matrix - Urgency")

    analyze_errors(test_df["question"].tolist(), y_urg_test, y_urg_pred,
                   "Urgency Misclassifications")

    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"\nCategory Classification: {cat_acc:.1%} accuracy, {cat_conf.mean():.1%} confidence")
    print(f"Urgency Classification: {urg_acc:.1%} accuracy, {urg_conf.mean():.1%} confidence")

    if cat_acc > 0.9:
        print("\n[OK] Category classification performing well!")
    else:
        print("\n[!] Category classification may need improvement")

    if urg_acc > 0.7:
        print("[OK] Urgency classification acceptable")
    else:
        print("[!] Urgency classification is challenging (expected due to subjectivity)")


if __name__ == "__main__":
    main()
