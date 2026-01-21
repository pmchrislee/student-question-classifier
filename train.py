"""
Main training script for student question classification.

This script:
1. Loads or generates training data
2. Preprocesses text and extracts features
3. Trains classifiers for category and urgency
4. Saves trained models
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocessing import preprocess_questions
from src.feature_engineering import create_vectorizer
from src.models import QuestionClassifier

# Paths
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "questions.csv")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")


def load_data():
    """Load the training dataset."""
    if not os.path.exists(DATA_PATH):
        print("Dataset not found. Generating synthetic data...")
        from data.generate_data import main as generate_data
        generate_data()

    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} questions")
    return df


def train_models(df, test_size=0.2, random_state=42):
    """
    Train category and urgency classifiers.

    Args:
        df: DataFrame with 'question', 'category', 'urgency' columns
        test_size: Fraction of data for testing
        random_state: Random seed for reproducibility

    Returns:
        Dictionary containing models, vectorizer, and test data
    """
    print("\n" + "="*50)
    print("TRAINING STUDENT QUESTION CLASSIFIER")
    print("="*50)

    # Preprocess questions
    print("\n[1/5] Preprocessing text...")
    questions_clean = preprocess_questions(df["question"].tolist())

    # Split data
    print("[2/5] Splitting data...")
    X_train, X_test, y_cat_train, y_cat_test, y_urg_train, y_urg_test = train_test_split(
        questions_clean,
        df["category"].tolist(),
        df["urgency"].tolist(),
        test_size=test_size,
        random_state=random_state,
        stratify=df["category"]  # Stratify by category
    )
    print(f"    Training samples: {len(X_train)}")
    print(f"    Test samples: {len(X_test)}")

    # Feature extraction
    print("[3/5] Extracting TF-IDF features...")
    vectorizer = create_vectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    print(f"    Feature dimensions: {X_train_vec.shape[1]}")

    # Train category classifier
    print("[4/5] Training category classifier...")
    category_model = QuestionClassifier(model_type='logistic')
    category_model.fit(X_train_vec, y_cat_train)

    # Cross-validation
    cv_scores = category_model.cross_validate(X_train_vec, y_cat_train, cv=5)
    print(f"    Cross-validation accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std()*2:.3f})")

    # Train urgency classifier
    print("[5/5] Training urgency classifier...")
    urgency_model = QuestionClassifier(model_type='logistic')
    urgency_model.fit(X_train_vec, y_urg_train)

    cv_scores_urg = urgency_model.cross_validate(X_train_vec, y_urg_train, cv=5)
    print(f"    Cross-validation accuracy: {cv_scores_urg.mean():.3f} (+/- {cv_scores_urg.std()*2:.3f})")

    return {
        'vectorizer': vectorizer,
        'category_model': category_model,
        'urgency_model': urgency_model,
        'X_test': X_test,
        'X_test_vec': X_test_vec,
        'y_cat_test': y_cat_test,
        'y_urg_test': y_urg_test
    }


def save_models(vectorizer, category_model, urgency_model):
    """Save trained models to disk."""
    os.makedirs(MODELS_DIR, exist_ok=True)

    vectorizer.save(os.path.join(MODELS_DIR, "vectorizer.pkl"))
    category_model.save(os.path.join(MODELS_DIR, "category_classifier.pkl"))
    urgency_model.save(os.path.join(MODELS_DIR, "urgency_classifier.pkl"))

    print(f"\nModels saved to: {MODELS_DIR}/")


def evaluate_models(results):
    """Quick evaluation on test set."""
    from sklearn.metrics import accuracy_score, classification_report

    print("\n" + "="*50)
    print("MODEL EVALUATION")
    print("="*50)

    # Category predictions
    y_cat_pred = results['category_model'].predict(results['X_test_vec'])
    cat_acc = accuracy_score(results['y_cat_test'], y_cat_pred)
    cat_conf = results['category_model'].get_confidence(results['X_test_vec']).mean()

    print("\n--- Category Classification ---")
    print(f"Accuracy: {cat_acc:.2%}")
    print(f"Mean Confidence: {cat_conf:.2%}")
    print("\nClassification Report:")
    print(classification_report(results['y_cat_test'], y_cat_pred))

    # Urgency predictions
    y_urg_pred = results['urgency_model'].predict(results['X_test_vec'])
    urg_acc = accuracy_score(results['y_urg_test'], y_urg_pred)
    urg_conf = results['urgency_model'].get_confidence(results['X_test_vec']).mean()

    print("\n--- Urgency Classification ---")
    print(f"Accuracy: {urg_acc:.2%}")
    print(f"Mean Confidence: {urg_conf:.2%}")
    print("\nClassification Report:")
    print(classification_report(results['y_urg_test'], y_urg_pred))


def main():
    """Main training pipeline."""
    # Load data
    df = load_data()

    # Train models
    results = train_models(df)

    # Evaluate
    evaluate_models(results)

    # Save models
    save_models(
        results['vectorizer'],
        results['category_model'],
        results['urgency_model']
    )

    print("\n" + "="*50)
    print("TRAINING COMPLETE!")
    print("="*50)


if __name__ == "__main__":
    main()
