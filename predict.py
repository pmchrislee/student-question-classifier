"""
Prediction script for classifying new student questions.

Usage:
    python predict.py "Your question here"
    python predict.py  # Interactive mode
"""

import os
import sys

from src.preprocessing import clean_text
from src.feature_engineering import QuestionVectorizer
from src.models import QuestionClassifier

# Paths
MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")


def load_models():
    """Load trained models."""
    vectorizer = QuestionVectorizer()
    vectorizer.load(os.path.join(MODELS_DIR, "vectorizer.pkl"))

    category_model = QuestionClassifier()
    category_model.load(os.path.join(MODELS_DIR, "category_classifier.pkl"))

    urgency_model = QuestionClassifier()
    urgency_model.load(os.path.join(MODELS_DIR, "urgency_classifier.pkl"))

    return vectorizer, category_model, urgency_model


def classify_question(question, vectorizer, category_model, urgency_model):
    """
    Classify a single question.

    Args:
        question: The question text
        vectorizer: Fitted TF-IDF vectorizer
        category_model: Trained category classifier
        urgency_model: Trained urgency classifier

    Returns:
        Dictionary with predictions and confidence scores
    """
    # Preprocess
    cleaned = clean_text(question)

    # Vectorize
    X = vectorizer.transform([cleaned])

    # Predict
    category = category_model.predict(X)[0]
    category_conf = category_model.get_confidence(X)[0]

    urgency = urgency_model.predict(X)[0]
    urgency_conf = urgency_model.get_confidence(X)[0]

    return {
        'question': question,
        'category': category,
        'category_confidence': category_conf,
        'urgency': urgency,
        'urgency_confidence': urgency_conf
    }


def format_result(result):
    """Format prediction result for display."""
    output = []
    output.append("\n" + "="*60)
    output.append("CLASSIFICATION RESULT")
    output.append("="*60)
    output.append(f"\nQuestion: {result['question'][:100]}...")
    output.append(f"\nCategory: {result['category']}")
    output.append(f"  Confidence: {result['category_confidence']:.1%}")
    output.append(f"\nUrgency: {result['urgency']}")
    output.append(f"  Confidence: {result['urgency_confidence']:.1%}")

    # Routing suggestion
    output.append("\n" + "-"*60)
    output.append("ROUTING SUGGESTION")
    output.append("-"*60)

    if result['urgency'] == 'Critical':
        output.append(">> IMMEDIATE ATTENTION REQUIRED")
        output.append("   Route to: Senior instructor or immediate support")
    elif result['urgency'] == 'High':
        output.append(">> High priority - respond within 2 hours")
        output.append(f"   Route to: {result['category']} specialist")
    elif result['urgency'] == 'Normal':
        output.append(">> Standard queue - respond within 24 hours")
        output.append(f"   Route to: {result['category']} TA or FAQ")
    else:
        output.append(">> Low priority - batch processing OK")
        output.append("   Route to: Self-service resources or weekly Q&A")

    return "\n".join(output)


def interactive_mode(vectorizer, category_model, urgency_model):
    """Run interactive classification mode."""
    print("\n" + "="*60)
    print("STUDENT QUESTION CLASSIFIER - INTERACTIVE MODE")
    print("="*60)
    print("Enter questions to classify (type 'quit' to exit)")

    while True:
        print("\n" + "-"*60)
        question = input("Enter question: ").strip()

        if question.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break

        if not question:
            print("Please enter a valid question.")
            continue

        result = classify_question(question, vectorizer, category_model, urgency_model)
        print(format_result(result))


def main():
    """Main entry point."""
    # Check if models exist
    if not os.path.exists(os.path.join(MODELS_DIR, "vectorizer.pkl")):
        print("ERROR: Models not found. Run train.py first.")
        sys.exit(1)

    # Load models
    vectorizer, category_model, urgency_model = load_models()

    # Check for command line argument
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        result = classify_question(question, vectorizer, category_model, urgency_model)
        print(format_result(result))
    else:
        interactive_mode(vectorizer, category_model, urgency_model)


if __name__ == "__main__":
    main()
