"""
Text preprocessing utilities for student question classification.
"""

import re


def clean_text(text):
    """
    Clean and normalize text for ML processing.

    Args:
        text: Raw question text

    Returns:
        Cleaned text string
    """
    if not isinstance(text, str):
        return ""

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r'http\S+|www\.\S+', '', text)

    # Preserve code-related terms but remove excessive punctuation
    text = re.sub(r'[^\w\s\-_\.\(\)\[\]{}]', ' ', text)

    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text)

    return text.strip()


def preprocess_questions(questions):
    """
    Preprocess a list of questions.

    Args:
        questions: List or Series of question texts

    Returns:
        List of cleaned questions
    """
    return [clean_text(q) for q in questions]
