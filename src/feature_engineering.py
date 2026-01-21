"""
Feature engineering module for text classification.
Implements TF-IDF vectorization with tuned parameters.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
import os


class QuestionVectorizer:
    """
    TF-IDF based vectorizer for student questions.

    Tuned for technical/educational text with:
    - max_features=5000 to capture domain vocabulary
    - ngram_range=(1,2) for context from bigrams
    - sublinear_tf for better term frequency scaling
    """

    def __init__(self, max_features=5000, ngram_range=(1, 2)):
        """
        Initialize the vectorizer.

        Args:
            max_features: Maximum vocabulary size
            ngram_range: Range of n-grams to extract
        """
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            sublinear_tf=True,
            min_df=2,
            stop_words='english'
        )
        self.is_fitted = False

    def fit(self, texts):
        """
        Fit the vectorizer on training texts.

        Args:
            texts: List of text documents
        """
        self.vectorizer.fit(texts)
        self.is_fitted = True
        return self

    def transform(self, texts):
        """
        Transform texts to TF-IDF features.

        Args:
            texts: List of text documents

        Returns:
            Sparse matrix of TF-IDF features
        """
        if not self.is_fitted:
            raise ValueError("Vectorizer must be fitted before transform")
        return self.vectorizer.transform(texts)

    def fit_transform(self, texts):
        """
        Fit and transform in one step.

        Args:
            texts: List of text documents

        Returns:
            Sparse matrix of TF-IDF features
        """
        self.is_fitted = True
        return self.vectorizer.fit_transform(texts)

    def get_feature_names(self):
        """Get the vocabulary terms."""
        return self.vectorizer.get_feature_names_out()

    def save(self, filepath):
        """Save the vectorizer to disk."""
        joblib.dump(self.vectorizer, filepath)

    def load(self, filepath):
        """Load a vectorizer from disk."""
        self.vectorizer = joblib.load(filepath)
        self.is_fitted = True
        return self


def create_vectorizer(max_features=5000, ngram_range=(1, 2)):
    """
    Factory function to create a configured vectorizer.

    Args:
        max_features: Maximum vocabulary size
        ngram_range: Range of n-grams

    Returns:
        QuestionVectorizer instance
    """
    return QuestionVectorizer(max_features=max_features, ngram_range=ngram_range)
