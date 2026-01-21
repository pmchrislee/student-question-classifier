"""
Model definitions and training utilities for question classification.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
import joblib
import numpy as np


class QuestionClassifier:
    """
    Multi-class classifier for student questions.
    Uses Logistic Regression with L2 regularization as the primary model.
    """

    def __init__(self, model_type='logistic', class_weight='balanced'):
        """
        Initialize the classifier.

        Args:
            model_type: 'logistic' or 'random_forest'
            class_weight: Weight strategy for imbalanced classes
        """
        self.model_type = model_type
        self.class_weight = class_weight
        self.model = self._create_model()
        self.is_fitted = False

    def _create_model(self):
        """Create the underlying sklearn model."""
        if self.model_type == 'logistic':
            return LogisticRegression(
                class_weight=self.class_weight,
                max_iter=1000,
                random_state=42,
                solver='lbfgs',
                multi_class='multinomial'
            )
        elif self.model_type == 'random_forest':
            return RandomForestClassifier(
                n_estimators=100,
                class_weight=self.class_weight,
                random_state=42,
                n_jobs=-1
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def fit(self, X, y):
        """
        Train the classifier.

        Args:
            X: Feature matrix
            y: Target labels
        """
        self.model.fit(X, y)
        self.is_fitted = True
        return self

    def predict(self, X):
        """
        Predict class labels.

        Args:
            X: Feature matrix

        Returns:
            Predicted labels
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        return self.model.predict(X)

    def predict_proba(self, X):
        """
        Predict class probabilities.

        Args:
            X: Feature matrix

        Returns:
            Class probability matrix
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        return self.model.predict_proba(X)

    def get_confidence(self, X):
        """
        Get prediction confidence (max probability).

        Args:
            X: Feature matrix

        Returns:
            Array of confidence scores
        """
        proba = self.predict_proba(X)
        return np.max(proba, axis=1)

    def cross_validate(self, X, y, cv=5):
        """
        Perform cross-validation.

        Args:
            X: Feature matrix
            y: Target labels
            cv: Number of folds

        Returns:
            Cross-validation scores
        """
        scores = cross_val_score(self.model, X, y, cv=cv, scoring='accuracy')
        return scores

    def save(self, filepath):
        """Save the model to disk."""
        joblib.dump(self.model, filepath)

    def load(self, filepath):
        """Load a model from disk."""
        self.model = joblib.load(filepath)
        self.is_fitted = True
        return self


def tune_hyperparameters(X, y, model_type='logistic', cv=5):
    """
    Perform hyperparameter tuning using grid search.

    Args:
        X: Feature matrix
        y: Target labels
        model_type: Type of model to tune
        cv: Number of cross-validation folds

    Returns:
        Best estimator and best parameters
    """
    if model_type == 'logistic':
        model = LogisticRegression(max_iter=1000, random_state=42)
        param_grid = {
            'C': [0.1, 1.0, 10.0],
            'class_weight': ['balanced', None]
        }
    else:
        model = RandomForestClassifier(random_state=42, n_jobs=-1)
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 10, 20],
            'class_weight': ['balanced', None]
        }

    grid_search = GridSearchCV(
        model, param_grid, cv=cv, scoring='f1_weighted', n_jobs=-1
    )
    grid_search.fit(X, y)

    return grid_search.best_estimator_, grid_search.best_params_
