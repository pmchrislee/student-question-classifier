"""
Synthetic data generation for student question classification.
Generates realistic AI/ML education questions with category and urgency labels.
"""

import pandas as pd
import random
import os

# Question templates by category
QUESTION_TEMPLATES = {
    "Python/Programming": [
        "How do I fix this IndentationError in my Python code?",
        "What's the difference between a list and a tuple in Python?",
        "How do I read a CSV file using pandas?",
        "Why am I getting a KeyError when accessing my dictionary?",
        "How do I install packages using pip?",
        "What does 'NoneType' object has no attribute mean?",
        "How do I iterate through a dictionary in Python?",
        "What's the best way to handle file paths in Python?",
        "How do I convert a string to an integer in Python?",
        "Why is my for loop not working as expected?",
        "How do I create a virtual environment?",
        "What's the difference between == and is in Python?",
        "How do I handle exceptions in Python?",
        "Why am I getting an ImportError?",
        "How do I use list comprehensions effectively?",
        "What's the purpose of __init__ in a class?",
        "How do I debug my Python script?",
        "Why is my function returning None?",
        "How do I merge two dictionaries in Python?",
        "What's the difference between append and extend?",
    ],
    "Machine Learning": [
        "How do I choose between classification and regression?",
        "What's the difference between supervised and unsupervised learning?",
        "How do I handle overfitting in my model?",
        "What metrics should I use to evaluate my classifier?",
        "How do I perform cross-validation correctly?",
        "What's the purpose of train-test split?",
        "How do I tune hyperparameters effectively?",
        "Why is my model accuracy so low?",
        "How do I handle imbalanced datasets?",
        "What's the difference between precision and recall?",
        "How do I interpret a confusion matrix?",
        "When should I use Random Forest vs Logistic Regression?",
        "How do I save and load my trained model?",
        "What's feature scaling and when do I need it?",
        "How do I perform feature selection?",
        "What's the bias-variance tradeoff?",
        "How do I handle missing values in my dataset?",
        "What's regularization and why is it important?",
        "How do I implement k-fold cross-validation?",
        "Why is my model performing well on training but poorly on test data?",
    ],
    "Deep Learning": [
        "How do I build a neural network from scratch?",
        "What's the difference between CNN and RNN?",
        "How do I choose the number of layers and neurons?",
        "Why is my neural network not converging?",
        "How do I implement backpropagation?",
        "What activation function should I use?",
        "How do I prevent vanishing gradients?",
        "What's the purpose of dropout in neural networks?",
        "How do I use transfer learning effectively?",
        "What's batch normalization and when should I use it?",
        "How do I choose the right optimizer?",
        "Why is my loss not decreasing during training?",
        "How do I implement a CNN for image classification?",
        "What's the difference between SGD and Adam?",
        "How do I handle GPU memory issues?",
        "What's an autoencoder and when would I use it?",
        "How do I implement attention mechanisms?",
        "What learning rate should I start with?",
        "How do I debug a neural network that's not learning?",
        "What's the difference between epoch and iteration?",
    ],
    "Data Processing": [
        "How do I clean messy data in pandas?",
        "What's the best way to handle outliers?",
        "How do I encode categorical variables?",
        "How do I normalize my features?",
        "What's one-hot encoding and when do I use it?",
        "How do I deal with missing data?",
        "How do I merge multiple dataframes?",
        "What's the difference between StandardScaler and MinMaxScaler?",
        "How do I handle text data for ML?",
        "How do I split my data properly?",
        "What's TF-IDF and how do I implement it?",
        "How do I remove duplicates from my dataset?",
        "What's data augmentation and when should I use it?",
        "How do I handle datetime features?",
        "What's the best way to handle skewed data?",
        "How do I create new features from existing ones?",
        "What's label encoding vs one-hot encoding?",
        "How do I handle high-cardinality categorical features?",
        "How do I vectorize text data efficiently?",
        "What preprocessing steps are essential before training?",
    ],
    "Conceptual/Theory": [
        "Can you explain gradient descent intuitively?",
        "What's the intuition behind backpropagation?",
        "Why do neural networks work so well?",
        "What's the difference between AI, ML, and Deep Learning?",
        "Can you explain the curse of dimensionality?",
        "What's the universal approximation theorem?",
        "Why is feature engineering important?",
        "What's the no free lunch theorem?",
        "Can you explain ensemble methods conceptually?",
        "What's the difference between generative and discriminative models?",
        "Why do we need activation functions?",
        "What's the relationship between statistics and ML?",
        "Can you explain regularization intuitively?",
        "What's the purpose of the loss function?",
        "Why is data quality more important than algorithm choice?",
        "What's the difference between parametric and non-parametric models?",
        "Can you explain cross-entropy loss intuitively?",
        "What's the connection between linear algebra and ML?",
        "Why do we need to shuffle data before training?",
        "What's the mathematical intuition behind PCA?",
    ],
}

# Urgency indicators
URGENCY_PATTERNS = {
    "Critical": [
        "URGENT: {}",
        "HELP! {} - deadline in 2 hours!",
        "My code is completely broken - {}",
        "Nothing is working! {}",
        "Emergency: {} - presentation tomorrow!",
        "System crashed after {} - need immediate help!",
    ],
    "High": [
        "{} - been stuck for hours",
        "Really struggling with: {}",
        "{} - assignment due soon",
        "Can't figure out {} - tried everything",
        "{} - this is blocking my progress",
    ],
    "Normal": [
        "{}",
        "Question about: {}",
        "Could you help me understand {}?",
        "I'm curious about {}",
        "Quick question: {}",
    ],
    "Low": [
        "Just wondering about {} - no rush",
        "For future reference: {}",
        "Out of curiosity, {}",
        "When you have time: {}",
        "Optional question about {}",
    ],
}


def generate_questions(n_samples=1000, random_seed=42):
    """Generate synthetic student questions with labels."""
    random.seed(random_seed)

    data = []
    categories = list(QUESTION_TEMPLATES.keys())
    urgency_levels = list(URGENCY_PATTERNS.keys())

    # Distribution weights for urgency (realistic distribution)
    urgency_weights = [0.1, 0.2, 0.5, 0.2]  # Critical, High, Normal, Low

    for _ in range(n_samples):
        # Select category
        category = random.choice(categories)
        base_question = random.choice(QUESTION_TEMPLATES[category])

        # Select urgency based on weighted distribution
        urgency = random.choices(urgency_levels, weights=urgency_weights)[0]

        # Apply urgency pattern
        pattern = random.choice(URGENCY_PATTERNS[urgency])
        question = pattern.format(base_question)

        data.append({
            "question": question,
            "category": category,
            "urgency": urgency
        })

    return pd.DataFrame(data)


def main():
    """Generate and save the dataset."""
    print("Generating synthetic student questions dataset...")

    # Generate training data
    df = generate_questions(n_samples=1000, random_seed=42)

    # Shuffle the data
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Save to CSV
    output_path = os.path.join(os.path.dirname(__file__), "questions.csv")
    df.to_csv(output_path, index=False)

    print(f"Generated {len(df)} questions")
    print(f"\nCategory distribution:")
    print(df["category"].value_counts())
    print(f"\nUrgency distribution:")
    print(df["urgency"].value_counts())
    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    main()
