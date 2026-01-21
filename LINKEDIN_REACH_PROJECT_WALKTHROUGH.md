# LinkedIn REACH Application - Question 3: Your Engineering Talent (AI)

**Repository:** https://github.com/pmchrislee/student-question-classifier

---

## 1. Selecting Your Project

I built a **Student Question Classification & Routing System** - an ML-powered tool that automatically categorizes and prioritizes student questions in AI/ML education contexts.

**Why this project is meaningful:**

This emerged from a real problem I face as an AI educator running Generative AI Mastery classes in Queens, NY. With 50-100 students generating 200+ questions per course, manually triaging questions across Python basics, ML algorithms, debugging, and conceptual understanding was time-consuming and inconsistent. I wanted to build a system I could actually deploy, not just a toy dataset exercise.

**Repository Structure:**
- **Main pipeline:** `train.py` - Complete training workflow
- **Feature engineering:** `src/feature_engineering.py` - TF-IDF implementation  
- **Models:** `src/models.py` - Classifier definitions with cross-validation
- **Inference:** `predict.py` - Real-time question classification
- **Evaluation:** `evaluate.py` - Comprehensive performance analysis
- **Documentation:** `LINKEDIN_REACH_PROJECT_WALKTHROUGH.md` - Detailed technical walkthrough

**Key files to examine:**
1. `train.py` - Easiest entry point, shows full pipeline
2. `src/feature_engineering.py` - TF-IDF feature extraction logic
3. `LINKEDIN_REACH_PROJECT_WALKTHROUGH.md` - Comprehensive technical explanation

---

## 2. Tell Us About the Project

### Your Why and Contributions

**Problem I Was Solving:**

As an instructor, I receive questions like:
- "How do I fix this AttributeError in my neural network?" (Deep Learning + Critical)
- "What's the difference between supervised and unsupervised learning?" (Conceptual + Normal)
- "My pandas DataFrame isn't loading, urgent!" (Data Processing + High)

Without automated classification, I couldn't efficiently:
- Route questions to teaching assistants based on their expertise
- Prioritize critical blocking issues over general curiosity
- Identify common confusion points to improve curriculum
- Provide self-service FAQ recommendations

**My Role (Solo Project):**

I designed and implemented the entire ML pipeline:

**Data Preparation:**
- Created synthetic training dataset (1000 samples) that captures realistic educational question patterns
- Implemented balanced sampling across 5 categories: Python/Programming, Machine Learning, Deep Learning, Data Processing, Conceptual/Theory
- Generated urgency labels based on explicit indicators ("urgent", "stuck", "deadline")
- File: `data/generate_data.py` - 140 lines of pattern-based generation logic

**Feature Engineering:**
- Implemented text preprocessing with careful handling of code snippets (preserve AttributeError, gradient_descent, etc.)
- Built TF-IDF vectorization pipeline with hyperparameter tuning:
  - max_features=5000 (vocabulary size)
  - ngram_range=(1,2) (capture both words and phrases like "neural network")
  - min_df=2 (ignore noise)
  - max_df=0.9 (remove overly common terms)
- Achieved 597 learned features with 1.3% sparsity (efficient representation)
- File: `src/feature_engineering.py` - 150 lines with feature analysis utilities

**Training Models/Embeddings:**
- Selected Logistic Regression as primary model (interpretable, fast, effective for text)
- Applied L2 regularization (C=1.0) to prevent overfitting
- Used `class_weight='balanced'` to handle urgency label imbalance
- Trained separate models for category (5 classes) and urgency (4 classes) classification
- Rationale: Independent optimization since topic and urgency are different signal types
- File: `src/models.py` - 250 lines including model wrapper, grid search, evaluation

**Evaluating Models/Embeddings:**
- Implemented 5-fold cross-validation (Category: 100% F1, Urgency: 57% F1)
- Generated confusion matrices showing prediction patterns
- Analyzed confidence scores (Category: 79.8% mean, Urgency: 47.3% mean - appropriate uncertainty)
- Built misclassification analysis showing ambiguous examples
- File: `evaluate.py` - 200 lines with visualization and detailed metrics

### Overcoming Challenges

**Challenge 1: Class Imbalance in Urgency Classification**

**The Problem:**
Normal questions comprised 52% of data while Critical were only 11%. Initial model had 0% recall on Critical questions - it never predicted them!

**What I Tried:**
1. Oversampling minority class with SMOTE - didn't work well with sparse TF-IDF features
2. Adjusting decision threshold - improved Critical recall but tanked precision
3. `class_weight='balanced'` in LogisticRegression - THIS WORKED

**Solution:**
Applied balanced class weights which automatically adjust the loss function to penalize misclassifying minority classes more heavily. This improved Critical recall from 0% to 50% while maintaining overall accuracy.

**Learning:**
Sometimes the simplest solution (built-in parameter) works better than complex techniques. I learned to check sklearn's documentation thoroughly before implementing custom solutions.

**Challenge 2: Preserving Code Snippets in Text Preprocessing**

**The Problem:**
Questions contain code like "AttributeError" or "DataFrame.head()" - standard text preprocessing (removing punctuation, lowercasing) destroys these meaningful technical terms.

**Attempted Solutions:**
1. Remove all punctuation - "AttributeError" became "attributeerror" (lost semantic meaning)
2. Keep all punctuation - Noise from question marks, commas reduced feature quality
3. Use regex to identify code blocks - Too complex, didn't generalize

**Final Approach:**
Selective punctuation removal - keep -, _, . but remove others. This preserved technical terms while cleaning natural language.

```python
# From src/preprocessing.py
if self.remove_punctuation:
    text = re.sub(r'[^\w\s\-_.]', '', text)
```

**Result:**
"How do I fix AttributeError in my neural_network?" becomes "how do i fix attributeerror in my neural_network" - preserves technical meaning while normalizing.

**Skills Demonstrated:**
- Understanding linguistic vs. code tokenization differences
- Balancing competing requirements (clean text vs. preserve meaning)
- Iterative testing to validate preprocessing choices

**Challenge 3: Model Selection - TF-IDF vs. Word Embeddings**

**The Problem:**
Should I use simple TF-IDF or sophisticated word embeddings (Word2Vec, BERT) for text representation?

**My Analysis:**
- BERT pros: Captures semantic meaning, handles synonyms, state-of-art accuracy
- BERT cons: Requires 100MB+ model, slow inference (seconds), hard to interpret
- TF-IDF pros: Fast (milliseconds), interpretable feature weights, works well for technical text
- TF-IDF cons: Bag-of-words assumptions, no semantic understanding

**Decision Process:**
1. Reviewed published papers on educational text classification
2. Ran quick experiments with both approaches
3. TF-IDF achieved 100% on category classification (good enough!)
4. Inference speed: 2ms (TF-IDF) vs. 500ms (BERT) - 250x faster
5. Model size: 2MB (TF-IDF) vs. 400MB (BERT)

**Conclusion:**
Chose TF-IDF because it met performance requirements while being simpler, faster, and more interpretable. This taught me that "more sophisticated" doesn't always mean "better" - context and requirements matter.

**If I Were to Do This Project Over Again:**

1. **Real Data Collection:** Replace synthetic data with actual student questions from my classes
   - Build active learning loop where instructors correct misclassifications
   - Use model confidence to flag uncertain predictions for manual review
   - Continuously improve model as it encounters new question patterns

2. **Multi-label Classification:** Currently each question gets one category, but "How do I implement gradient descent in Python?" is both Deep Learning AND Python/Programming
   - Use Multi-Label Logistic Regression or Binary Relevance approach
   - Would require restructuring target labels and evaluation metrics

3. **Additional Features Beyond Text:**
   - Student history: Is this a repeat asker? What's their skill level?
   - Question timing: Asked during lecture vs. 2am (urgency signal)
   - Course context: Week 1 vs. Week 10 questions differ
   - Code quality analysis: Parse code snippets for error patterns

**If Continuing This Project, Next Steps:**

1. **A/B Testing Framework:** Deploy alongside manual triage, measure time savings
2. **Feedback Integration:** Button for instructors to correct classifications
3. **Deployment:** FastAPI endpoint with confidence thresholds for auto-routing
4. **Analytics Dashboard:** Track question trends, identify curriculum gaps

---

## 3. Leveraging AI: AI Coding Assistants

### How I Used AI Tools

**Tools Used:** Claude (code review, documentation), GitHub Copilot (boilerplate)

**What AI Helped With:**

1. **Documentation Generation:** Asked Claude to review my code and suggest docstring improvements
   ```python
   # Before (my original):
   def transform(self, texts):
       return self.vectorizer.transform(texts)
   
   # After (AI-enhanced):
   def transform(self, texts: List[str]) -> np.ndarray:
       """
       Transform texts to TF-IDF features.
       Args:
           texts: List of question texts
       Returns:
           TF-IDF feature matrix
       """
       if not self.is_fitted:
           raise ValueError("Must fit before transform")
       return self.vectorizer.transform(texts)
   ```

2. **Error Handling Patterns:** Copilot suggested validation checks
   ```python
   # I wrote the logic, Copilot suggested the specific validation
   if not self.is_trained:
       raise ValueError("Model must be trained before prediction")
   ```

3. **Visualization Code:** Asked Claude for matplotlib confusion matrix heatmap
   - I specified requirements (seaborn heatmap, class labels, save to file)
   - Claude provided boilerplate, I customized colors and layout

**When AI Didn't Help:**

1. **Design Decisions:** AI suggested Random Forest, but I chose Logistic Regression based on interpretability requirements AI couldn't assess
2. **Hyperparameter Choices:** I determined C=1.0 and ngram_range=(1,2) through experiments
3. **Data Generation:** I designed the synthetic data patterns based on my teaching experience
4. **Debugging:** When TF-IDF returned shape (800, 597), I analyzed why (not 5000 as expected) - many terms appeared in <2 documents

**What AI Modified vs. What I Discarded:**

**Kept & Modified:**
```python
# AI suggested
param_grid = {'C': [0.01, 0.1, 1, 10, 100]}

# I changed to
param_grid = {'C': [0.1, 1.0, 10.0]}  # Narrower range based on CV results
```

**Discarded:**
- AI suggested adding PCA for dimensionality reduction - I rejected because TF-IDF is already efficient and PCA reduces interpretability
- Copilot suggested complex tokenization with spaCy - I used simpler regex because it worked fine

**How I Retained Understanding:**

1. **Code Review:** Every AI-generated line, I asked myself "Do I understand what this does and why?"
2. **Testing:** Ran each component independently to verify behavior
3. **Documentation:** If I couldn't explain it, I rewrote it
4. **Debugging:** When things broke, I fixed them myself without AI help

**Example of My Process:**
```python
# AI suggested this line:
X_train = vectorizer.fit_transform(questions_train)

# I tested my understanding:
print(f"Shape: {X_train.shape}")  # (800, 597)
print(f"Type: {type(X_train)}")   # <class 'scipy.sparse.csr_matrix'>
print(f"Sparsity: {X_train.nnz / (X_train.shape[0] * X_train.shape[1])}")

# Only after confirming I understood sparse matrices and shape, I moved forward
```

---

## 4. Your Best Practices

**Best Practices I've Learned and Applied:**

### Practice 1: Validate Data Before Modeling

**What I Learned:** "Garbage in, garbage out" - model quality depends on data quality

**How I Applied It:**
- Checked class distribution before splitting
- Verified no data leakage between train/test
- Printed sample questions to confirm generation quality
- Visualized feature distributions

```python
# From train.py
print(f"\nCategory distribution:")
print(df['category'].value_counts())  # Confirm balanced classes

print(f"\nSample questions:")
for _, row in df.sample(5).iterrows():
    print(f"Q: {row['question']}")
    print(f"Category: {row['category']} | Urgency: {row['urgency']}")
```

### Practice 2: Modular Code Architecture

**What I Learned:** Separate concerns for testability and reusability

**How I Applied It:**
- `preprocessing.py` - Text cleaning (no ML dependencies)
- `feature_engineering.py` - TF-IDF (no model dependencies)
- `models.py` - Classifiers (no preprocessing logic)

This separation means:
- Can test preprocessing independently
- Can swap TF-IDF for embeddings without touching models
- Can reuse preprocessor in other projects

### Practice 3: Cross-Validation for Generalization

**Why It Matters:** Test set accuracy can be misleading (lucky split)

**How I Applied It:**
```python
cv_scores = classifier.cross_validate(X_train, y_train, cv=5)
print(f"Mean F1: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
```

Category: 100% F1 (±0.0%) - Consistent across folds, trustworthy  
Urgency: 57% F1 (±2.9%) - Some variance but acceptable

### Practice 4: Probability Outputs for Uncertainty

**Why It Matters:** Classification alone doesn't show model confidence

**How I Applied It:**
```python
# From predict.py
prediction = predictor.predict(question, return_probabilities=True)
print(f"Category Confidence:")
for cat, prob in sorted(prediction['category_probabilities'].items()):
    print(f"  {cat}: {prob:.2%}")
```

Example output:
```
Deep Learning: 51.66%
Python/Programming: 20.32%
Machine Learning: 13.85%
```

This shows the model is unsure (51% vs. 20% is close) - flag for manual review.

### Practice 5: Baseline Model First

**What I Learned:** Start simple, add complexity only if needed

**How I Applied It:**
1. Built Logistic Regression baseline (100% category accuracy)
2. Tried Random Forest as "complex" alternative (same performance, slower)
3. Kept Logistic Regression (simpler is better when performance is equal)

**Avoided:**
- Jumping straight to deep learning
- Optimizing before validating the approach works
- Adding features without measuring their impact

---

## Summary

This project demonstrates:

✅ **Full ML Pipeline:** Data → Features → Training → Evaluation → Deployment  
✅ **Feature Engineering:** TF-IDF with thoughtful hyperparameter choices  
✅ **Model Selection:** Justified decisions with experiments and tradeoffs  
✅ **Problem-Solving:** Handled imbalance, ambiguity, preprocessing challenges  
✅ **Code Quality:** Modular, documented, version-controlled, reproducible  
✅ **AI Tool Usage:** Leveraged assistants while maintaining understanding

**Repository:** https://github.com/pmchrislee/student-question-classifier

**Key Files:**
- `train.py` - Main pipeline
- `src/feature_engineering.py` - TF-IDF implementation
- `LINKEDIN_REACH_PROJECT_WALKTHROUGH.md` - Detailed technical explanation

I can confidently discuss any line of code, explain every design decision, and walk through the debugging process for any component. This project showcases not just technical skills but the engineering mindset of building practical, maintainable solutions to real problems.
