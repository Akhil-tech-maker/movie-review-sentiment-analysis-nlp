# Movie Review Sentiment Analysis Hub 🎬

A complete, production-ready Movie Review Sentiment Analysis project using NLP and Machine Learning in Python with an interactive Streamlit dashboard. The application classifies movie reviews as positive or negative and provides diagnostics, exploratory data analysis, visual model comparisons, automated PDF reporting, and local Explainable AI explanations.

---

## 🚀 Key Features

1. **Dataset Management**:
   - Supports custom CSV file uploads with automatic text and class label column detection.
   - Computes shape, column data types, missing values, duplicates, and class distributions.
   - Exposes downloadable preprocessed datasets.
   - Provides a high-quality default IMDB movie review dataset for instant out-of-the-box exploration.

2. **Exploratory Data Analysis (EDA)**:
   - Sentiment distribution bar/pie charts.
   - Review text character-length and word-count distributions.
   - Interactive Plotly horizontal bar charts displaying unigrams, bigrams, and trigrams.
   - Beautiful dark-themed Word Clouds for all reviews, positive reviews, and negative reviews.

3. **NLP Preprocessing Pipeline**:
   - Customizable cleaning: lowercasing, HTML tag removal, URL stripping, emoji removal, punctuation stripping, numbers removal, whitespace normalization, and special character removal.
   - Tokenization via NLTK word tokenizer.
   - Stopword removal using the NLTK English stopwords dictionary.
   - Toggable Normalization: Stemming (Porter Stemmer) or Lemmatization (WordNet Lemmatizer).
   - Real-time interactive text cleaning previews.

4. **Feature Engineering**:
   - Tunable TF-IDF Vectorizer or Count Vectorizer.
   - Slider configurations for max vocabulary size, minimum/maximum document frequency (min_df/max_df), N-gram range, and binary representations.
   - Diagnostics: vocabulary size, sparse matrix shapes, density ratios, and corpus-wide top features.

5. **Model Training & Pipelines**:
   - Configurable Train-Test split ratios, seeds, and stratified splits.
   - Adjustable hyperparameters for:
     - **Logistic Regression**: Regularization strength `C`, solver types (`lbfgs`, `liblinear`, `saga`), max iterations, and class weighting (`balanced` or None).
     - **Multinomial Naive Bayes**: Laplace smoothing parameter `alpha` and GridSearchCV automatic hyperparameter tuning.
   - Uses Scikit-learn Pipelines combining custom preprocessing transformers, vectorizers, and estimators for seamless end-to-end classification.

6. **Model Evaluation & Diagnostics**:
   - Classification metrics: Accuracy, Precision, Recall, F1 Score, and ROC-AUC.
   - Interactive Plotly visualizations: Confusion Matrix heatmaps, ROC Curves, and Precision-Recall Curves.
   - Grouped metrics bar charts comparing trained models side-by-side.

7. **Real-Time Sentiment Prediction & Explainable AI (XAI)**:
   - Enter reviews manually or upload `.txt` reviews.
   - Color-coded outcomes (Green = Positive, Red = Negative) showing probability scores.
   - **Local Feature Importance (Explainable AI)**: Identifies exactly which words in the review pushed the prediction towards positive vs negative class using model coefficients or log probability odds ratios.
   - Human-readable explanations explaining the model's reasoning.

8. **Batch Predictions**:
   - Predict sentiment classifications and confidence levels for uploaded CSV datasets.
   - Export results to downloadable formatted Excel spreadsheets and CSV tables.

9. **Automated PDF Reports**:
   - Compile comprehensive PDF summary reports containing shape diagnostics, training metrics, confusion matrix tables, business insights, and sample prediction records.

---

## 📁 Project Structure

```
movie_sentiment_analysis/
├── app.py                      # Main Streamlit dashboard coordinator
├── requirements.txt            # Python environment packages
├── README.md                   # Setup and walkthrough documentation
├── data/                       # Default and uploaded dataset repository
│   └── sample_movie_reviews.csv
├── saved_models/               # Serialized versioned models (joblib pkl)
│   ├── logistic_regression.pkl
│   └── naive_bayes.pkl
└── src/                        # Modular NLP & ML package
    ├── __init__.py
    ├── data_handler.py         # CSV loading, diagnostics, and column detection
    ├── preprocessing.py        # Tokenization, cleaning, and normalization
    ├── feature_engineering.py  # TF-IDF & Count vectorization
    ├── models.py               # Custom pipelines, estimators, and saving
    ├── evaluation.py           # Core evaluation metrics and curve calculators
    ├── prediction.py           # Real-time predictions, batch predictions, and XAI
    ├── visualization.py        # Plotly charts and Word Clouds
    ├── utils.py                # Directories, caching, state, and NLTK downloads
    └── report_generator.py     # Styled PDF summaries and Excel prediction sheets
```

---

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.11+
- virtualenv or conda (recommended)

### Installation Steps
1. Navigate to the project directory:
   ```bash
   cd "movie_sentiment_analysis"
   ```

2. Create a virtual environment and activate it:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```

---

## 🖥️ Running the Dashboard

Launch the Streamlit server:
```bash
streamlit run app.py
```
This will open the application in your default web browser (typically at `http://localhost:8501`).

---

## 💡 Machine Learning Architecture Notes

- **End-to-End Pipelines**: In `src/models.py`, we construct custom Scikit-learn pipelines with `TextCleanerTransformer` as a custom component. This allows the serialized pipeline file (`.pkl`) to ingest raw text and produce classifications directly, eliminating preprocessing alignment errors during production deployment.
- **Explainability Calculations**:
  - For **Logistic Regression**, word contribution is calculated as:
    $$\text{Contribution}(w) = \text{TF-IDF}(w) \times \beta_w$$
    where $\beta_w$ is the coefficient weight assigned to word $w$ by the model.
  - For **Multinomial Naive Bayes**, word contribution is computed as:
    $$\text{Contribution}(w) = \text{TF-IDF}(w) \times (\log P(w|\text{positive}) - \log P(w|\text{negative}))$$
    which captures the log-odds ratio of a word's occurrence in positive vs negative texts.
