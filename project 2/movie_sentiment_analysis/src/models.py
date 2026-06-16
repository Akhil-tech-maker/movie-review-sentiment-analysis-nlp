import os
import time
import joblib
from datetime import datetime
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.base import BaseEstimator, TransformerMixin

# Custom Transformer for Text Preprocessing to make the sklearn pipeline end-to-end
class TextCleanerTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, use_stemming=False, use_lemmatization=True, remove_stopwords=True,
                 lowercase=True, remove_html=True, remove_urls=True, remove_emojis=True,
                 remove_punctuation=True, remove_numbers=True, remove_whitespace=True,
                 remove_special=True):
        self.use_stemming = use_stemming
        self.use_lemmatization = use_lemmatization
        self.remove_stopwords = remove_stopwords
        self.lowercase = lowercase
        self.remove_html = remove_html
        self.remove_urls = remove_urls
        self.remove_emojis = remove_emojis
        self.remove_punctuation = remove_punctuation
        self.remove_numbers = remove_numbers
        self.remove_whitespace = remove_whitespace
        self.remove_special = remove_special

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        # Local import to avoid circular dependency
        from src.preprocessing import TextPreprocessor
        preprocessor = TextPreprocessor(
            use_stemming=self.use_stemming,
            use_lemmatization=self.use_lemmatization,
            remove_stopwords=self.remove_stopwords
        )
        
        # X can be a Series, list or array
        if isinstance(X, pd.Series):
            return preprocessor.preprocess_series(
                X, lowercase=self.lowercase, remove_html=self.remove_html,
                remove_urls=self.remove_urls, remove_emojis=self.remove_emojis,
                remove_punctuation=self.remove_punctuation, remove_numbers=self.remove_numbers,
                remove_whitespace=self.remove_whitespace, remove_special=self.remove_special
            )
        else:
            return [
                preprocessor.preprocess_single(
                    str(text), lowercase=self.lowercase, remove_html=self.remove_html,
                    remove_urls=self.remove_urls, remove_emojis=self.remove_emojis,
                    remove_punctuation=self.remove_punctuation, remove_numbers=self.remove_numbers,
                    remove_whitespace=self.remove_whitespace, remove_special=self.remove_special
                )['final_text']
                for text in X
            ]

def perform_data_split(df, text_col, target_col, test_size=0.2, random_state=42, stratify=True):
    """
    Splits the DataFrame into train and test sets.
    """
    X = df[text_col]
    y = df[target_col]
    
    stratify_y = y if stratify else None
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify_y
    )
    return X_train, X_test, y_train, y_test

def get_logistic_regression_model(C=1.0, solver='lbfgs', max_iter=100, class_weight=None):
    """
    Instantiates a Logistic Regression model with custom parameters.
    """
    return LogisticRegression(
        C=C,
        solver=solver,
        max_iter=max_iter,
        class_weight=class_weight,
        random_state=42
    )

def get_naive_bayes_model(alpha=1.0, tune_hyperparameters=False, X_train_vec=None, y_train=None):
    """
    Instantiates a Multinomial Naive Bayes model.
    Optionally tunes the alpha parameter using grid search if specified.
    """
    if tune_hyperparameters and X_train_vec is not None and y_train is not None:
        model = MultinomialNB()
        param_grid = {'alpha': [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]}
        grid_search = GridSearchCV(model, param_grid, cv=5, scoring='accuracy')
        grid_search.fit(X_train_vec, y_train)
        return grid_search.best_estimator_
    else:
        return MultinomialNB(alpha=alpha)

def build_and_train_pipeline(classifier, vectorizer, X_train, y_train, preprocessing_config=None):
    """
    Constructs an end-to-end Scikit-learn pipeline (Preprocessing -> Vectorizer -> Classifier)
    and fits it on raw text.
    """
    if preprocessing_config is None:
        preprocessing_config = {}
        
    cleaner = TextCleanerTransformer(**preprocessing_config)
    
    pipeline = Pipeline([
        ('cleaner', cleaner),
        ('vectorizer', vectorizer),
        ('classifier', classifier)
    ])
    
    start_time = time.time()
    pipeline.fit(X_train, y_train)
    training_time = time.time() - start_time
    
    return pipeline, training_time

def save_model_artifact(pipeline, model_name, metrics=None, save_dir='saved_models'):
    """
    Saves the trained pipeline, along with metadata and metrics, using versioning.
    """
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save filenames
    latest_filename = f"{model_name}.pkl"
    versioned_filename = f"{model_name}_{timestamp}.pkl"
    
    latest_path = os.path.join(save_dir, latest_filename)
    versioned_path = os.path.join(save_dir, versioned_filename)
    
    # Package model with metadata
    artifact = {
        'pipeline': pipeline,
        'model_name': model_name,
        'timestamp': timestamp,
        'metrics': metrics or {}
    }
    
    # Save both versioned and latest versions
    joblib.dump(artifact, latest_path)
    joblib.dump(artifact, versioned_path)
    
    return latest_path, versioned_path

def load_model_artifact(model_name, save_dir='saved_models'):
    """
    Loads a saved pipeline artifact by name.
    """
    filename = f"{model_name}.pkl"
    file_path = os.path.join(save_dir, filename)
    
    if not os.path.exists(file_path):
        return None
        
    try:
        artifact = joblib.load(file_path)
        return artifact
    except Exception as e:
        print(f"Error loading model {model_name}: {e}")
        return None

def list_model_versions(save_dir='saved_models'):
    """
    Lists all saved model versions in the saved_models folder.
    """
    if not os.path.exists(save_dir):
        return []
        
    files = os.listdir(save_dir)
    versions = []
    for f in files:
        if f.endswith('.pkl') and '_' in f:
            parts = f.replace('.pkl', '').split('_')
            name = parts[0]
            if len(parts) >= 3:
                # e.g., logistic_regression_20260616_183000
                name = "_".join(parts[:-2])
                date_str = parts[-2]
                time_str = parts[-1]
            else:
                date_str = parts[-1]
                time_str = ""
            versions.append({
                'filename': f,
                'model': name,
                'timestamp': f"{date_str} {time_str}",
                'path': os.path.join(save_dir, f)
            })
    return versions
