import os
import streamlit as st
import nltk

def download_nltk_resources():
    """
    Downloads required NLTK resources safely.
    Uses Streamlit caching to avoid downloading multiple times.
    """
    required_resources = [
        ('corpora/stopwords', 'stopwords'),
        ('corpora/wordnet', 'wordnet'),
        ('corpora/omw-1.4', 'omw-1.4'),
        ('tokenizers/punkt', 'punkt'),
        ('taggers/averaged_perceptron_tagger', 'averaged_perceptron_tagger')
    ]
    
    downloaded = []
    for path, pkg in required_resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)
            downloaded.append(pkg)
    return downloaded

def initialize_directories(base_path=None):
    """
    Initializes data, models, reports, and saved_models directories.
    """
    if base_path is None:
        # Resolve path relative to the file location (which is in src/)
        base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        
    dirs = ['data', 'models', 'reports', 'saved_models']
    created_dirs = {}
    for d in dirs:
        dir_path = os.path.join(base_path, d)
        os.makedirs(dir_path, exist_ok=True)
        created_dirs[d] = dir_path
    return created_dirs

def init_session_state():
    """
    Initializes all the default session state variables needed for the multi-page application.
    """
    if 'nltk_downloaded' not in st.session_state:
        download_nltk_resources()
        st.session_state.nltk_downloaded = True
        
    initialize_directories()
    
    defaults = {
        'raw_df': None,            # Raw DataFrame
        'cleaned_df': None,        # Preprocessed DataFrame
        'text_col': None,          # Automatically or manually selected text column
        'target_col': None,        # Automatically or manually selected label column
        
        # Preprocessing state
        'preprocessed': False,
        'lowercase': True,
        'remove_html': True,
        'remove_urls': True,
        'remove_emojis': True,
        'remove_punctuation': True,
        'remove_numbers': True,
        'remove_whitespace': True,
        'remove_special': True,
        'remove_stopwords': True,
        'normalization': 'Lemmatization', # 'None', 'Stemming', 'Lemmatization'
        
        # Vectorizer and data splits
        'vectorizer_type': 'TF-IDF', # 'TF-IDF', 'Count Vectorizer'
        'max_features': 5000,
        'min_df': 2,
        'max_df': 0.95,
        'ngram_range': (1, 2),
        'binary_tfidf': False,
        
        'train_test_ratio': 0.2,
        'random_state': 42,
        'stratify_split': True,
        
        # Trained models & metrics
        'lr_model': None,
        'nb_model': None,
        'vectorizer': None,
        'model_metrics': {},      # Dict of metric dicts for lr, nb
        'active_tab': 'Home',
        
        # Paths
        'base_path': os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    }
    
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val
