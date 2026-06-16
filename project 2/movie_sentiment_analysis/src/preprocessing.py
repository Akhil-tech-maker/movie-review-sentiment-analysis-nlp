import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer

class TextPreprocessor:
    def __init__(self, use_stemming=False, use_lemmatization=True, remove_stopwords=True):
        self.use_stemming = use_stemming
        self.use_lemmatization = use_lemmatization
        self.remove_stopwords = remove_stopwords
        
        # Initialize tokenizers and lists
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()
        
        try:
            self.stop_words = set(stopwords.words('english'))
        except LookupError:
            # Fallback if NLTK is not fully loaded in the environment
            self.stop_words = set()

    def clean_text(self, text, lowercase=True, remove_html=True, remove_urls=True, 
                   remove_emojis=True, remove_punctuation=True, remove_numbers=True, 
                   remove_whitespace=True, remove_special=True):
        """
        Applies basic text cleaning steps.
        """
        if not isinstance(text, str):
            text = str(text)
            
        # 1. Lowercase
        if lowercase:
            text = text.lower()
            
        # 2. HTML Tags
        if remove_html:
            text = re.sub(r'<[^>]*>', ' ', text)
            
        # 3. URLs
        if remove_urls:
            text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
            
        # 4. Emojis (removes characters outside the Basic Multilingual Plane)
        if remove_emojis:
            text = re.sub(r'[\U00010000-\U0010ffff]', ' ', text)
            
        # 5. Numbers
        if remove_numbers:
            text = re.sub(r'\d+', ' ', text)
            
        # 6. Punctuation & Special Characters
        if remove_punctuation:
            # Replaces punctuation with a space to avoid joining words
            text = text.translate(str.maketrans(string.punctuation, ' ' * len(string.punctuation)))
            
        if remove_special:
            # Keep only letters and spaces
            text = re.sub(r'[^a-zA-Z\s]', ' ', text)
            
        # 7. Extra Whitespace
        if remove_whitespace:
            text = re.sub(r'\s+', ' ', text).strip()
            
        return text

    def preprocess_single(self, text, lowercase=True, remove_html=True, remove_urls=True, 
                          remove_emojis=True, remove_punctuation=True, remove_numbers=True, 
                          remove_whitespace=True, remove_special=True):
        """
        Runs the full preprocessing pipeline on a single string and returns
        original, cleaned text, and tokens.
        """
        # Clean text
        cleaned = self.clean_text(
            text, lowercase=lowercase, remove_html=remove_html, remove_urls=remove_urls,
            remove_emojis=remove_emojis, remove_punctuation=remove_punctuation,
            remove_numbers=remove_numbers, remove_whitespace=remove_whitespace,
            remove_special=remove_special
        )
        
        # Tokenization
        try:
            tokens = word_tokenize(cleaned)
        except LookupError:
            tokens = cleaned.split()
            
        # Stopword Removal
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in self.stop_words]
            
        # Normalization
        if self.use_lemmatization:
            tokens = [self.lemmatizer.lemmatize(t) for t in tokens]
        elif self.use_stemming:
            tokens = [self.stemmer.stem(t) for t in tokens]
            
        # Reconstruct final cleaned string
        final_cleaned_text = ' '.join(tokens)
        
        return {
            'original': text,
            'cleaned': cleaned,
            'tokens': tokens,
            'final_text': final_cleaned_text
        }

    def preprocess_series(self, series, lowercase=True, remove_html=True, remove_urls=True, 
                          remove_emojis=True, remove_punctuation=True, remove_numbers=True, 
                          remove_whitespace=True, remove_special=True):
        """
        Applies preprocessing on a Pandas series. Returns a Series of preprocessed text.
        """
        return series.apply(
            lambda x: self.preprocess_single(
                x, lowercase=lowercase, remove_html=remove_html, remove_urls=remove_urls,
                remove_emojis=remove_emojis, remove_punctuation=remove_punctuation,
                remove_numbers=remove_numbers, remove_whitespace=remove_whitespace,
                remove_special=remove_special
            )['final_text']
        )
