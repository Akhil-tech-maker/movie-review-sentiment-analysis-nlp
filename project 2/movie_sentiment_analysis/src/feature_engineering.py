import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer

class FeatureEngineer:
    def __init__(self, vectorizer_type='TF-IDF', max_features=5000, min_df=2, max_df=0.95, 
                 ngram_range=(1, 2), binary=False):
        self.vectorizer_type = vectorizer_type
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.ngram_range = ngram_range
        self.binary = binary
        
        self.vectorizer = None

    def fit_transform(self, corpus):
        """
        Fits the selected vectorizer on the corpus and returns the sparse matrix representation.
        """
        if self.vectorizer_type == 'TF-IDF':
            self.vectorizer = TfidfVectorizer(
                max_features=self.max_features,
                min_df=self.min_df,
                max_df=self.max_df,
                ngram_range=self.ngram_range,
                binary=self.binary
            )
        elif self.vectorizer_type == 'Count Vectorizer':
            self.vectorizer = CountVectorizer(
                max_features=self.max_features,
                min_df=self.min_df,
                max_df=self.max_df,
                ngram_range=self.ngram_range,
                binary=self.binary
            )
        elif self.vectorizer_type == 'Word Embeddings (Placeholder)':
            # Placeholder for Word Embeddings
            raise NotImplementedError(
                "Word Embeddings are not supported yet. "
                "Please select TF-IDF or Count Vectorizer."
            )
        else:
            raise ValueError(f"Unknown vectorizer type: {self.vectorizer_type}")
            
        sparse_matrix = self.vectorizer.fit_transform(corpus)
        return sparse_matrix

    def transform(self, corpus):
        """
        Transforms a corpus using the fitted vectorizer.
        """
        if self.vectorizer is None:
            raise ValueError("Vectorizer has not been fitted yet.")
        return self.vectorizer.transform(corpus)

    def get_features_info(self, sparse_matrix):
        """
        Returns metadata about the vectorized sparse matrix:
        - Vocabulary size
        - Dimensions (shape)
        - Density percentage
        """
        if self.vectorizer is None:
            return {}
            
        vocab = self.vectorizer.get_feature_names_out()
        vocab_size = len(vocab)
        shape = sparse_matrix.shape
        
        # Calculate matrix density
        non_zero = sparse_matrix.nnz
        total_elements = shape[0] * shape[1]
        density = (non_zero / total_elements) * 100 if total_elements > 0 else 0
        
        return {
            'vocabulary_size': vocab_size,
            'dimensions': shape,
            'density_percentage': round(density, 4),
            'feature_names': vocab
        }

    def get_top_features(self, sparse_matrix, top_n=20):
        """
        Computes the most important features based on the average TF-IDF / term-frequency values 
        across all documents in the corpus.
        """
        if self.vectorizer is None:
            return pd.DataFrame()
            
        feature_names = self.vectorizer.get_feature_names_out()
        
        # Sum the vectorizer scores for each feature across all rows
        summed_scores = np.asarray(sparse_matrix.sum(axis=0)).ravel()
        
        # Mean scores
        mean_scores = np.asarray(sparse_matrix.mean(axis=0)).ravel()
        
        df_features = pd.DataFrame({
            'feature': feature_names,
            'sum_score': summed_scores,
            'mean_score': mean_scores
        })
        
        # Sort and return the top N features
        df_features = df_features.sort_values(by='sum_score', ascending=False).head(top_n)
        return df_features.reset_index(drop=True)
