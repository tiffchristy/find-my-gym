"""
Combined preprocessor class used in training.
This class needs to be available for pickle deserialization.
"""

from scipy.sparse import hstack

class CombinedPreprocessor:
    """
    Combined preprocessor class used in training.
    This class needs to be available for pickle deserialization.
    """
    def __init__(self, text_transformer, numerical_transformer, numerical_columns):
        self.text_transformer = text_transformer
        self.numerical_transformer = numerical_transformer
        self.numerical_columns = numerical_columns
        
    def transform(self, X):
        # If X is already processed (sparse matrix), return as is
        if hasattr(X, 'shape') and len(X.shape) == 2:
            return X
        # Otherwise, process the raw data
        X_text = self.text_transformer.transform(X['clean_text'])
        X_num = self.numerical_transformer.transform(X[self.numerical_columns])
        return hstack([X_text, X_num])
