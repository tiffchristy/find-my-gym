"""
Machine learning model functionality for GymFinder app.
This module provides model loading and prediction capabilities using the same approach as test.py.
"""
import pandas as pd
import pickle
import numpy as np
from scipy.sparse import hstack
import sys
import os

# Add the current directory to the path to import modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from ml_advanced_preprocessing import AdvancedTextPreprocessor
from ml_enhanced_feature_engineering import EnhancedFeatureEngineer
from config import MODEL_PATH
from utils import safe_execute


class CombinedPreprocessor:
    """Combined preprocessor for text and numerical features."""
    def __init__(self, text_transformer, numerical_transformer, numerical_columns):
        self.text_transformer = text_transformer
        self.numerical_transformer = numerical_transformer
        self.numerical_columns = numerical_columns
        
    def transform(self, X):
        # If X is already processed (sparse matrix), return as is
        if hasattr(X, 'shape') and len(X.shape) == 2 and not hasattr(X, 'columns'):
            return X
        # Otherwise, process the raw data
        X_text = self.text_transformer.transform(X['clean_text'])
        
        # Use the exact same numerical columns as training
        # Ensure all required columns are present
        missing_cols = set(self.numerical_columns) - set(X.columns)
        if missing_cols:
            # Fill missing columns with 0
            for col in missing_cols:
                X[col] = 0
        
        # Process numerical features using the trained transformer
        try:
            # Ensure all numerical columns are actually numeric
            numerical_data = X[self.numerical_columns].apply(pd.to_numeric, errors='coerce').fillna(0)
            
            # Use the trained numerical transformer (not create a new one)
            X_num = self.numerical_transformer.transform(numerical_data)
            return hstack([X_text, X_num])
        except Exception as e:
            # Fallback to text-only features
            return X_text


# @st.cache_resource
def load_model():
    """Load the trained model from pickle file with comprehensive error handling."""
    def _load_model():
        if not os.path.exists(MODEL_PATH):
            return None
        
        try:
            # Make CombinedPreprocessor available in the __main__ module for pickle
            import __main__
            __main__.CombinedPreprocessor = CombinedPreprocessor
            
            with open(MODEL_PATH, 'rb') as f:
                model_data = pickle.load(f)
            
            
            return model_data
        except Exception as e:
            return None
    
    return safe_execute(_load_model, context="loading model", default_return=None)


def preprocess_text(text, rating=5.0):
    """Preprocess a single text using the same preprocessing pipeline as test.py."""
    # Create a DataFrame with the same structure as training data
    df_input = pd.DataFrame({
        'review_text': [text],
        'rating': [rating],
        'gym': ['Unknown']
    })
    
    # Apply text preprocessing using the same settings as training
    text_preprocessor = AdvancedTextPreprocessor(
        preserve_sentiment=True,
        preserve_domain_terms=True,
        handle_class_imbalance=True,
        gym_specific_processing=True
    )
    
    df_processed = text_preprocessor.preprocess_dataframe(df_input)
    
    # Check if preprocessing resulted in empty DataFrame
    if df_processed.empty or 'clean_text' not in df_processed.columns:
        return None
        
    clean_text = df_processed['clean_text'].iloc[0]
    
    # Check if clean_text is empty or NaN
    if pd.isna(clean_text) or not clean_text.strip():
        # Use original text as fallback
        clean_text = text.strip()
        if not clean_text:
            return None
    
    # Apply feature engineering using the same settings as training
    feature_engineer = EnhancedFeatureEngineer(random_state=42)
    df_features = feature_engineer.engineer_all_features(df_processed)
    
    return df_features


def predict_gym(text, model_data, rating=5.0):
    """
    Predict gym from text input using the loaded model.
    This function uses the exact same feature engineering pipeline as test.py.
    
    Args:
        text (str): The review text to predict
        model_data (dict): Loaded model data
        rating (float): The rating associated with the review
    
    Returns:
        tuple: (predicted_gym, confidence_scores, processed_text)
    """
    if model_data is None:
        return None, None
    
    try:
        pipeline = model_data['pipeline']
        classifier = pipeline['classifier']
        preprocessor = pipeline.get('preprocessor')
        feature_selector = pipeline.get('feature_selector')
        
        # Preprocess the text using the same approach as test.py
        df_features = preprocess_text(text, rating)
        if df_features is None:
            return None, None
        
        # Use the exact same preprocessing pipeline as training
        if preprocessor:
            # Check if preprocessor has the expected structure
            if hasattr(preprocessor, 'text_transformer') and hasattr(preprocessor, 'numerical_columns'):
                # Ensure all required columns are present
                missing_cols = set(preprocessor.numerical_columns) - set(df_features.columns)
                if missing_cols:
                    # Fill missing columns with 0
                    for col in missing_cols:
                        df_features[col] = 0
                
                # Ensure clean_text column exists
                if 'clean_text' not in df_features.columns:
                    df_features['clean_text'] = df_features.get('review_text', '')
            
            X_processed = preprocessor.transform(df_features)
        else:
            return None, None
        
        # Apply feature selection if available
        if feature_selector:
            X_processed = feature_selector.transform(X_processed)
        
        # Make prediction
        prediction = classifier.predict(X_processed)[0]
        
        # Get prediction probabilities if available
        confidence_scores = None
        if hasattr(classifier, 'predict_proba'):
            probabilities = classifier.predict_proba(X_processed)[0]
            classes = classifier.classes_
            confidence_scores = dict(zip(classes, probabilities))
        
        # Get processed text
        # processed_text = df_features['clean_text'].iloc[0] if 'clean_text' in df_features.columns else text
        
        return prediction, confidence_scores
        
    except Exception as e:
        return None, None


