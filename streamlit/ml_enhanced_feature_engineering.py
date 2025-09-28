#!/usr/bin/env python3
"""
Enhanced Feature Engineering for Gym Recommender
===============================================

This module provides advanced feature engineering techniques to improve
gym recommendation accuracy by creating more discriminative features.

Author: AI Assistant
Date: 2025
"""

import pandas as pd
import numpy as np
import re
from typing import Dict, List, Tuple
from sklearn.preprocessing import StandardScaler
import textstat
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.tokenize import sent_tokenize
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('vader_lexicon', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
    nltk.download('maxent_ne_chunker', quiet=True)
    nltk.download('words', quiet=True)
except:
    pass


class EnhancedFeatureEngineer:
    """
    Advanced feature engineering class for gym recommendation system.
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize the feature engineer.
        
        Args:
            random_state: Random seed for reproducible results
        """
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.vader_analyzer = SentimentIntensityAnalyzer()
        self.topic_model = None
        self.gym_clusters = None
        
    
    
    def create_advanced_text_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create advanced text features including readability, emotion analysis, etc.
        
        Args:
            df: DataFrame with 'review_text' column
            
        Returns:
            DataFrame with advanced text features
        """
        
        # Readability features
        def calculate_readability(text):
            if pd.isna(text) or not isinstance(text, str):
                return 0
            try:
                return textstat.flesch_reading_ease(text)
            except:
                return 0
        
        df['readability_score'] = df['review_text'].apply(calculate_readability)
        df['is_readable'] = (df['readability_score'] > 60).astype(int)
        
        # Text complexity features
        def safe_sentence_length(text):
            if pd.isna(text) or not isinstance(text, str):
                return 0
            try:
                sentences = sent_tokenize(str(text))
                return np.mean([len(sent.split()) for sent in sentences]) if sentences else 0
            except:
                # Fallback to simple sentence splitting
                sentences = str(text).split('.')
                return np.mean([len(sent.split()) for sent in sentences if sent.strip()]) if sentences else 0
        
        df['avg_sentence_length'] = df['review_text'].apply(safe_sentence_length)
        
        df['vocabulary_diversity'] = df['review_text'].apply(
            lambda x: len(set(str(x).lower().split())) / len(str(x).split()) if pd.notna(x) and len(str(x).split()) > 0 else 0
        )
                
        # Emotion analysis using VADER
        def get_emotion_scores(text):
            if pd.isna(text) or not isinstance(text, str):
                return {'positive_emotion': 0, 'negative_emotion': 0, 'neutral_emotion': 0, 'compound_emotion': 0}
            
            try:
                scores = self.vader_analyzer.polarity_scores(text)
                return {
                    'positive_emotion': scores['pos'],
                    'negative_emotion': scores['neg'],
                    'neutral_emotion': scores['neu'],
                    'compound_emotion': scores['compound']
                }
            except:
                return {'positive_emotion': 0, 'negative_emotion': 0, 'neutral_emotion': 0, 'compound_emotion': 0}
        
        emotion_features = df['review_text'].apply(get_emotion_scores)
        emotion_df = pd.DataFrame(emotion_features.tolist())
        df = pd.concat([df, emotion_df], axis=1)
        
        return df
    
    
    def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create interaction features between different variables.
        
        Args:
            df: DataFrame with various features
            
        Returns:
            DataFrame with interaction features
        """
        
        
        # Gym-specific sentiment patterns
        if 'gym' in df.columns and 'sentiment_score' in df.columns:
            gym_sentiment_stats = df.groupby('gym')['sentiment_score'].agg(['mean', 'std']).round(3)
            df['gym_avg_sentiment'] = df['gym'].map(gym_sentiment_stats['mean'])
            df['gym_sentiment_std'] = df['gym'].map(gym_sentiment_stats['std'])
            df['sentiment_vs_gym_avg'] = df['sentiment_score'] - df['gym_avg_sentiment']
        
        return df
    
    
    
    def engineer_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply all feature engineering techniques.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with all engineered features
        """
        
        # Create a copy to avoid modifying original
        df_enhanced = df.copy()
        
        # Apply feature engineering methods
        df_enhanced = self.create_advanced_text_features(df_enhanced)
        df_enhanced = self.create_interaction_features(df_enhanced)

        
        # Fill any remaining NaN values
        numeric_columns = df_enhanced.select_dtypes(include=[np.number]).columns
        df_enhanced[numeric_columns] = df_enhanced[numeric_columns].fillna(0)
        
        
        return df_enhanced
    
    def get_feature_importance(self, df: pd.DataFrame, target_col: str = 'gym') -> pd.DataFrame:
        """
        Get feature importance scores for the engineered features.
        
        Args:
            df: DataFrame with features
            target_col: Target column name
            
        Returns:
            DataFrame with feature importance scores
        """
        try:
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.feature_selection import mutual_info_classif
            
            # Prepare features and target
            feature_cols = [col for col in df.columns if col not in [target_col, 'review_text', 'clean_text']]
            X = df[feature_cols].fillna(0)
            y = df[target_col]
            
            # Random Forest feature importance
            rf = RandomForestClassifier(n_estimators=100, random_state=self.random_state)
            rf.fit(X, y)
            
            # Mutual information
            mi_scores = mutual_info_classif(X, y, random_state=self.random_state)
            
            # Create importance DataFrame
            importance_df = pd.DataFrame({
                'feature': feature_cols,
                'rf_importance': rf.feature_importances_,
                'mutual_info': mi_scores
            }).sort_values('rf_importance', ascending=False)
            
            return importance_df
            
        except Exception as e:
            print(f"Feature importance calculation failed: {e}")
            return pd.DataFrame()


