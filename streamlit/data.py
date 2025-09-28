"""
Data loading and management functions for GymFinder app.
"""
import pandas as pd
import streamlit as st
import json
import os
from config import SAMPLE_GYMS, GYM_TERMS_PATH
from utils import safe_execute


@st.cache_data
def load_gym_data():
    """Load sample gym data."""
    return pd.DataFrame(SAMPLE_GYMS)


@st.cache_data
def load_gym_top_terms():
    """Load gym top terms data for word cloud generation."""
    def _load_terms():
        with open(GYM_TERMS_PATH, 'r') as f:
            data = json.load(f)
        
        # Transform the data structure to match expected format
        # Original: {"gyms": [{"name": "Gym Name", "top_terms": [...]}]}
        # Expected: {"Gym Name": {"top_terms": [...]}}
        gym_terms_dict = {}
        for gym in data.get('gyms', []):
            gym_name = gym.get('name', 'Unknown Gym')
            gym_terms_dict[gym_name] = {
                'top_terms': gym.get('top_terms', []),
                'avg_sentiment': gym.get('avg_sentiment', 0.0),
                'min_sentiment': gym.get('min_sentiment', 0.0),
                'max_sentiment': gym.get('max_sentiment', 0.0),
                'review_sentiment_scores': gym.get('review_sentiment_scores', 0.0),
            }
        
        return gym_terms_dict
    
    return safe_execute(_load_terms, context="loading gym top terms", default_return={})




def sort_gyms(df, sort_option):
    """Sort gyms by name with ascending or descending order."""
    if sort_option == "Name (A-Z)":
        return df.sort_values("name", ascending=True)
    elif sort_option == "Name (Z-A)":
        return df.sort_values("name", ascending=False)
    else:
        return df
