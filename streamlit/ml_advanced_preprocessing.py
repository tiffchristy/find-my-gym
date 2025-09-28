#!/usr/bin/env python3
"""
Advanced Text Preprocessing for Gym Recommender
==============================================

This module provides sophisticated text preprocessing techniques including:
- Text normalization (emojis, URLs, special characters, contractions)
- Sentiment-aware processing
- Domain-specific feature extraction
- Advanced tokenization for gym terminology
"""

import re
import unicodedata
import json
import os
import pandas as pd
import numpy as np
from typing import List, Dict, Set, Tuple
from collections import Counter
import contractions
from textblob import TextBlob
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.tag import pos_tag

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
except:
    pass

class AdvancedTextPreprocessor:
    """
    Advanced text preprocessor with normalization and sentiment-aware processing.
    Enhanced to handle class imbalance and gym-specific issues.
    """
    
    def __init__(self, preserve_sentiment=True, preserve_domain_terms=True, 
                 handle_class_imbalance=True, gym_specific_processing=True):
        """
        Initialize the preprocessor.
        
        Args:
            preserve_sentiment: Whether to preserve sentiment-bearing words
            preserve_domain_terms: Whether to preserve gym-specific terms
            handle_class_imbalance: Whether to apply class imbalance handling
            gym_specific_processing: Whether to apply gym-specific preprocessing
        """
        self.preserve_sentiment = preserve_sentiment
        self.preserve_domain_terms = preserve_domain_terms
        self.handle_class_imbalance = handle_class_imbalance
        self.gym_specific_processing = gym_specific_processing
        
        # Initialize NLTK components
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
        # Domain-specific terms to preserve
        self.gym_equipment = {
            'treadmill', 'weights', 'dumbbell', 'barbell', 'squat', 'bench', 'press',
            'machine', 'cable', 'smith', 'leg', 'chest', 'back', 'shoulder', 'bicep',
            'tricep', 'cardio', 'elliptical', 'bike', 'rowing', 'kettlebell', 'plates',
            'rack', 'cage', 'platform', 'mat', 'mirror', 'locker', 'shower', 'sauna',
            'pool', 'studio', 'class', 'yoga', 'pilates', 'spinning', 'crossfit'
        }
        
        self.gym_activities = {
            'workout', 'training', 'exercise', 'fitness', 'strength', 'cardio',
            'muscle', 'gains', 'form', 'technique', 'routine', 'program', 'session',
            'rep', 'set', 'lift', 'run', 'jog', 'stretch', 'warmup', 'cooldown'
        }
        
        self.staff_roles = {
            'trainer', 'instructor', 'coach', 'manager', 'staff', 'receptionist',
            'cleaner', 'auntie', 'uncle', 'brock', 'assistant', 'supervisor'
        }
        
        self.location_terms = {
            'cbd', 'marina', 'raffles', 'tanjong', 'pagar', 'city', 'hall',
            'george', 'street', 'quay', 'one', 'place', 'singapore', 'sg'
        }
        
        # Sentiment-bearing words to preserve
        self.sentiment_words = {
            'amazing', 'excellent', 'fantastic', 'wonderful', 'outstanding', 'brilliant',
            'terrible', 'awful', 'horrible', 'disappointing', 'frustrating', 'annoying',
            'friendly', 'unfriendly', 'helpful', 'rude', 'professional', 'unprofessional',
            'clean', 'dirty', 'modern', 'old', 'spacious', 'crowded', 'quiet', 'noisy',
            'convenient', 'inconvenient', 'worth', 'waste', 'recommend', 'avoid'
        }
        
        # Intensity modifiers
        self.intensity_modifiers = {
            'very', 'extremely', 'incredibly', 'absolutely', 'completely', 'totally',
            'really', 'quite', 'rather', 'somewhat', 'slightly', 'barely', 'hardly'
        }
        
        # General gym issues (data-driven, not gym-specific)
        self.gym_issues = {
            'equipment_issues': {
                'broken', 'not working', 'malfunction', 'out of order', 'faulty',
                'machine', 'equipment', 'treadmill', 'weights', 'cardio'
            },
            'crowding_issues': {
                'crowded', 'overcrowded', 'packed', 'busy', 'wait', 'queue',
                'insufficient', 'shortage', 'peak hours', 'after work', 'full'
            },
            'service_issues': {
                'unfriendly', 'rude', 'unhelpful', 'poor service', 'bad attitude',
                'unprofessional', 'incompetent', 'admin', 'billing', 'credit',
                'staff', 'manager', 'reception'
            },
            'facility_issues': {
                'dirty', 'smelly', 'locker', 'shower', 'toilet', 'maintenance',
                'clean', 'hygiene', 'facility', 'amenities', 'bathroom'
            },
            'pricing_issues': {
                'expensive', 'overpriced', 'cost', 'price', 'money', 'worth',
                'value', 'scam', 'waste', 'membership', 'fee', 'charge'
            }
        }
        
        # Positive indicators to balance negative sentiment
        self.positive_indicators = {
            'excellent', 'amazing', 'fantastic', 'wonderful', 'outstanding',
            'friendly', 'helpful', 'professional', 'clean', 'modern', 'spacious',
            'convenient', 'recommend', 'love', 'great', 'good', 'nice'
        }
        
        # Compile regex patterns
        self._compile_patterns()
        
    def _compile_patterns(self):
        """Compile regex patterns for efficient processing."""
        # URL pattern
        self.url_pattern = re.compile(
            r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        )
        
        # Email pattern
        self.email_pattern = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
        
        # Phone pattern
        self.phone_pattern = re.compile(r'(\+?65)?[6-9]\d{7}')
        
        # Hashtag pattern
        self.hashtag_pattern = re.compile(r'#\w+')
        
        # Mention pattern
        self.mention_pattern = re.compile(r'@\w+')
        
        # Multiple spaces/tabs
        self.whitespace_pattern = re.compile(r'\s+')
        
        # Multiple punctuation
        self.punctuation_pattern = re.compile(r'[!]{2,}|[?]{2,}|[.]{2,}')
        
        # Time pattern (e.g., "6:00 AM", "8:30 PM")
        self.time_pattern = re.compile(r'\b\d{1,2}:\d{2}\s*(AM|PM|am|pm)\b')
        
        # Date pattern
        self.date_pattern = re.compile(r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b')
        
    def normalize_text(self, text: str) -> str:
        """
        Normalize text by handling special characters, emojis, URLs, etc.
        
        Args:
            text: Input text to normalize
            
        Returns:
            Normalized text
        """
        if not isinstance(text, str) or not text.strip():
            return ''
        
        # Convert to string and strip
        text = str(text).strip()
        
        # Handle URLs
        text = self.url_pattern.sub(' [URL] ', text)
        
        # Handle emails
        text = self.email_pattern.sub(' [EMAIL] ', text)
        
        # Handle phone numbers
        text = self.phone_pattern.sub(' [PHONE] ', text)
        
        # Handle hashtags (preserve as they might be discriminative)
        text = self.hashtag_pattern.sub(lambda m: ' ' + m.group().lower() + ' ', text)
        
        # Handle mentions
        text = self.mention_pattern.sub(' [MENTION] ', text)
        
        # Handle time references
        text = self.time_pattern.sub(lambda m: ' ' + m.group().lower() + ' ', text)
        
        # Handle dates
        text = self.date_pattern.sub(' [DATE] ', text)
        
        # Normalize unicode characters
        text = unicodedata.normalize('NFKD', text)
        
        # Handle emojis - convert to text representation
        text = self._handle_emojis(text)
        
        # Normalize whitespace
        text = self.whitespace_pattern.sub(' ', text)
        
        # Normalize punctuation
        text = self.punctuation_pattern.sub(lambda m: m.group()[0], text)
        
        # Remove extra spaces
        text = ' '.join(text.split())
        
        return text.strip()
    
    def _handle_emojis(self, text: str) -> str:
        """Convert emojis to text representations."""
        # Common emoji mappings
        emoji_map = {
            '👍': ' thumbs_up ',
            '👎': ' thumbs_down ',
            '😊': ' smile ',
            '😀': ' happy ',
            '😍': ' love ',
            '😢': ' sad ',
            '😡': ' angry ',
            '🥳': ' celebration ',
            '💪': ' muscle ',
            '🏋️': ' weightlifting ',
            '🏃': ' running ',
            '🚿': ' shower ',
            '🏊': ' swimming ',
            '🧘': ' yoga ',
            '💯': ' perfect ',
            '⭐': ' star ',
            '🔥': ' fire ',
            '💯': ' hundred ',
            '⚠️': ' warning ',
            '✅': ' check ',
            '❌': ' cross ',
        }
        
        for emoji, replacement in emoji_map.items():
            text = text.replace(emoji, replacement)
        
        # Remove any remaining emojis
        text = re.sub(r'[^\w\s@#.,!?;:()\-]', ' ', text)
        
        return text
    
    def expand_contractions(self, text: str) -> str:
        """Expand contractions in text."""
        try:
            return contractions.fix(text)
        except:
            # Fallback if contractions library fails - FIXED: More precise patterns
            contractions_map = {
                "don't": "do not", "won't": "will not", "can't": "cannot",
                "n't": " not", "'re": " are", "'ll": " will", "'d": " would", 
                "I'm": "I am", "you're": "you are", "he's": "he is", "she's": "she is", 
                "it's": "it is", "we're": "we are", "they're": "they are", 
                "I've": "I have", "you've": "you have", "we've": "we have", 
                "they've": "they have", "I'll": "I will", "you'll": "you will", 
                "he'll": "he will", "she'll": "she will", "we'll": "we will", 
                "they'll": "they will"
            }
            
            # Apply contractions in order of specificity (most specific first)
            for contraction, expansion in contractions_map.items():
                text = text.replace(contraction, expansion)
            
            # Handle remaining apostrophe-s cases more carefully
            # Only replace 's when it's clearly a contraction (after pronouns or common words)
            import re
            # Pattern to match 's after pronouns or common words (but not after regular words)
            text = re.sub(r"\b(I|you|he|she|it|we|they|who|what|where|when|why|how)'s\b", r"\1 is", text)
            text = re.sub(r"\b(there|here|that|this)'s\b", r"\1 is", text)
            
            # Handle 've more carefully - only after pronouns
            text = re.sub(r"\b(I|you|we|they)'ve\b", r"\1 have", text)
            
            return text
    
    def extract_domain_features(self, text: str) -> Dict[str, int]:
        """
        Extract domain-specific features from text.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary of feature counts
        """
        text_lower = text.lower()
        features = {}
        
        # Count equipment mentions
        features['equipment_count'] = sum(1 for term in self.gym_equipment if term in text_lower)
        
        # Count activity mentions
        features['activity_count'] = sum(1 for term in self.gym_activities if term in text_lower)
        
        # Count staff mentions
        features['staff_count'] = sum(1 for term in self.staff_roles if term in text_lower)
        
        # Count sentiment words
        features['sentiment_count'] = sum(1 for term in self.sentiment_words if term in text_lower)
        
        # Count intensity modifiers
        features['intensity_count'] = sum(1 for term in self.intensity_modifiers if term in text_lower)
        
        # Count positive indicators
        features['positive_count'] = sum(1 for term in self.positive_indicators if term in text_lower)
        
        # Count hashtags
        features['hashtag_count'] = len(self.hashtag_pattern.findall(text))
        
        # Count exclamation marks (sentiment intensity)
        features['exclamation_count'] = text.count('!')
        
        # Count question marks (uncertainty)
        features['question_count'] = text.count('?')
        
        return features
    
    def get_sentiment_score(self, text: str) -> float:
        """Get sentiment score using TextBlob."""
        try:
            blob = TextBlob(text)
            return blob.sentiment.polarity
        except:
            return 0.0
    
    def detect_gym_issues(self, text: str) -> Dict[str, bool]:
        """
        Detect specific gym issues in text.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary of detected issues
        """
        text_lower = text.lower()
        issues = {}
        
        for issue_type, issue_terms in self.gym_issues.items():
            issues[issue_type] = any(term in text_lower for term in issue_terms)
        
        return issues
    
    def balance_class_weights(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        Calculate class weights to handle imbalanced data.
        
        Args:
            df: DataFrame with 'gym' column
            
        Returns:
            Dictionary of class weights
        """
        if not self.handle_class_imbalance:
            return {}
        
        gym_counts = df['gym'].value_counts()
        total_samples = len(df)
        n_classes = len(gym_counts)
        
        # Calculate balanced class weights
        class_weights = {}
        for gym, count in gym_counts.items():
            class_weights[gym] = total_samples / (n_classes * count)
        
        return class_weights
    
    def apply_sentiment_balancing(self, text: str, rating: int, gym: str = None) -> str:
        """
        Apply sentiment balancing to reduce negative bias.
        
        Args:
            text: Input text
            rating: Review rating (1-5)
            gym: Gym name (optional, for gym-specific balancing)
            
        Returns:
            Balanced text
        """
        # Handle null/NaN values
        if pd.isna(text) or text is None:
            return ""
        
        if not self.handle_class_imbalance or rating >= 4:
            return text
        
        # For low ratings, try to extract positive aspects
        text_lower = text.lower()
        positive_aspects = []
        
        # Look for positive indicators even in negative reviews
        for indicator in self.positive_indicators:
            if indicator in text_lower:
                positive_aspects.append(indicator)
        
        # Look for gym-specific positive terms if gym is provided
        if gym:
            # Extract gym-specific positive terms from high-rated reviews
            # This would be implemented with a gym-specific positive term database
            pass
        
        # If we found positive aspects, add context
        if positive_aspects and len(positive_aspects) >= 1:
            # Add balanced context
            if len(positive_aspects) >= 2:
                positive_context = f"Despite some issues, the gym has {', '.join(positive_aspects[:3])} aspects. "
            else:
                positive_context = f"The gym has {positive_aspects[0]} aspects. "
            return positive_context + text
        
        return text
    
    def detect_gym_specific_issues(self, df: pd.DataFrame) -> Dict[str, Set[str]]:
        """
        Automatically detect gym-specific issues from data analysis.
        
        Args:
            df: Input DataFrame with 'gym' and 'review_text' columns
            
        Returns:
            Dictionary mapping gym names to their specific issue terms
        """
        gym_specific_issues = {}
        
        for gym in df['gym'].unique():
            gym_data = df[df['gym'] == gym]
            
            # Get low-rated reviews for this gym
            low_rated = gym_data[gym_data['rating'] <= 2]
            
            if len(low_rated) < 5:  # Need minimum samples
                continue
                
            # Extract common negative terms
            all_text = ' '.join(low_rated['review_text'].astype(str)).lower()
            words = re.findall(r'\b\w+\b', all_text)
            word_counts = Counter(words)
            
            # Filter for issue-related terms
            issue_terms = set()
            for word, count in word_counts.items():
                if (count >= 3 and len(word) > 3 and 
                    word not in self.stop_words and
                    any(issue_type in word for issue_type in ['broken', 'dirty', 'crowded', 'rude', 'expensive'])):
                    issue_terms.add(word)
            
            if issue_terms:
                gym_specific_issues[gym] = issue_terms
        
        return gym_specific_issues
    
    def create_gym_specific_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create gym-specific features to help distinguish between gyms.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with additional features
        """
        if not self.gym_specific_processing:
            return df
        
        
        # Detect gym-specific issues from data
        gym_specific_issues = self.detect_gym_specific_issues(df)
        
        # Create general issue detection features
        issue_features = df['review_text'].apply(self.detect_gym_issues)
        issue_df = pd.DataFrame(issue_features.tolist())
        
        # Add general issue features
        for col in issue_df.columns:
            df[f'has_{col}'] = issue_df[col].astype(int)
        
        # Add gym-specific issue features
        for gym, issues in gym_specific_issues.items():
            feature_name = f'has_{gym.lower().replace(" ", "_")}_specific_issues'
            df[feature_name] = df.apply(
                lambda row: 1 if (row['gym'] == gym and 
                                any(issue in str(row['review_text']).lower() for issue in issues)) 
                else 0, axis=1
            )
        
        # Create rating-based features
        df['is_high_rating'] = (df['rating'] >= 4).astype(int)
        df['is_low_rating'] = (df['rating'] <= 2).astype(int)
        
        # Create sentiment polarity features
        df['sentiment_positive'] = (df['sentiment_score'] > 0.1).astype(int)
        df['sentiment_negative'] = (df['sentiment_score'] < -0.1).astype(int)
        df['sentiment_neutral'] = ((df['sentiment_score'] >= -0.1) & 
                                 (df['sentiment_score'] <= 0.1)).astype(int)
        
        # Create text complexity features
        # Calculate text complexity safely (avoid division by zero)
        word_counts = df['review_text'].str.split().str.len()
        char_counts = df['review_text'].str.len()
        df['text_complexity'] = word_counts / char_counts.replace(0, 1)  # Replace 0 with 1 to avoid division by zero
        df['text_complexity'] = df['text_complexity'].fillna(0)  # Fill any remaining NaN with 0
        
        df['has_emojis'] = df['review_text'].str.contains(r'[^\w\s]', regex=True).astype(int)
        
        # Create gym performance indicators
        gym_stats = df.groupby('gym').agg({
            'rating': ['mean', 'std', 'count'],
            'sentiment_score': 'mean'
        }).round(3)
        
        # Add gym-level features with NaN handling
        df['gym_avg_rating'] = df['gym'].map(gym_stats[('rating', 'mean')]).fillna(df['rating'].mean())
        df['gym_rating_std'] = df['gym'].map(gym_stats[('rating', 'std')]).fillna(df['rating'].std())
        df['gym_review_count'] = df['gym'].map(gym_stats[('rating', 'count')]).fillna(1)
        df['gym_avg_sentiment'] = df['gym'].map(gym_stats[('sentiment_score', 'mean')]).fillna(df['sentiment_score'].mean())
        
        # Create relative performance features
        df['rating_vs_gym_avg'] = df['rating'] - df['gym_avg_rating']
        df['sentiment_vs_gym_avg'] = df['sentiment_score'] - df['gym_avg_sentiment']
        
        # Final cleanup: replace any remaining NaN values with 0
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        df[numeric_columns] = df[numeric_columns].fillna(0)
        
        return df
    
    def create_custom_stopwords(self, df: pd.DataFrame) -> Set[str]:
        """Create custom stopwords that preserve important terms."""
        stopwords_file = '../data/custom_stopwords.json'
        
        if os.path.exists(stopwords_file):
            try:
                with open(stopwords_file, 'r', encoding='utf-8') as f:
                    custom_stopwords = set(json.load(f))
                print(f"Loaded custom stopwords from {stopwords_file}: {len(custom_stopwords)} terms")
                return custom_stopwords
            except (json.JSONDecodeError, FileNotFoundError, Exception) as e:
                print(f"Error loading stopwords from {stopwords_file}: {e}")
                print("Generating new custom stopwords...")
        
        print("Generating custom stopwords...")
        
        custom_stopwords = self.stop_words.copy()
        
        gym_chains = {
            'anytime', 'fitness', 'first', 'virgin', 'active', 'raffles', 'place',
            'tanjong', 'pagar', 'marina', 'one', 'george', 'street', 'quay',
            'city', 'hall', 'am', '100am', '100', 'upper', 'serangoon', 'west', 
            'coast', 'plaza', 'forge', 'ff', 'msfit', 'tampines', 'bft', 'orchard', 'gym', 'gyms',
            'core collective', 'barry', 'sphere'
        }
        
        custom_stopwords.update(gym_chains)
        
        all_text = ' '.join(df['review_text'].astype(str))
        words = re.findall(r'\b\w+\b', all_text.lower())
        word_counts = Counter(words)
        
        total_reviews = len(df)
        common_threshold = total_reviews * 0.5
        
        for word, count in word_counts.items():
            if count > common_threshold and len(word) > 2:
                custom_stopwords.add(word)
        
        domain_terms = (self.gym_equipment | self.gym_activities | 
                       self.staff_roles | self.sentiment_words | 
                       self.intensity_modifiers)
        
        custom_stopwords = custom_stopwords - domain_terms
        
        try:
            with open(stopwords_file, 'w', encoding='utf-8') as f:
                json.dump(list(custom_stopwords), f, indent=2, ensure_ascii=False)
            print(f"Saved custom stopwords to {stopwords_file}: {len(custom_stopwords)} terms")
        except Exception as e:
            print(f"Error saving stopwords to {stopwords_file}: {e}")
        
        return custom_stopwords
    
    def preprocess_text(self, text: str, custom_stopwords: Set[str]) -> str:
        """
        Main preprocessing function with sentiment-aware processing.
        
        Args:
            text: Input text
            custom_stopwords: Set of stopwords to remove
            
        Returns:
            Preprocessed text
        """
        if not isinstance(text, str) or not text.strip():
            return ''
        
        # Step 1: Normalize text
        text = self.normalize_text(text)
        
        # Step 2: Expand contractions
        text = self.expand_contractions(text)
        
        
        # Step 3: Tokenize
        try:
            tokens = word_tokenize(text.lower())
        except:
            # Fallback to simple tokenization
            tokens = re.findall(r'\b\w+\b', text.lower())
        
        # Step 4: POS tagging for better filtering
        try:
            pos_tags = pos_tag(tokens)
            # Keep only nouns, adjectives, verbs, and adverbs
            tokens = [token for token, pos in pos_tags 
                     if pos.startswith(('NN', 'JJ', 'VB', 'RB'))]
        except:
            pass

        
        # Step 5: Lemmatization with safeguards
        try:
            lemmatized_tokens = []
            for token in tokens:
                # Skip lemmatization for common words that might be incorrectly processed
                if token.lower() in ['was', 'has', 'have', 'had', 'is', 'are', 'were', 'been']:
                    lemmatized_tokens.append(token)
                else:
                    lemmatized_tokens.append(self.lemmatizer.lemmatize(token))
            tokens = lemmatized_tokens
        except:
            pass

        
        # Step 6: Filter tokens
        filtered_tokens = []
        for token in tokens:
            # Skip if too short or too long
            if len(token) < 2 or len(token) > 20:
                continue
            
            # Skip problematic tokens that might be artifacts from incorrect processing
            if token.lower() in ['wa', 'ha', 've', 're', 'll', 'd']:
                continue
            
            # Skip common words that might be incorrectly lemmatized
            # These are legitimate words but might be processed incorrectly
            if token.lower() in ['has', 'was', 'have', 'had']:
                continue
            
            # Skip if it's a stopword
            if token in custom_stopwords:
                continue
            
            # Skip if it's mostly punctuation or numbers
            if not re.search(r'[a-zA-Z]', token):
                continue
            
            filtered_tokens.append(token)

        
        return ' '.join(filtered_tokens)
    
    def preprocess_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Preprocess entire DataFrame with advanced techniques.
        
        Args:
            df: Input DataFrame with 'review_text' column
            
        Returns:
            Preprocessed DataFrame with additional features
        """
        
        # Create custom stopwords
        custom_stopwords = self.create_custom_stopwords(df)
        
        # Clean data - handle null values
        df = df.dropna(subset=['review_text'])
        df['review_text'] = df['review_text'].fillna('')
        
        # Apply sentiment balancing if enabled
        if self.handle_class_imbalance:
            df['balanced_text'] = df.apply(
                lambda row: self.apply_sentiment_balancing(
                    row['review_text'], row['rating'], row.get('gym', None)
                ), 
                axis=1
            )
            # Use balanced text for preprocessing
            text_column = 'balanced_text'
        else:
            text_column = 'review_text'
        
        # Preprocess text
        df['clean_text'] = df[text_column].apply(
            lambda x: self.preprocess_text(x, custom_stopwords)
        )
        
        # Extract domain features
        feature_dicts = df[text_column].apply(self.extract_domain_features)
        feature_df = pd.DataFrame(feature_dicts.tolist())
        
        # Add features to DataFrame
        for col in feature_df.columns:
            df[f'feature_{col}'] = feature_df[col]
        
        # Add sentiment scores
        df['sentiment_score'] = df[text_column].apply(self.get_sentiment_score)
        
        # Create gym-specific features
        df = self.create_gym_specific_features(df)
        
        # Add text length features
        df['text_length'] = df[text_column].str.len()
        df['word_count'] = df[text_column].str.split().str.len()
        df['clean_word_count'] = df['clean_text'].str.split().str.len()
        
        # Filter out very short reviews
        initial_count = len(df)
        df = df[df['clean_word_count'] >= 3]
        filtered_count = len(df)
        
        # Calculate class weights
        if self.handle_class_imbalance:
            class_weights = self.balance_class_weights(df)
            df.attrs['class_weights'] = class_weights
        
        
        
        return df


