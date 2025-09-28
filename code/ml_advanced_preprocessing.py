import re
import unicodedata
import pandas as pd
import numpy as np
import json
import os
from typing import Dict, Set
from collections import Counter
import contractions
from textblob import TextBlob
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.tag import pos_tag

try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
except:
    print("NLTK data download failed. Some features may not work properly.")

class AdvancedTextPreprocessor:
    """Advanced text preprocessor with normalization and sentiment-aware processing."""
    
    def __init__(self, preserve_sentiment=True, preserve_domain_terms=True, 
                 handle_class_imbalance=True, gym_specific_processing=True):
        """Initialize the preprocessor."""
        self.preserve_sentiment = preserve_sentiment
        self.preserve_domain_terms = preserve_domain_terms
        self.handle_class_imbalance = handle_class_imbalance
        self.gym_specific_processing = gym_specific_processing
        
        # Initialize NLTK components
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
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
        
        self.sentiment_words = {
            'amazing', 'excellent', 'fantastic', 'wonderful', 'outstanding', 'brilliant',
            'terrible', 'awful', 'horrible', 'disappointing', 'frustrating', 'annoying',
            'friendly', 'unfriendly', 'helpful', 'rude', 'professional', 'unprofessional',
            'clean', 'dirty', 'modern', 'old', 'spacious', 'crowded', 'quiet', 'noisy',
            'convenient', 'inconvenient', 'worth', 'waste', 'recommend', 'avoid'
        }
        
        self.intensity_modifiers = {
            'very', 'extremely', 'incredibly', 'absolutely', 'completely', 'totally',
            'really', 'quite', 'rather', 'somewhat', 'slightly', 'barely', 'hardly'
        }
        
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
        
        self.positive_indicators = {
            'excellent', 'amazing', 'fantastic', 'wonderful', 'outstanding',
            'friendly', 'helpful', 'professional', 'clean', 'modern', 'spacious',
            'convenient', 'recommend', 'love', 'great', 'good', 'nice'
        }
        
        self._compile_patterns()
        
    def _compile_patterns(self):
        """Compile regex patterns for efficient processing."""
        self.url_pattern = re.compile(
            r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        )
        
        self.email_pattern = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
        
        self.phone_pattern = re.compile(r'(\+?65)?[6-9]\d{7}')
        
        self.hashtag_pattern = re.compile(r'#\w+')
        
        self.mention_pattern = re.compile(r'@\w+')
        
        self.whitespace_pattern = re.compile(r'\s+')
        
        self.punctuation_pattern = re.compile(r'[!]{2,}|[?]{2,}|[.]{2,}')
        
        self.time_pattern = re.compile(r'\b\d{1,2}:\d{2}\s*(AM|PM|am|pm)\b')
        
        self.date_pattern = re.compile(r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b')
        
    def normalize_text(self, text: str) -> str:
        """Normalize text by handling special characters, emojis, URLs, etc."""
        if not isinstance(text, str) or not text.strip():
            return ''
        
        text = str(text).strip()
        
        text = self.url_pattern.sub(' [URL] ', text)
        text = self.email_pattern.sub(' [EMAIL] ', text)
        text = self.phone_pattern.sub(' [PHONE] ', text)
        text = self.hashtag_pattern.sub(lambda m: ' ' + m.group().lower() + ' ', text)
        text = self.mention_pattern.sub(' [MENTION] ', text)
        text = self.time_pattern.sub(lambda m: ' ' + m.group().lower() + ' ', text)
        text = self.date_pattern.sub(' [DATE] ', text)
        
        text = unicodedata.normalize('NFKD', text)
        text = self._handle_emojis(text)
        text = self.whitespace_pattern.sub(' ', text)
        text = self.punctuation_pattern.sub(lambda m: m.group()[0], text)
        text = ' '.join(text.split())
        
        return text.strip()
    
    def _handle_emojis(self, text: str) -> str:
        """Convert emojis to text representations."""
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
        
        text = re.sub(r'[^\w\s@#.,!?;:()\-]', ' ', text)
        
        return text
    
    def expand_contractions(self, text: str) -> str:
        """Expand contractions in text."""
        try:
            return contractions.fix(text)
        except:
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
            
            for contraction, expansion in contractions_map.items():
                text = text.replace(contraction, expansion)
            
            import re
            text = re.sub(r"\b(I|you|he|she|it|we|they|who|what|where|when|why|how)'s\b", r"\1 is", text)
            text = re.sub(r"\b(there|here|that|this)'s\b", r"\1 is", text)
            text = re.sub(r"\b(I|you|we|they)'ve\b", r"\1 have", text)
            
            return text
    
    def extract_domain_features(self, text: str) -> Dict[str, int]:
        """Extract domain-specific features from text."""
        text_lower = text.lower()
        features = {}
        
        features['equipment_count'] = sum(1 for term in self.gym_equipment if term in text_lower)
        features['activity_count'] = sum(1 for term in self.gym_activities if term in text_lower)
        features['staff_count'] = sum(1 for term in self.staff_roles if term in text_lower)
        features['sentiment_count'] = sum(1 for term in self.sentiment_words if term in text_lower)
        features['intensity_count'] = sum(1 for term in self.intensity_modifiers if term in text_lower)
        features['positive_count'] = sum(1 for term in self.positive_indicators if term in text_lower)
        features['hashtag_count'] = len(self.hashtag_pattern.findall(text))
        features['exclamation_count'] = text.count('!')
        features['question_count'] = text.count('?')
        
        return features
    
    def get_sentiment_score(self, text: str) -> float:
        """Get sentiment score using TextBlob."""
        try:
            return TextBlob(text).sentiment.polarity
        except:
            return 0.0
    
    def detect_gym_issues(self, text: str) -> Dict[str, bool]:
        """Detect specific gym issues in text."""
        text_lower = text.lower()
        issues = {}
        
        for issue_type, issue_terms in self.gym_issues.items():
            issues[issue_type] = any(term in text_lower for term in issue_terms)
        
        return issues
    
    def balance_class_weights(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate class weights to handle imbalanced data."""
        if not self.handle_class_imbalance:
            return {}
        
        gym_counts = df['gym'].value_counts()
        total_samples = len(df)
        n_classes = len(gym_counts)
        
        class_weights = {}
        for gym, count in gym_counts.items():
            class_weights[gym] = total_samples / (n_classes * count)
        
        return class_weights
    
    def apply_sentiment_balancing(self, text: str, rating: int, gym: str = None) -> str:
        """Apply sentiment balancing to reduce negative bias."""
        if pd.isna(text) or text is None:
            return ""
        
        if not self.handle_class_imbalance or rating >= 4:
            return text
        
        text_lower = text.lower()
        positive_aspects = []
        
        for indicator in self.positive_indicators:
            if indicator in text_lower:
                positive_aspects.append(indicator)
        
        if positive_aspects and len(positive_aspects) >= 1:
            if len(positive_aspects) >= 2:
                positive_context = f"Despite some issues, the gym has {', '.join(positive_aspects[:3])} aspects. "
            else:
                positive_context = f"The gym has {positive_aspects[0]} aspects. "
            return positive_context + text
        
        return text
    
    
    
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
        """Main preprocessing function with sentiment-aware processing."""
        if not isinstance(text, str) or not text.strip():
            return ''
        
        text = self.normalize_text(text)
        text = self.expand_contractions(text)
        
        try:
            tokens = word_tokenize(text.lower())
        except:
            tokens = re.findall(r'\b\w+\b', text.lower())
        
        try:
            pos_tags = pos_tag(tokens)
            tokens = [token for token, pos in pos_tags 
                     if pos.startswith(('NN', 'JJ', 'VB', 'RB'))]
        except:
            pass
        
        try:
            lemmatized_tokens = []
            for token in tokens:
                if token.lower() in ['was', 'has', 'have', 'had', 'is', 'are', 'were', 'been']:
                    lemmatized_tokens.append(token)
                else:
                    lemmatized_tokens.append(self.lemmatizer.lemmatize(token))
            tokens = lemmatized_tokens
        except:
            pass
        
        filtered_tokens = []
        for token in tokens:
            if len(token) < 2 or len(token) > 20:
                continue
            
            if token.lower() in ['wa', 'ha', 've', 're', 'll', 'd']:
                continue
            
            if token.lower() in ['has', 'was', 'have', 'had']:
                continue
            
            if token in custom_stopwords:
                continue
            
            if not re.search(r'[a-zA-Z]', token):
                continue
            
            filtered_tokens.append(token)
        
        return ' '.join(filtered_tokens)
    
    def preprocess_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess entire DataFrame with advanced techniques."""
        print("Starting advanced preprocessing...")
        
        custom_stopwords = self.create_custom_stopwords(df)
        print(f"Created custom stopwords: {len(custom_stopwords)} terms")
        
        df = df.dropna(subset=['review_text'])
        df['review_text'] = df['review_text'].fillna('')
        
        if self.handle_class_imbalance:
            print("Applying sentiment balancing...")
            df['balanced_text'] = df.apply(
                lambda row: self.apply_sentiment_balancing(
                    row['review_text'], row['rating'], row.get('gym', None)
                ), 
                axis=1
            )
            text_column = 'balanced_text'
        else:
            text_column = 'review_text'
        
        print("Preprocessing text...")
        df['clean_text'] = df[text_column].apply(
            lambda x: self.preprocess_text(x, custom_stopwords)
        )
        
        print("Extracting domain features...")
        feature_dicts = df[text_column].apply(self.extract_domain_features)
        feature_df = pd.DataFrame(feature_dicts.tolist())
        
        for col in feature_df.columns:
            df[f'feature_{col}'] = feature_df[col]
        
        print("Calculating sentiment scores...")
        df['sentiment_score'] = df[text_column].apply(self.get_sentiment_score)
        
        df['text_length'] = df[text_column].str.len()
        df['word_count'] = df[text_column].str.split().str.len()
        df['clean_word_count'] = df['clean_text'].str.split().str.len()
        
        initial_count = len(df)
        df = df[df['clean_word_count'] >= 3]
        filtered_count = len(df)
        print(f"Filtered out {initial_count - filtered_count} very short reviews")
        
        if self.handle_class_imbalance:
            class_weights = self.balance_class_weights(df)
            print(f"Class weights calculated: {class_weights}")
            df.attrs['class_weights'] = class_weights
        
        print(f"Average tokens per review: {df['clean_word_count'].mean():.2f}")
        print(f"Average sentiment score: {df['sentiment_score'].mean():.3f}")
        
        return df