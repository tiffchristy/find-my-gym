# FindMyGym

## Description

FindMyGym is a gym recommendation system that analyzes Google reviews to help users find the perfect gym tailored to their needs. Users turn to Google reviews for authentic gym experiences, but thousands of scattered reviews make it overwhelming to choose the right one. FindMyGym systematically summarizes and analyzes these reviews to recommend the best gyms based on user preferences and review sentiment.

The system uses advanced machine learning techniques including text preprocessing, sentiment analysis, and multiple ML models to provide accurate gym recommendations with detailed explanations of why each gym was recommended.

## Key Features

- **Advanced Text Preprocessing**: Sophisticated text cleaning with sentiment preservation
- **Enhanced Feature Engineering**: 20+ engineered features including sentiment scores, readability metrics, and gym-specific characteristics
- **Multiple ML Models**: Random Forest, Linear SVC, Logistic Regression, LightGBM, and KNN
- **Comprehensive Analysis**: Feature importance analysis and model performance evaluation

## Dataset Overview

The system analyzes gym reviews from 15 different gyms across Singapore:

- **Total Reviews**: 3,306 reviews
- **Gym Categories**: REVOLT, Fitness First locations, Anytime Fitness locations, Barry's, Core Collective, MSFIT, GoFit X, BFT, The Forge, SPHERE
- **Average Review Length**: 246 characters
- **Average Word Count**: 42.7 words per review
- **Data Quality**: Filtered out 164 very short reviews (< 10 words)

### Class Distribution
- **REVOLT**: 887 reviews (26.8%)
- **Fitness First - Tampines**: 582 reviews (17.6%)
- **Fitness First - Market Street**: 296 reviews (9.0%)
- **Anytime Fitness Upper Serangoon**: 231 reviews (7.0%)
- **Fitness First - Alexandra**: 207 reviews (6.3%)
- And 10 more gyms with varying review counts

## Data Dictionary

The following table details the data features and their descriptions:

| Column Name | Description | Data Type | Range/Values |
|-------------|-------------|-----------|--------------|
| **Original Features** |
| `gym` | Name of the gym being reviewed | String | 15 unique gym names |
| `review_text` | Original review text from Google Reviews | String | 1-2000 characters |
| `rating` | Star rating given by the reviewer | Float | 1.0 - 5.0 |
| `business_address` | Physical address of the gym | String | Singapore addresses |
| `location_lat` | Latitude coordinate of gym location | Float | 1.2 - 1.5 |
| `location_lng` | Longitude coordinate of gym location | Float | 103.6 - 104.0 |
| `review_date` | Date when review was posted | DateTime | 2023-2025 |
| **Preprocessed Features** |
| `balanced_text` | Text after sentiment balancing | String | Cleaned review text |
| `clean_text` | Final preprocessed text for ML | String | Tokenized, cleaned text |
| **Feature Engineering - Content Analysis** |
| `feature_equipment_count` | Count of equipment-related mentions | Float | 0-20 |
| `feature_activity_count` | Count of activity/class mentions | Float | 0-15 |
| `feature_staff_count` | Count of staff-related mentions | Float | 0-10 |
| `feature_sentiment_count` | Count of sentiment words | Float | 0-25 |
| `feature_intensity_count` | Count of intensity words (very, extremely) | Float | 0-8 |
| `feature_positive_count` | Count of positive sentiment words | Float | 0-20 |
| `feature_hashtag_count` | Count of hashtags in review | Float | 0-5 |
| `feature_exclamation_count` | Count of exclamation marks | Float | 0-10 |
| `feature_question_count` | Count of question marks | Float | 0-5 |
| **Text Metrics** |
| `sentiment_score` | Overall sentiment polarity (-1 to 1) | Float | -1.0 to 1.0 |
| `text_length` | Character count of review | Integer | 10-2000 |
| `word_count` | Total word count | Integer | 1-400 |
| `clean_word_count` | Word count after cleaning | Integer | 1-200 |
| `readability_score` | Text readability score | Float | 0-100 |
| `is_readable` | Boolean for readability threshold | Boolean | 0 or 1 |
| `avg_sentence_length` | Average words per sentence | Float | 1-50 |
| `vocabulary_diversity` | Unique words / total words ratio | Float | 0-1 |
| **Emotion Analysis** |
| `positive_emotion` | Positive emotion score | Float | 0-1 |
| `negative_emotion` | Negative emotion score | Float | 0-1 |
| `neutral_emotion` | Neutral emotion score | Float | 0-1 |
| `compound_emotion` | Compound emotion score | Float | -1 to 1 |
| **Gym-Specific Features** |
| `gym_avg_sentiment` | Average sentiment for this gym | Float | -1.0 to 1.0 |
| `gym_sentiment_std` | Standard deviation of gym sentiment | Float | 0-1.0 |
| `sentiment_vs_gym_avg` | Individual sentiment vs gym average | Float | -2.0 to 2.0 |

## Model Performance

The system achieved excellent performance across multiple machine learning models:

| Model | Train Accuracy | Test Accuracy | Test Precision | Test Recall | Test F1 | Runtime |
|-------|---------------|---------------|----------------|-------------|---------|---------|
| **LightGBM** | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 2.72s |
| LinearSVC | 0.999 | 0.979 | 0.976 | 0.940 | 0.952 | 1.98s |
| LogisticRegression | 0.968 | 0.887 | 0.874 | 0.768 | 0.800 | 38.12s |
| RandomForest | 0.877 | 0.745 | 0.704 | 0.466 | 0.498 | 0.55s |
| KNN | 1.000 | 0.653 | 0.614 | 0.375 | 0.403 | 0.76s |

**Best Model:** LightGBM with 100% test accuracy

## Conclusion

Choosing the right gym can be overwhelming due to scattered reviews and inconsistent ratings. FindMyGym addresses this by systematically analyzing Google reviews, uncovering the true sentiment behind user experiences, and highlighting unique features of each gym. Beyond simply presenting ratings, it provides personalized recommendations based on individual preferences and goals, ensuring users find gyms that truly fit their needs. By streamlining this process, FindMyGym not only saves users hours of manual research but also empowers them to make confident, informed decisions, leading to a more positive and effective fitness journey.