"""
Visualization functions for GymFinder app.
"""
import pandas as pd
import plotly.express as px
from wordcloud import WordCloud
import matplotlib.pyplot as plt


def generate_wordcloud(gym_name, gym_terms):
    """Generate a word cloud for a specific gym using its top terms."""
    if not gym_terms:
        return None
    
    # Handle different data formats
    if isinstance(gym_terms, list):
        if len(gym_terms) > 0 and isinstance(gym_terms[0], dict):
            # Format: [{'term': 'word', 'score': value}]
            word_freq = {term['term']: term['score'] for term in gym_terms}
        else:
            # Format: ['word1', 'word2', 'word3'] - simple list of terms
            # Create equal weights for all terms
            word_freq = {term: 1.0 for term in gym_terms}
    else:
        return None
    
    # Generate word cloud
    wordcloud = WordCloud(
        width=200,
        height=100,
        background_color='white',
        colormap='viridis',
        max_words=50,
        relative_scaling=0.5,
        random_state=42
    ).generate_from_frequencies(word_freq)
    
    # Create matplotlib figure
    fig, ax = plt.subplots(figsize=(2.5, 1.25))
    ax.imshow(wordcloud, interpolation='bilinear')
    ax.axis('off')
    
    return fig






def create_prediction_confidence_chart(probabilities):
    """Create a bar chart showing prediction confidence."""
    # Sort probabilities by confidence
    sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
    
    # Create a bar chart of probabilities
    prob_df = pd.DataFrame(sorted_probs, columns=['Gym', 'Confidence'])
    fig = px.bar(
        prob_df.head(5), 
        x='Gym', 
        y='Confidence', 
        title="Prediction Confidence by Gym",
        labels={'Confidence': 'Confidence Score', 'Gym': 'Gym Name'}
    )
    fig.update_layout(xaxis_tickangle=-45)
    return fig


def create_sentiment_distribution_chart(review_sentiment_scores):
    """Create a histogram showing the distribution of sentiment scores from reviews."""
    if not review_sentiment_scores or len(review_sentiment_scores) == 0:
        return None
    
    # Create histogram
    fig = px.histogram(
        x=review_sentiment_scores,
        nbins=20,
        title=" ",
        labels={'x': 'Sentiment Score', 'y': 'Number of Reviews'},
        color_discrete_sequence=['#2196f3']
    )
    
    # Add vertical line at 0 for reference
    fig.add_vline(x=0, line_dash="dash", line_color="gray", opacity=0.7, 
                  annotation_text="Neutral", annotation_position="top")
    
    # Add vertical line at mean
    mean_score = sum(review_sentiment_scores) / len(review_sentiment_scores)
    fig.add_vline(x=mean_score, line_dash="dot", line_color="red", opacity=0.8,
                  annotation_text=f"Mean: {mean_score:.3f}", annotation_position="top")
    
    # Update layout for better appearance
    fig.update_layout(
        height=400,
        xaxis_title="Sentiment Score (-1 to 1)",
        yaxis_title="Number of Reviews",
        title_x=0.5,
        showlegend=False,
        font=dict(size=14),  # Increase base font size
        xaxis=dict(title_font=dict(size=16)),  # Larger x-axis title
        yaxis=dict(title_font=dict(size=16)),  # Larger y-axis title
        title_font=dict(size=18)  # Larger chart title
    )
    
    # Add hover template
    fig.update_traces(
        hovertemplate="<b>Sentiment Range:</b> %{x}<br>" +
                     "<b>Number of Reviews:</b> %{y}<br>" +
                     "<extra></extra>"
    )
    
    return fig
