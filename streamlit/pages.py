"""
Page modules for different tabs in GymFinder app.
"""
import streamlit as st
import pandas as pd
from data import sort_gyms, load_gym_top_terms
from models import load_model, predict_gym
from visualizations import (
    generate_wordcloud, 
    create_prediction_confidence_chart,
    create_sentiment_distribution_chart
)
from components import (
    display_gym_card, 
    create_sort_selector, 
    display_prediction_results,
    create_filter_context_string,
    create_embedded_filters
)


def render_find_gyms_page(filtered_gyms):
    """Render the Find Gyms tab."""
    
    if len(filtered_gyms) > 0:
        # Sort options
        sort_option = create_sort_selector()
        sorted_gyms = sort_gyms(filtered_gyms, sort_option)
        
        # Display gyms
        for idx, gym in sorted_gyms.iterrows():
            st.markdown("---")
            display_gym_card(gym)
            
    else:
        st.warning("No gyms found matching your criteria. Try adjusting your filters!")


def render_ai_predictor_page():
    """Render the AI Gym Predictor tab."""
    
    # Create embedded filters within the tab
    filters = create_embedded_filters()
    
    # Show current filter context if available
    filter_context = create_filter_context_string(filters)
    st.info("💡 **Tip:** Use the filters above to provide context for better predictions!")
    
    st.markdown("---")
    
    # Load model
    with st.spinner("Loading AI model..."):
        model_data = load_model()
    
    if model_data is None:
        st.error("❌ Could not load the AI model. Please check if the model file exists.")
        return
    
    # User input
    st.markdown("### 📝 Enter Your Gym Preferences")
    review_text = st.text_area(
        "Write your gym preferences here:",
        placeholder="e.g., 'Great gym with excellent equipment and friendly staff! The personal trainers are amazing and very professional.'",
        height=150
    )
    
    # Prediction button
    if st.button("🔮 Find Gym", type="primary", disabled=not review_text.strip()):
        if review_text.strip():
            with st.spinner("Analyzing your review..."):
                # Create enhanced review text with filter context
                enhanced_review = review_text
                if filters:
                    filter_context = create_filter_context_string(filters)
                    if filter_context:
                        enhanced_review = f"{filter_context}{review_text}"
                
                prediction, probabilities = predict_gym(enhanced_review, model_data)
            
            if prediction is not None:
                # Store prediction in session state
                st.session_state.current_prediction = prediction
                st.session_state.current_probabilities = probabilities
            else:
                st.error("❌ Could not process your review. Please try again with different text.")
        else:
            st.warning("⚠️ Please enter some text before predicting.")
    
    # Display prediction results if available
    if 'current_prediction' in st.session_state:
        prediction = st.session_state.current_prediction
        probabilities = st.session_state.current_probabilities
        
        # Load gym top terms data
        gym_top_terms = load_gym_top_terms()
        
        # Display prediction results
        display_prediction_results(prediction, probabilities, gym_top_terms)

        # Show confidence chart if probabilities available
        if probabilities:
            confidence_chart = create_prediction_confidence_chart(probabilities)
            st.plotly_chart(confidence_chart, use_container_width=True)
        
        # Display word cloud by default
        if prediction in gym_top_terms:
            gym_terms = gym_top_terms[prediction]['top_terms']
            avg_sentiment = gym_top_terms[prediction]['avg_sentiment']
            min_sentiment = gym_top_terms[prediction]['min_sentiment']
            max_sentiment = gym_top_terms[prediction]['max_sentiment']
            wordcloud_fig = generate_wordcloud(prediction, gym_terms)
            
            if wordcloud_fig:
                st.markdown("---")
                
                # Show sentiment metrics - full width
                st.markdown("#### 📊 Sentiment Analysis")
                st.markdown("*Sentiment scores range from -1 to 1, where negative values indicate negative sentiment and positive values indicate positive sentiment.*")
                
                # Average sentiment card - full width
                st.markdown(f"""
                <div style="padding: 1rem; background-color: #e3f2fd; border-radius: 10px; border-left: 4px solid #2196f3; margin-bottom: 0.5rem;">
                    <h3 style="margin: 0; color: #1976d2;">Average Sentiment</h3>
                    <h1 style="margin: 0.3rem 0; color: #1976d2; font-size: 2.2rem;">{avg_sentiment:.3f}</h1>
                </div>
                """, unsafe_allow_html=True)
                
                # Min and Max sentiment cards - side by side below (smaller)
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown(f"""
                    <div style="padding: 0.7rem; background-color: #ffebee; border-radius: 8px; border-left: 3px solid #f44336;">
                        <h5 style="margin: 0; color: #d32f2f; font-size: 0.9rem;">Min Sentiment</h5>
                        <h3 style="margin: 0.2rem 0; color: #d32f2f; font-size: 1.5rem;">{min_sentiment:.3f}</h3>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown(f"""
                    <div style="padding: 0.7rem; background-color: #e8f5e8; border-radius: 8px; border-left: 3px solid #4caf50;">
                        <h5 style="margin: 0; color: #388e3c; font-size: 0.9rem;">Max Sentiment</h5>
                        <h3 style="margin: 0.2rem 0; color: #388e3c; font-size: 1.5rem;">{max_sentiment:.3f}</h3>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Add sentiment distribution chart
                review_sentiment_scores = gym_top_terms[prediction].get('review_sentiment_scores', [])
                if review_sentiment_scores:
                    st.markdown("---")
                    st.markdown("#### 📈 Sentiment Distribution")
                    distribution_chart = create_sentiment_distribution_chart(review_sentiment_scores)
                    if distribution_chart:
                        st.plotly_chart(distribution_chart, use_container_width=True)
                    else:
                        st.warning("Could not generate sentiment distribution chart.")
                else:
                    st.warning("No review sentiment scores available for distribution analysis.")
                
                st.markdown("---")
                
                # Create side-by-side layout for word cloud and top terms
                col1, col2 = st.columns([1, 1])
                
                with col1:
                    st.markdown("#### 📊 Word Cloud")
                    st.pyplot(wordcloud_fig)
                
                with col2:
                    # Show top terms in a table
                    st.markdown("#### 📈 Top Terms by Score")
                    terms_df = pd.DataFrame(gym_terms)
                    terms_df = terms_df.rename(columns={'term': 'Term', 'score': 'Score'})
                    terms_df['Score'] = terms_df['Score'].round(3)
                    st.dataframe(terms_df, use_container_width=True)
            else:
                st.error("Could not generate word cloud for this gym.")
        else:
            st.warning(f"⚠️ Word cloud data not available for {prediction}")
            st.info("Available gyms with word cloud data:")
            available_gyms = list(gym_top_terms.keys())
            st.write(", ".join(available_gyms))


