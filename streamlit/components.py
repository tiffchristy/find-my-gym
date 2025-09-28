"""
UI components for GymFinder app.
"""
import streamlit as st
from config import PRICE_OPTIONS, FACILITIES_CHECKBOX_OPTIONS, PERSONAL_TRAINING_OPTIONS, SORT_OPTIONS


def create_sidebar_filters():
    """Create sidebar filters for gym search."""
    st.sidebar.header("🔍 Search Filters")
    
    # Price filter
    price = st.sidebar.selectbox("💰 Price Range", PRICE_OPTIONS)
    
    # Facilities filter - using checkboxes for multiple selection
    st.sidebar.write("🏊 Facilities")
    facilities = st.sidebar.multiselect(
        "Select facilities:",
        options=FACILITIES_CHECKBOX_OPTIONS,
        default=[],
        help="Select one or more facilities you're looking for"
    )
    
    # Personal training filter
    personal_training = st.sidebar.selectbox("💪 Personal Training", PERSONAL_TRAINING_OPTIONS)
    
    return {
        "price": price,
        "facilities": facilities,
        "personal_training": personal_training
    }


def create_embedded_filters():
    """Create embedded filters within the main content area for AI Gym Predictor tab."""
    st.markdown("### 🔍 Filter Context (Optional)")
    
    # Create columns for filters
    col1, col2, col3 = st.columns(3)
    
    with col1:
        price = st.selectbox("💰 Price Range", PRICE_OPTIONS, key="embedded_price")
    
    with col2:
        facilities = st.multiselect(
            "🏊 Facilities",
            options=FACILITIES_CHECKBOX_OPTIONS,
            default=[],
            key="embedded_facilities",
            help="Select one or more facilities you're looking for"
        )
    
    with col3:
        personal_training = st.selectbox("💪 Personal Training", PERSONAL_TRAINING_OPTIONS, key="embedded_personal_training")
    
    return {
        "price": price,
        "facilities": facilities,
        "personal_training": personal_training
    }


def display_gym_card(gym):
    """Display a gym card with details and action buttons."""
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader(f"🏋️ {gym['name']}")
        st.write(f"📍 {gym['location']} • {gym['distance']} miles away")
        st.write(f"⭐ {gym['rating']}/5.0 • {gym['type']}")
        st.write(f"💰 ${gym['price']}/month")
    
    with col2:
        st.write("**Amenities:**")
        for amenity in gym['amenities']:
            st.write(f"• {amenity}")


def create_sort_selector():
    """Create a sort selector dropdown."""
    return st.selectbox("Sort by:", SORT_OPTIONS)


def create_filter_context_string(filters):
    """Convert filter values into a templated string for AI context."""
    if not filters:
        return ""
    
    context_parts = []
    
    if filters.get('price') and filters['price'] != 'All':
        context_parts.append(f"Price Range: {filters['price']}")
    
    if filters.get('facilities') and len(filters['facilities']) > 0:
        facilities_str = ', '.join(filters['facilities'])
        context_parts.append(f"Facilities: {facilities_str}")
    
    if filters.get('personal_training') and filters['personal_training'] != 'All':
        context_parts.append(f"Personal Training: {filters['personal_training']}")
    
    if context_parts:
        return f"User preferences: {', '.join(context_parts)}. "
    else:
        return ""


def display_prediction_results(prediction, probabilities, gym_top_terms, prediction_key="show_wordcloud"):
    """Display AI prediction results."""
    st.markdown("### 🎯 Prediction Results")
    
    # Main prediction with better layout
    st.success(f"🎉 Recommended gym based on your input: **{prediction}**!")
    
    # Show probabilities if available
    if probabilities:
        st.markdown("### 📊 Prediction Confidence")
        
        # Sort probabilities by confidence
        sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
        
        # Show top 3 predictions
        st.markdown("#### 🏆 Top 3 Predictions:")
        for i, (gym, prob) in enumerate(sorted_probs[:3], 1):
            confidence_pct = prob * 100
            st.write(f"{i}. **{gym}**: {confidence_pct:.1f}% confidence")
