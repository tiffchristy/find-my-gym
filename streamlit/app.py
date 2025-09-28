"""
GymFinder - A Streamlit app for finding and analyzing gyms.
"""
import streamlit as st

# Import configuration
from config import APP_TITLE, APP_ICON, APP_LAYOUT, SIDEBAR_STATE, CUSTOM_CSS

# Import data functions
from data import load_gym_data

# Import page modules
from pages import (
    render_find_gyms_page,
    render_ai_predictor_page
)


def main():
    """Main application function."""
    # Page configuration
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon=APP_ICON,
        layout=APP_LAYOUT,
        initial_sidebar_state=SIDEBAR_STATE
    )
    
    # Apply custom CSS
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    
    # Load data
    gyms_df = load_gym_data()
    
    # Header Section
    st.markdown('<h1 class="main-header">🏋️ FindMyGym</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Discover the perfect gym for your fitness journey</p>', unsafe_allow_html=True)
    
    # Main content area with tabs
    tab1, tab2 = st.tabs(["🤖 Find Me a Gym!", "🏋️ Gym List"])
    
    with tab1:
        # For AI Gym Predictor tab, filters are embedded within the tab
        render_ai_predictor_page()
    
    with tab2:
        # For Find Gyms tab, show all gyms without filtering
        render_find_gyms_page(gyms_df)


if __name__ == "__main__":
    main()