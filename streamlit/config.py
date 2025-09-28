"""
Configuration settings for GymFinder app.
"""
import os
import json

# App Configuration
APP_TITLE = "GymFinder - Find Your Perfect Gym"
APP_ICON = "🏋️"
APP_LAYOUT = "wide"
SIDEBAR_STATE = "expanded"

# File Paths
ARCHIVE_DIR = os.path.join(os.path.dirname(__file__), '')
MODEL_PATH = os.path.join(ARCHIVE_DIR, 'model.pkl')
GYM_TERMS_PATH = os.path.join(ARCHIVE_DIR, 'gym_top_terms.json')

def load_gyms_from_json():
    """Load gym data from gym_top_terms.json and transform to SAMPLE_GYMS format."""
    try:
        with open(GYM_TERMS_PATH, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        gyms = []
        gyms_data = data.get('gyms', [])
        
        if not gyms_data:
            return []
            
        for gym_data in gyms_data:
            # Extract gym name
            name = gym_data.get('name', 'Unknown Gym')
            avg_sentiment = gym_data.get('avg_sentiment', 0.0)
            min_sentiment = gym_data.get('min_sentiment', 0.0)
            max_sentiment = gym_data.get('max_sentiment', 0.0)
            
            # Generate sample amenities based on top terms
            top_terms = [term['term'] for term in gym_data.get('top_terms', [])]
            
            
            gym_info = {
                "name": name,
                "avg_sentiment": avg_sentiment,
                "min_sentiment": min_sentiment,
                "max_sentiment": max_sentiment,
                "top_terms": top_terms,
                "location": "<placeholder>",  # Keep for backward compatibility
                "type": "<placeholder>",    # Keep for backward compatibility
                "rating": 0.0,
                "price": 0,
                "distance": 0,
                "amenities": ["<placeholder>"]
            }
            gyms.append(gym_info)
        
        return gyms
    
    except (FileNotFoundError, json.JSONDecodeError, KeyError) as e:
        return []

# Sample Gym Data - Loaded from gym_top_terms.json
SAMPLE_GYMS = load_gyms_from_json()

# Filter Options
PRICE_OPTIONS = ["All", "Standard", "Medium", "Premium"]
FACILITIES_OPTIONS = ["All", "Pool", "Massage", "Sauna", "Weightlifting"]
FACILITIES_CHECKBOX_OPTIONS = ["Pool", "Massage", "Sauna", "Weightlifting", "Cardio Equipment", "Group Classes", "Locker Room", "Parking"]
PERSONAL_TRAINING_OPTIONS = ["All", "Yes", "No"]
SORT_OPTIONS = ["Name (A-Z)", "Name (Z-A)"]


# CSS Styles
CUSTOM_CSS = """
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        text-align: center;
        color: #666;
        margin-bottom: 3rem;
    }
    .feature-card {
        background-color: #f8f9fa;
        padding: 2rem;
        border-radius: 10px;
        margin: 1rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .stats-container {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 2rem 0;
    }
    
    /* Fix text truncation and improve layout */
    .stMarkdown {
        word-wrap: break-word;
        overflow-wrap: break-word;
    }
    
    /* Ensure buttons don't truncate text */
    .stButton > button {
        white-space: normal;
        word-wrap: break-word;
        height: auto;
        min-height: 2.5rem;
        padding: 0.5rem 1rem;
    }
    
    /* Improve column responsiveness */
    .stColumn {
        min-width: 0;
    }
    
    /* Better text area styling */
    .stTextArea > div > div > textarea {
        min-height: 120px;
    }
    
    /* Fix metric display */
    .stMetric {
        margin-bottom: 1rem;
    }
    
    /* Center-align tabs and make them equal width */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0;
        justify-content: center;
    }
    
    .stTabs [data-baseweb="tab"] {
        flex: 1;
        text-align: center;
        max-width: 50%;
    }
    
    .stTabs [data-baseweb="tab"] > div {
        justify-content: center;
        width: 100%;
    }
</style>
"""
