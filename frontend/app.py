# frontend/app.py
import sys
import os
# Add the project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
from PIL import Image
import streamlit as st
import pandas as pd
import json
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
# Import after adding to path
from utils.logger import setup_logger

logger = setup_logger("streamlit_app")

# Emotion mapping dictionary - maps emotion codes/numbers to readable names
EMOTION_MAP = {
    "1": "Joy", "2": "Sadness", "3": "Anger", "4": "Fear",
    "5": "Surprise", "6": "Disgust", "7": "Trust", "8": "Anticipation",
    "9": "Love", "10": "Anxiety", "11": "Hope", "12": "Curiosity",
    "13": "Pride", "14": "Shame", "15": "Guilt", "16": "Envy",
    "17": "Gratitude", "18": "Sympathy", "19": "Excitement", "20": "Boredom",
    "21": "Confusion", "22": "Frustration", "23": "Contentment", "24": "Admiration",
    "25": "Awe", "26": "Relief", "27": "Disappointment",
    # Add variations
    "emotion 1": "Joy", "emotion 2": "Sadness", "emotion 3": "Anger",
    "emotion 4": "Fear", "emotion 5": "Surprise", "emotion 6": "Disgust",
    "emotion 7": "Trust", "emotion 8": "Anticipation", "emotion 9": "Love",
    "emotion 10": "Anxiety", "emotion 11": "Hope", "emotion 12": "Curiosity",
    "emotion 13": "Pride", "emotion 14": "Shame", "emotion 15": "Guilt",
    "emotion 16": "Envy", "emotion 17": "Gratitude", "emotion 18": "Sympathy",
    "emotion 19": "Excitement", "emotion 20": "Boredom", "emotion 21": "Confusion",
    "emotion 22": "Frustration", "emotion 23": "Contentment", "emotion 24": "Admiration",
    "emotion 25": "Awe", "emotion 26": "Relief", "emotion 27": "Disappointment"
}

# Emotion color mapping for visual consistency
EMOTION_COLORS = {
    "Joy": "#FFD700", "Sadness": "#4682B4", "Anger": "#DC143C", "Fear": "#8B008B",
    "Surprise": "#FF69B4", "Disgust": "#556B2F", "Trust": "#87CEEB", "Anticipation": "#FFA500",
    "Love": "#FF1493", "Anxiety": "#708090", "Hope": "#98FB98", "Curiosity": "#DDA0DD",
    "Pride": "#9370DB", "Shame": "#A9A9A9", "Guilt": "#696969", "Envy": "#32CD32",
    "Gratitude": "#F0E68C", "Sympathy": "#FFB6C1", "Excitement": "#FF4500", "Boredom": "#D3D3D3",
    "Confusion": "#BC8F8F", "Frustration": "#B22222", "Contentment": "#90EE90", "Admiration": "#FFD700",
    "Awe": "#6A5ACD", "Relief": "#7FFFD4", "Disappointment": "#778899"
}

def normalize_emotion(emotion_value):
    """Convert emotion codes/numbers to readable emotion names"""
    if pd.isna(emotion_value):
        return "Unknown"
    
    emotion_str = str(emotion_value).strip().lower()
    
    # Direct lookup in mapping
    if emotion_str in EMOTION_MAP:
        return EMOTION_MAP[emotion_str]
    
    # Try to extract number from various formats
    import re
    match = re.search(r'\d+', emotion_str)
    if match:
        num = match.group()
        if num in EMOTION_MAP:
            return EMOTION_MAP[num]
    
    # If already a proper emotion name, capitalize it
    if emotion_str.capitalize() in EMOTION_COLORS:
        return emotion_str.capitalize()
    
    # Return as-is if no mapping found (capitalize first letter)
    return emotion_str.capitalize() if emotion_str else "Unknown"

# Page configuration
st.set_page_config(
    page_title="News Emotion Art Gallery",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(120deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .emotion-badge {
        display: inline-block;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        margin: 0.2rem;
    }
    .gallery-card {
        border: 1px solid #e0e0e0;
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 1rem;
        transition: transform 0.2s, box-shadow 0.2s;
        background: white;
    }
    .gallery-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 20px rgba(0,0,0,0.1);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 1.1rem;
        font-weight: 600;
    }
    </style>
""", unsafe_allow_html=True)

# Load data
DATA_PATH = os.path.join(project_root, "data/generated_metadata.json")
if os.path.exists(DATA_PATH):
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    df = pd.DataFrame(data)
    # Normalize all emotion values
    df["emotion_name"] = df["dominant_emotion"].apply(normalize_emotion)
else:
    df = pd.DataFrame(columns=["index", "title", "dominant_emotion", "visual_params", "art_path", "emotion_name"])

# Header
st.markdown('<h1 class="main-header">🎨 News Emotion Art Gallery</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Transform news emotions into abstract visual art</p>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://via.placeholder.com/300x100/667eea/ffffff?text=Emotion+Art", use_container_width=True)
    
    st.markdown("### 🎯 Filters & Controls")
    
    # Emotion filter
    emotion_options = ["All Emotions"] + sorted(df["emotion_name"].unique().tolist() if not df.empty else [])
    emotion_filter = st.selectbox(
        "🎭 Filter by Emotion",
        options=emotion_options,
        index=0
    )
    
    # View mode
    view_mode = st.radio(
        "📊 View Mode",
        options=["Gallery", "Grid", "List"],
        horizontal=True
    )
    
    # Sort options
    sort_by = st.selectbox(
        "🔄 Sort By",
        options=["Most Recent", "Oldest First", "Emotion A-Z", "Emotion Z-A"]
    )
    
    st.markdown("---")
    
    # Statistics
    if not df.empty:
        st.markdown("### 📈 Quick Stats")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Artworks", len(df))
        with col2:
            st.metric("Emotions", df["emotion_name"].nunique())
        
        # Most common emotion
        most_common = df["emotion_name"].mode()[0] if not df.empty else "N/A"
        emotion_color = EMOTION_COLORS.get(most_common, "#667eea")
        st.markdown(f"""
            <div style='background-color: {emotion_color}; padding: 10px; border-radius: 5px; text-align: center;'>
                <strong>🏆 Most Common: {most_common}</strong>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.markdown("""
    This app visualizes emotions detected in news articles as abstract art pieces.
    
    **Features:**
    - 🎨 AI-generated abstract art
    - 🎭 Emotion detection from text
    - 📊 Interactive visualizations
    - 🔍 Advanced filtering
    """)

# Filter data
if emotion_filter != "All Emotions":
    df_display = df[df["emotion_name"] == emotion_filter]
else:
    df_display = df.copy()

# Sort data
if sort_by == "Most Recent":
    df_display = df_display.sort_values("index", ascending=False)
elif sort_by == "Oldest First":
    df_display = df_display.sort_values("index", ascending=True)
elif sort_by == "Emotion A-Z":
    df_display = df_display.sort_values("emotion_name", ascending=True)
else:  # Emotion Z-A
    df_display = df_display.sort_values("emotion_name", ascending=False)

# Main content
if df.empty:
    st.warning("⚠️ No artworks found. Please run the pipeline first (main.py) to generate data.")
else:
    # Create tabs
    tab1, tab2 = st.tabs(["🖼️ Gallery", "🔍 Explore"])
    
    with tab1:
        st.markdown(f"### Showing {len(df_display)} of {len(df)} artworks")
        
        if view_mode == "Gallery":
            # Single column gallery view
            for idx, row in df_display.iterrows():
                with st.container():
                    col1, col2 = st.columns([1, 2])
                    
                    with col1:
                        art_path = row.get("art_path")
                        if art_path and not os.path.isabs(art_path):
                            art_path = os.path.join(project_root, art_path)
                        
                        if art_path and os.path.exists(art_path):
                            st.image(Image.open(art_path), use_container_width=True)
                        else:
                            st.error("Image not found")
                    
                    with col2:
                        st.markdown(f"### {row.get('title', 'Untitled')}")
                        
                        # Emotion badge with color
                        emotion = row.get('emotion_name', 'Unknown')
                        emotion_color = EMOTION_COLORS.get(emotion, "#667eea")
                        st.markdown(f"""
                            <span class="emotion-badge" style="background-color: {emotion_color}; color: white;">
                                🎭 {emotion}
                            </span>
                        """, unsafe_allow_html=True)
                        
                        st.markdown(f"**Index:** {row.get('index', 'N/A')}")
                        
                        # Visual parameters expander
                        with st.expander("🎨 View Visual Parameters"):
                            st.json(row.get("visual_params", {}))
                    
                    st.markdown("---")
        
        elif view_mode == "Grid":
            # Grid view with 3 columns
            cols = st.columns(3)
            for idx, row in enumerate(df_display.iterrows()):
                row = row[1]
                with cols[idx % 3]:
                    art_path = row.get("art_path")
                    if art_path and not os.path.isabs(art_path):
                        art_path = os.path.join(project_root, art_path)
                    
                    if art_path and os.path.exists(art_path):
                        st.image(Image.open(art_path), use_container_width=True)
                        emotion = row.get('emotion_name', 'Unknown')
                        st.markdown(f"**{row.get('title', 'Untitled')[:30]}...**")
                        
                        emotion_color = EMOTION_COLORS.get(emotion, "#667eea")
                        st.markdown(f"""
                            <span style="background-color: {emotion_color}; color: white; padding: 3px 8px; border-radius: 10px; font-size: 0.8rem;">
                                🎭 {emotion}
                            </span>
                        """, unsafe_allow_html=True)
                    else:
                        st.error("Image not found")
        
        else:  # List view
            for idx, row in df_display.iterrows():
                emotion = row.get('emotion_name', 'Unknown')
                with st.expander(f"#{row.get('index')} - {row.get('title', 'Untitled')} (🎭 {emotion})"):
                    col1, col2 = st.columns([1, 2])
                    with col1:
                        art_path = row.get("art_path")
                        if art_path and not os.path.isabs(art_path):
                            art_path = os.path.join(project_root, art_path)
                        
                        if art_path and os.path.exists(art_path):
                            st.image(Image.open(art_path), use_container_width=True)
                    with col2:
                        st.json(row.get("visual_params", {}))
    
    with tab2:
        st.markdown("### 🔍 Explore Individual Artworks")
        
        # Search functionality
        search_term = st.text_input("🔎 Search by title or index", "")
        
        if search_term:
            search_results = df[
                df["title"].str.contains(search_term, case=False, na=False) |
                df["index"].astype(str).str.contains(search_term, na=False)
            ]
        else:
            search_results = df
        
        # Select artwork
        if not search_results.empty:
            selected_index = st.selectbox(
                "Select an artwork to explore",
                options=search_results["index"].tolist(),
                format_func=lambda x: f"#{x} - {search_results[search_results['index']==x]['title'].iloc[0][:50]}"
            )
            
            if selected_index is not None:
                artwork = search_results[search_results["index"] == selected_index].iloc[0]
                
                col1, col2 = st.columns([1, 1])
                
                with col1:
                    st.markdown(f"### {artwork['title']}")
                    
                    art_path = artwork.get("art_path")
                    if art_path and not os.path.isabs(art_path):
                        art_path = os.path.join(project_root, art_path)
                    
                    if art_path and os.path.exists(art_path):
                        st.image(Image.open(art_path), use_container_width=True)
                        
                        # Download button
                        with open(art_path, "rb") as file:
                            st.download_button(
                                label="⬇️ Download Artwork",
                                data=file,
                                file_name=f"artwork_{selected_index}.png",
                                mime="image/png"
                            )
                    else:
                        st.error("Image not found")
                
                with col2:
                    st.markdown("### 📋 Details")
                    
                    emotion = artwork['emotion_name']
                    emotion_color = EMOTION_COLORS.get(emotion, "#667eea")
                    
                    st.markdown(f"""
                    - **Index:** {artwork['index']}
                    - **Emotion:** <span style="background-color: {emotion_color}; color: white; padding: 3px 10px; border-radius: 10px;">{emotion}</span>
                    """, unsafe_allow_html=True)
                    
                    st.markdown("### 🎨 Visual Parameters")
                    visual_params = artwork.get("visual_params", {})
                    
                    if isinstance(visual_params, dict):
                        for key, value in visual_params.items():
                            st.markdown(f"**{key.replace('_', ' ').title()}:** `{value}`")
                    else:
                        st.json(visual_params)
                    
                    # Related artworks with same emotion
                    st.markdown("### 🔗 Related Artworks")
                    related = df[
                        (df["emotion_name"] == emotion) &
                        (df["index"] != selected_index)
                    ].head(3)
                    
                    if not related.empty:
                        for _, rel_row in related.iterrows():
                            rel_path = rel_row.get("art_path")
                            if rel_path and not os.path.isabs(rel_path):
                                rel_path = os.path.join(project_root, rel_path)
                            
                            if rel_path and os.path.exists(rel_path):
                                st.image(Image.open(rel_path), caption=f"#{rel_row['index']}", use_container_width=True)
                    else:
                        st.info("No related artworks found")
        else:
            st.info("No artworks match your search")

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #666; padding: 2rem;'>
        Made with ❤️ using Streamlit | News → Emotion → Art Pipeline
    </div>
""", unsafe_allow_html=True)