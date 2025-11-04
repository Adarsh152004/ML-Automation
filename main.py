# File: main.py
import streamlit as st
import pandas as pd
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt
import os
from io import BytesIO
import numpy as np

# Ensure models folder exists
os.makedirs('models', exist_ok=True)

# Enhanced page configuration
st.set_page_config(
    page_title="🧠 ML Auto App", 
    layout="wide",
    page_icon="🤖",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 5px;
        padding: 10px;
        margin: 10px 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 5px;
        padding: 10px;
        margin: 10px 0;
    }
    .error-box {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        border-radius: 5px;
        padding: 10px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'page' not in st.session_state:
    st.session_state.page = "Upload & Setup"

# Navigation function
def update_page(new_page):
    st.session_state.page = new_page
    st.rerun()

# Enhanced Sidebar Navigation
with st.sidebar:
    st.markdown('<div class="main-header">🧠 ML Auto App</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("### 🧭 Navigation")
    
    # Step indicators with icons
    pages = {
        "Upload & Setup": "📤",
        "Preprocess & Train": "🔧", 
        "Visualize Results": "📊",
        "Predict & Export": "🎯"
    }
    
    page = st.radio(
        "Choose Step:",
        list(pages.keys()),
        index=list(pages.keys()).index(st.session_state.page),
        format_func=lambda x: f"{pages[x]} {x}"
    )
    
    # Update page only if changed
    if page != st.session_state.page:
        update_page(page)
    
    # Progress indicator
    st.markdown("---")
    steps = list(pages.keys())
    current_step = steps.index(st.session_state.page) + 1
    st.markdown(f"**Step {current_step} of {len(steps)}**")
    st.progress(current_step / len(steps))
    
    # Quick stats if data is loaded
    if 'df' in st.session_state:
        st.markdown("---")
        st.markdown("### 📈 Current Stats")
        df = st.session_state['df']
        st.write(f"**Data:** {df.shape[0]} rows × {df.shape[1]} cols")
        if 'target' in st.session_state and st.session_state['target']:
            st.write(f"**Target:** {st.session_state['target']}")
        st.write(f"**Task:** {st.session_state.get('task', 'N/A').upper()}")

# Display current page
if st.session_state.page == "Upload & Setup":
    from pages.upload_setup import run_upload_setup
    run_upload_setup(update_page)
elif st.session_state.page == "Preprocess & Train":
    from pages.preprocess_train import run_preprocess_train
    run_preprocess_train(update_page)
elif st.session_state.page == "Visualize Results":
    from pages.visualize_results import run_visualize_results
    run_visualize_results(update_page)
elif st.session_state.page == "Predict & Export":
    from pages.predict_export import run_predict_export
    run_predict_export(update_page)

# Enhanced Footer
st.sidebar.markdown("---")
st.sidebar.markdown("### 📚 Quick Help")
st.sidebar.markdown("""
**💡 Tips:**
- Upload clean CSV/XLSX files
- Ensure proper column names  
- Check for missing values
- Select correct target column
- Validate datasets before prediction

**🔍 Supported Tasks:**
- Classification (Binary & Multi-class)
- Regression (Continuous values)
""")

st.sidebar.markdown("---")
st.sidebar.success("🧠 **ML Auto App** 0\n\nClassification & Regression Focused")