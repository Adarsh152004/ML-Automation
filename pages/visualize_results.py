# File: pages/visualize_results.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import seaborn as sns

def run_visualize_results(update_page):
    st.title("📊 Step 3: Visualize Results")
    st.markdown("---")
    
    if 'model' not in st.session_state:
        st.warning("⚠️ Please train models first!")
        if st.button("⬅️ Back to Train"):
            update_page("Preprocess & Train")
        st.stop()
    
    model = st.session_state['model']
    task = st.session_state['task']
    df = st.session_state['original_df']
    target = st.session_state.get('target')
    
    # Import plot_model
    try:
        if task == "classification":
            from pycaret.classification import plot_model
        elif task == "regression":
            from pycaret.regression import plot_model
        else:
            from pycaret.clustering import plot_model
    except Exception as e:
        st.error(f"❌ Import error: {str(e)}")
        st.stop()
    
    # Model Visualizations
    st.subheader("🎯 Model Performance Visualizations")
    
    # Define visualization options based on task
    viz_options = {
        "classification": {
            "auc": "AUC-ROC Curve",
            "confusion_matrix": "Confusion Matrix", 
            "class_report": "Classification Report",
            "pr": "Precision-Recall Curve",
            "feature": "Feature Importance",
            "learning": "Learning Curve"
        },
        "regression": {
            "residuals": "Residuals Plot",
            "error": "Prediction Error", 
            "feature": "Feature Importance",
            "learning": "Learning Curve",
            "cooks": "Cooks Distance"
        },
        "clustering": {
            "cluster": "Cluster PCA Plot",
            "tsne": "t-SNE Dimension Plot", 
            "elbow": "Elbow Plot",
            "silhouette": "Silhouette Plot",
            "distance": "Distance Plot"
        }
    }
    
    selected_viz_key = st.selectbox(
        "Choose Model Visualization",
        list(viz_options.get(task, {}).keys()),
        format_func=lambda x: viz_options[task][x],
        help="Select a visualization to understand model performance"
    )
    
    if st.button("📈 Generate Visualization", use_container_width=True):
        with st.spinner(f"Generating {viz_options[task][selected_viz_key]}..."):
            try:
                plot_model(model, plot=selected_viz_key, save=False, display_format='streamlit')
                st.pyplot(plt.gcf())
                plt.close()
            except Exception as e:
                st.error(f"❌ Visualization error: {str(e)}")
                st.info("💡 Try selecting a different visualization option")
    
    st.markdown("---")
    
    # EDA Section
    st.subheader("🔍 Exploratory Data Analysis")
    
    eda_options = ["Correlation Heatmap", "Feature Distributions", "Missing Values", "Pairplot", "Box Plots"]
    selected_eda = st.selectbox("Choose EDA Visualization", eda_options)
    
    try:
        if selected_eda == "Correlation Heatmap":
            numeric_df = df.select_dtypes(include=['number'])
            if not numeric_df.empty:
                fig, ax = plt.subplots(figsize=(12, 8))
                corr = numeric_df.corr()
                sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, 
                           fmt='.2f', square=True, ax=ax, cbar_kws={"shrink": 0.8})
                plt.title("Correlation Heatmap", fontsize=16, fontweight='bold')
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
            else:
                st.warning("No numeric columns for correlation heatmap.")
        
        elif selected_eda == "Feature Distributions":
            numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
            if numeric_cols:
                selected_col = st.selectbox("Select feature to visualize", numeric_cols)
                
                col1, col2 = st.columns(2)
                with col1:
                    fig1 = px.histogram(df, x=selected_col, title=f"Distribution of {selected_col}",
                                       nbins=30, marginal="box")
                    st.plotly_chart(fig1, use_container_width=True)
                
                with col2:
                    fig2 = px.box(df, y=selected_col, title=f"Box Plot of {selected_col}")
                    st.plotly_chart(fig2, use_container_width=True)
            else:
                st.warning("No numeric columns to visualize.")
        
        elif selected_eda == "Missing Values":
            missing_df = df.isnull().sum().to_frame("Missing Count")
            missing_df["Percentage"] = (missing_df["Missing Count"] / len(df) * 100).round(2)
            missing_df = missing_df[missing_df["Missing Count"] > 0].sort_values("Missing Count", ascending=False)
            
            if not missing_df.empty:
                st.dataframe(missing_df, use_container_width=True)
                
                fig = px.bar(missing_df, x=missing_df.index, y="Percentage",
                            title="Missing Values Percentage by Column")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.success("✅ No missing values in the dataset!")
        
        elif selected_eda == "Pairplot":
            numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
            if len(numeric_cols) >= 2:
                if len(df) > 1000:
                    st.warning("Dataset is large. Showing sample of 1000 rows.")
                    sample_df = df[numeric_cols].sample(1000)
                else:
                    sample_df = df[numeric_cols]
                
                selected_cols = st.multiselect(
                    "Select features for pairplot (max 5):",
                    numeric_cols,
                    default=numeric_cols[:min(4, len(numeric_cols))]
                )
                
                if len(selected_cols) >= 2 and len(selected_cols) <= 5:
                    fig = px.scatter_matrix(sample_df[selected_cols], 
                                          title="Pairplot of Selected Features",
                                          height=800)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Please select 2-5 features for the pairplot.")
            else:
                st.warning("Need at least 2 numeric columns for pairplot.")
        
        elif selected_eda == "Box Plots":
            numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
            if numeric_cols:
                selected_features = st.multiselect(
                    "Select features for box plots:",
                    numeric_cols,
                    default=numeric_cols[:min(6, len(numeric_cols))]
                )
                
                if selected_features:
                    n_cols = 2
                    n_rows = (len(selected_features) + 1) // 2
                    
                    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, n_rows * 4))
                    axes = axes.flatten() if n_rows > 1 else [axes] if n_cols == 1 else axes
                    
                    for idx, col in enumerate(selected_features):
                        sns.boxplot(data=df, y=col, ax=axes[idx])
                        axes[idx].set_title(f"Box Plot: {col}")
                    
                    # Hide empty subplots
                    for idx in range(len(selected_features), len(axes)):
                        axes[idx].axis('off')
                    
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close()
            else:
                st.warning("No numeric columns for box plots.")
    
    except Exception as e:
        st.error(f"❌ EDA error: {str(e)}")
        st.exception(e)
    
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("⬅️ Back to Train", use_container_width=True):
            update_page("Preprocess & Train")
    with col2:
        if st.button("➡️ Next: Predict & Export", type="primary", use_container_width=True):
            update_page("Predict & Export")