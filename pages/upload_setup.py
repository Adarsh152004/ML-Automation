# File: pages/upload_setup.py
import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def clean_dataframe(df, target_col=None):
    """Clean dataframe - remove duplicates and handle missing target values"""
    df_clean = df.copy()
    
    # Remove duplicates
    initial_rows = len(df_clean)
    df_clean = df_clean.drop_duplicates()
    if len(df_clean) < initial_rows:
        st.info(f"📝 Removed {initial_rows - len(df_clean)} duplicate rows")
    
    # For target column: remove rows with missing values
    if target_col and target_col in df_clean.columns:
        initial_target_rows = len(df_clean)
        df_clean = df_clean.dropna(subset=[target_col])
        if len(df_clean) < initial_target_rows:
            st.warning(f"🧹 Removed {initial_target_rows - len(df_clean)} rows with missing target values")
    
    return df_clean

def preprocess_categorical_data(df, target_col=None):
    """Preprocess categorical data to make it PyCaret friendly"""
    df_processed = df.copy()
    
    # Identify categorical columns (excluding target)
    categorical_cols = df_processed.select_dtypes(include=['object', 'category']).columns.tolist()
    if target_col and target_col in categorical_cols:
        categorical_cols.remove(target_col)
    
    # Handle high-cardinality categorical columns
    high_cardinality_cols = []
    for col in categorical_cols:
        unique_count = df_processed[col].nunique()
        if unique_count > 50:  # High cardinality threshold
            high_cardinality_cols.append((col, unique_count))
    
    if high_cardinality_cols:
        st.warning("⚠️ High cardinality categorical features detected:")
        for col, count in high_cardinality_cols:
            st.write(f"   - {col}: {count} unique values")
        st.info("💡 Consider reducing categories or using encoding for better performance")
    
    return df_processed

def validate_target_selection(df, target_col, task_type):
    """Validate if the selected target column is appropriate for the task"""
    errors = []
    warnings = []
    
    if target_col not in df.columns:
        errors.append(f"❌ Target column '{target_col}' not found in dataset")
        return errors, warnings
    
    # Check for missing values in target
    null_count = df[target_col].isnull().sum()
    if null_count > 0:
        errors.append(f"❌ Target column '{target_col}' has {null_count} missing values")
        errors.append("💡 These rows will be automatically removed during cleaning")
    
    # Check if target has enough variation
    unique_values = df[target_col].nunique()
    
    if task_type == "classification":
        if unique_values == 1:
            errors.append("❌ Classification requires at least 2 unique values in target")
        elif unique_values > 50:
            warnings.append(f"⚠️ Target has {unique_values} unique values - consider regression for continuous targets")
        elif unique_values == 2:
            st.sidebar.success("🎯 Binary Classification detected")
        elif unique_values <= 10:
            st.sidebar.success("🎯 Multi-class Classification detected")
            
        # Check class balance for classification
        if unique_values > 1:
            class_counts = df[target_col].value_counts()
            min_class_ratio = class_counts.min() / class_counts.max()
            if min_class_ratio < 0.1:
                warnings.append("⚠️ Class imbalance detected - consider balancing techniques")
    
    elif task_type == "regression":
        if df[target_col].dtype not in ['int64', 'float64']:
            # Try to convert to numeric for regression
            try:
                pd.to_numeric(df[target_col])
                warnings.append("⚠️ Target column will be converted to numeric for regression")
            except:
                errors.append("❌ Regression requires numeric target column")
        elif unique_values < 10:
            warnings.append("⚠️ Target has few unique values - consider classification")
        else:
            st.sidebar.success("📈 Regression task detected")
    
    return errors, warnings

def run_upload_setup(update_page):
    st.title("🧠 ML Auto App")
    st.header("📤 Step 1: Upload & Setup")
    st.markdown("---")
    
    # File upload
    uploaded_file = st.file_uploader("Upload your dataset (CSV or XLSX)", type=['csv', 'xlsx'])
    
    if uploaded_file is not None:
        try:
            # Load data with better encoding handling
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file, encoding='utf-8')
            else:
                df = pd.read_excel(uploaded_file)
            
            # Clean column names
            df.columns = df.columns.str.strip().str.replace(' ', '_').str.replace('[^\\w]', '', regex=True)
            
            st.success(f"✅ Data loaded successfully! Shape: {df.shape}")
            
            # Data Quality Check
            st.subheader("🔍 Data Quality Check")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                total_missing = df.isnull().sum().sum()
                st.metric("Missing Values", total_missing, delta_color="off")
            
            with col2:
                numeric_cols = len(df.select_dtypes(include=['number']).columns)
                st.metric("Numeric Columns", numeric_cols)
            
            with col3:
                categorical_cols = len(df.select_dtypes(include=['object', 'category']).columns)
                st.metric("Categorical Columns", categorical_cols)
            
            with col4:
                duplicate_rows = df.duplicated().sum()
                st.metric("Duplicate Rows", duplicate_rows, delta_color="off")
            
            # Show data issues
            if total_missing > 0 or duplicate_rows > 0:
                st.info("🔧 Dataset will be automatically cleaned")
            
            # Data Preview with better handling
            st.subheader("📊 Data Preview")
            
            # Convert object columns to string to avoid Arrow conversion issues
            preview_df = df.head(10).copy()
            for col in preview_df.select_dtypes(include=['object']).columns:
                preview_df[col] = preview_df[col].astype(str)
            
            st.dataframe(preview_df, use_container_width=True)
            
            # Column information
            with st.expander("📋 Column Information"):
                col_info = []
                for col in df.columns:
                    col_info.append({
                        'Column': col,
                        'Data Type': str(df[col].dtype),
                        'Missing %': f"{(df[col].isnull().sum() / len(df) * 100):.1f}%",
                        'Unique Values': df[col].nunique()
                    })
                col_df = pd.DataFrame(col_info)
                st.dataframe(col_df, use_container_width=True)
            
            st.markdown("---")
            
            # Target selection
            st.subheader("🎯 Select Target Column")
            target = st.selectbox(
                "Choose the column you want to predict:",
                df.columns.tolist(),
                help="Select the target variable for your machine learning task"
            )
            
            # Auto-detect task type
            if df[target].dtype in ['int64', 'float64'] and df[target].nunique() > 10:
                task = "regression"
                task_icon = "📈"
                task_desc = "Predicting continuous numerical values"
            else:
                task = "classification"
                task_icon = "🏷️"
                task_desc = "Predicting categorical classes"
            
            # Validate target selection
            errors, warnings = validate_target_selection(df, target, task)
            
            # Show errors and warnings
            if errors:
                st.error("### ❌ Issues Found:")
                for error in errors:
                    st.error(error)
                
            if warnings:
                st.warning("### ⚠️ Recommendations:")
                for warning in warnings:
                    st.warning(warning)
            
            st.info(f"{task_icon} **Detected Task:** {task.upper()} - {task_desc}")
            
            # Show target distribution
            if task == "classification":
                st.write(f"**Target Distribution ({target}):**")
                target_counts = df[target].value_counts()
                fig = px.pie(values=target_counts.values, names=target_counts.index.astype(str),
                           title=f"Distribution of {target}", hole=0.4)
                st.plotly_chart(fig, use_container_width=True)
                
                # Show class percentages
                st.write("**Class Distribution:**")
                for class_name, count in target_counts.items():
                    percentage = (count / len(df)) * 100
                    st.write(f"- **{class_name}**: {count} samples ({percentage:.1f}%)")
                    
            else:  # regression
                st.write(f"**Target Statistics ({target}):**")
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Mean", f"{df[target].mean():.2f}")
                with col2:
                    st.metric("Median", f"{df[target].median():.2f}")
                with col3:
                    st.metric("Std Dev", f"{df[target].std():.2f}")
                with col4:
                    st.metric("Range", f"{df[target].max() - df[target].min():.2f}")
                
                # Distribution plot
                fig = px.histogram(df, x=target, title=f"Distribution of {target}")
                st.plotly_chart(fig, use_container_width=True)
            
            # Data Cleaning Section
            st.subheader("🧹 Data Cleaning")
            auto_clean = st.checkbox("Apply automatic data cleaning", value=True, 
                                   help="Remove duplicates and rows with missing target values")
            
            if auto_clean:
                with st.spinner("Cleaning data..."):
                    df_clean = clean_dataframe(df, target)
                
                # Show cleaning results
                if len(df_clean) < len(df):
                    st.success(f"✅ Data cleaning completed! Removed {len(df) - len(df_clean)} problematic rows")
                    st.info(f"📊 Clean dataset shape: {df_clean.shape}")
                else:
                    st.success("✅ Data is clean - no rows removed")
                
                df = df_clean
            
            # Categorical Data Preprocessing
            st.subheader("🔤 Handle Categorical Data")
            categorical_info = st.checkbox("Show categorical data analysis", value=False)
            
            if categorical_info:
                categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
                if target in categorical_cols:
                    categorical_cols.remove(target)
                
                if categorical_cols:
                    st.write("**Categorical Features Analysis:**")
                    for col in categorical_cols:
                        unique_count = df[col].nunique()
                        st.write(f"- **{col}**: {unique_count} unique values")
                        
                        if unique_count > 20:
                            st.warning(f"  ⚠️ High cardinality - may affect model performance")
                        elif unique_count > 10:
                            st.info(f"  💡 Moderate cardinality - consider one-hot encoding")
                        else:
                            st.success(f"  ✅ Low cardinality - good for modeling")
            
            # Save to session state
            st.session_state['df'] = df
            st.session_state['target'] = target
            st.session_state['task'] = task
            st.session_state['original_df'] = df.copy()
            
            st.markdown("---")
            
            # Proceed button
            if st.button("🚀 Proceed to Model Training", type="primary", use_container_width=True):
                # Final validation
                if target and df[target].isnull().sum() > 0:
                    st.error(f"❌ Target column '{target}' still contains missing values")
                    st.error("Please enable automatic data cleaning or fix the data manually")
                else:
                    update_page("Preprocess & Train")
        
        except Exception as e:
            st.error(f"❌ Error loading file: {str(e)}")
            st.info("💡 Try saving your file as UTF-8 encoded CSV")
    
    else:
        st.info("👆 Please upload a CSV or XLSX file to start.")
        
        # Sample datasets info
        with st.expander("📁 Supported Dataset Types"):
            st.markdown("""
            ### 🔍 Classification Datasets
            - **Binary Classification**: 2 classes (Yes/No, Spam/Ham, Fraud/Not Fraud)
            - **Multi-class Classification**: 3+ classes (Iris species, Wine types, Digit recognition)
            
            ### 📈 Regression Datasets
            - **Continuous Values**: House prices, Stock prices, Temperature, Sales forecasts
            
            ### 📋 Data Format Requirements
            - CSV or Excel files
            - First row as column headers
            - Consistent data types per column
            - Clean column names (no special characters)
            - UTF-8 encoding recommended
            """)