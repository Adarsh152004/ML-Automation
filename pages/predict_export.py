# File: pages/predict_export.py
import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
import os
from io import BytesIO
import warnings
warnings.filterwarnings('ignore')

def safe_dataframe_display(df, max_rows=10):
    """Safely display dataframe by converting all columns to string"""
    display_df = df.head(max_rows).copy()
    
    # Convert all columns to string to avoid Arrow conversion issues
    for col in display_df.columns:
        display_df[col] = display_df[col].astype(str)
    
    return display_df

def validate_prediction_data(new_df, original_df, target):
    """Validate if new dataset is suitable for prediction"""
    warnings = []
    errors = []
    
    # Get expected features (excluding target)
    expected_features = [col for col in original_df.columns if col != target]
    
    # Check if target column accidentally included
    if target in new_df.columns:
        st.error("🚨 **Target Column Detected in Prediction Data**")
        st.error(f"The target column '{target}' was found in your prediction data.")
        st.error("")
        st.error("**Solution:** Please upload a new file without the target column.")
        
        # Add refresh option
        if st.button("🔄 Upload New File", type="primary"):
            st.session_state.pop('preds', None)
            st.rerun()
        return warnings, errors
    
    # Check for missing features
    missing_features = set(expected_features) - set(new_df.columns)
    if missing_features:
        errors.append(f"❌ **Missing Features:** {', '.join(missing_features)}")
    
    # Check for extra features
    extra_features = set(new_df.columns) - set(expected_features)
    if extra_features:
        warnings.append(f"⚠️ **Extra Features:** {', '.join(extra_features)}")
        warnings.append("These will be ignored during prediction")
    
    return warnings, errors

def prepare_prediction_data(new_df, original_df, target):
    """Prepare prediction data by ensuring correct features and order"""
    # Get expected features (excluding target)
    expected_features = [col for col in original_df.columns if col != target]
    
    # Remove target column if present
    if target in new_df.columns:
        new_df = new_df.drop(columns=[target])
    
    # Keep only expected features and in correct order
    available_features = [col for col in expected_features if col in new_df.columns]
    
    if len(available_features) != len(expected_features):
        missing = set(expected_features) - set(available_features)
        st.error(f"❌ Missing features: {', '.join(missing)}")
        return None
    
    # Reorder columns to match training data
    new_df_processed = new_df[available_features].copy()
    
    return new_df_processed

def run_predict_export(update_page):
    st.title("🎯 Step 4: Predict & Export")
    st.markdown("---")
    
    if 'model' not in st.session_state:
        st.warning("⚠️ Please train a model first!")
        if st.button("⬅️ Back to Training"):
            update_page("Preprocess & Train")
        st.stop()
    
    model = st.session_state['model']
    task = st.session_state['task']
    df = st.session_state['original_df']
    target = st.session_state.get('target')
    
    # Import prediction functions
    try:
        if task == "classification":
            from pycaret.classification import predict_model, save_model
        else:  # regression
            from pycaret.regression import predict_model, save_model
    except Exception as e:
        st.error(f"❌ Import error: {str(e)}")
        st.stop()
    
    # Model Information
    st.subheader("📋 Model Information")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Task Type", task.upper())
    with col2:
        st.metric("Target Variable", target)
    with col3:
        st.metric("Best Model", st.session_state.get('best_model_name', 'N/A'))
    
    st.markdown("---")
    
    # Predictions Section
    st.subheader("🔮 Make Predictions")
    
    pred_type = st.radio("Choose prediction method:", 
                         ["📁 Upload New Data", "✍️ Manual Input"],
                         horizontal=True)
    
    if pred_type == "📁 Upload New Data":
        st.write("Upload a CSV or XLSX file with the same features as your training data.")
        
        # Important note about target column
        st.info(f"💡 **Important:** Your file should contain all features EXCEPT the target column '{target}'")
        
        new_file = st.file_uploader("Upload prediction dataset", type=['csv', 'xlsx'])
        
        if new_file:
            try:
                # Load data with better error handling
                if new_file.name.endswith('.csv'):
                    new_df = pd.read_csv(new_file, encoding='utf-8')
                else:
                    new_df = pd.read_excel(new_file)
                
                # Clean column names to match training
                new_df.columns = new_df.columns.str.strip().str.replace(' ', '_').str.replace('[^\\w]', '', regex=True)
                
                st.success(f"✅ Loaded {len(new_df)} rows for prediction")
                
                # Safe display
                display_df = safe_dataframe_display(new_df)
                st.dataframe(display_df, use_container_width=True)
                
                # Dataset Validation
                st.subheader("🔍 Data Validation")
                warnings, errors = validate_prediction_data(new_df, df, target)
                
                if errors:
                    st.error("### ❌ Validation Failed")
                    for error in errors:
                        st.error(error)
                    st.stop()
                
                if warnings:
                    st.warning("### ⚠️ Notes:")
                    for warning in warnings:
                        st.warning(warning)
                
                # Prepare prediction data
                with st.spinner("Preparing data for prediction..."):
                    new_df_processed = prepare_prediction_data(new_df, df, target)
                
                if new_df_processed is None:
                    st.error("❌ Cannot proceed with prediction due to feature issues")
                    st.stop()
                
                st.success("✅ Data prepared successfully!")
                
                if st.button("🚀 Generate Predictions", type="primary", use_container_width=True):
                    with st.spinner("Generating predictions..."):
                        try:
                            # Generate predictions
                            preds = predict_model(model, data=new_df_processed)
                            
                            st.success("✅ Predictions generated successfully!")
                            
                            st.subheader("📊 Prediction Results")
                            
                            # Safe display of predictions
                            display_preds = safe_dataframe_display(preds, max_rows=20)
                            st.dataframe(display_preds, use_container_width=True)
                            
                            st.session_state['preds'] = preds
                            
                            # Prediction Analysis
                            if task == "classification" and 'prediction_label' in preds.columns:
                                st.subheader("📈 Prediction Analysis")
                                col1, col2 = st.columns(2)
                                
                                with col1:
                                    st.write("**Class Distribution:**")
                                    pred_counts = preds['prediction_label'].value_counts()
                                    fig = px.pie(values=pred_counts.values, 
                                               names=pred_counts.index.astype(str),
                                               title="Prediction Distribution", 
                                               hole=0.4)
                                    st.plotly_chart(fig, use_container_width=True)
                                
                                with col2:
                                    st.write("**Prediction Counts:**")
                                    for label, count in pred_counts.items():
                                        st.metric(f"Class: {label}", f"{count} samples")
                                
                            elif task == "regression" and 'prediction_label' in preds.columns:
                                st.subheader("📊 Prediction Statistics")
                                col1, col2, col3, col4 = st.columns(4)
                                with col1:
                                    st.metric("Mean", f"{preds['prediction_label'].mean():.2f}")
                                with col2:
                                    st.metric("Median", f"{preds['prediction_label'].median():.2f}")
                                with col3:
                                    st.metric("Std Dev", f"{preds['prediction_label'].std():.2f}")
                                with col4:
                                    st.metric("Range", f"{preds['prediction_label'].ptp():.2f}")
                        
                        except Exception as e:
                            st.error(f"❌ Prediction error: {str(e)}")
                            st.info("💡 This might be due to data type mismatches. Check your data format.")
            
            except Exception as e:
                st.error(f"❌ Error loading file: {str(e)}")
                st.info("💡 Try saving your file as UTF-8 encoded CSV")
    
    else:  # Manual Input
        st.write("Enter values for each feature to get a single prediction.")
        
        feature_cols = [col for col in df.columns if col != target]
        
        if len(feature_cols) > 15:
            st.warning(f"⚠️ Dataset has {len(feature_cols)} features. Consider using batch upload.")
        
        # Create input form
        new_data = {}
        
        # Group features by data type
        numeric_features = [col for col in feature_cols if df[col].dtype in ['int64', 'float64']]
        categorical_features = [col for col in feature_cols if df[col].dtype == 'object']
        
        if numeric_features:
            st.subheader("🔢 Numeric Features")
            n_cols = 3
            cols = st.columns(n_cols)
            
            for idx, col in enumerate(numeric_features):
                with cols[idx % n_cols]:
                    default_val = float(df[col].mean()) if not pd.isna(df[col].mean()) else 0.0
                    min_val = float(df[col].min()) if not pd.isna(df[col].min()) else 0.0
                    max_val = float(df[col].max()) if not pd.isna(df[col].max()) else 100.0
                    
                    new_data[col] = st.number_input(
                        f"{col}:", 
                        value=default_val, 
                        min_value=min_val, 
                        max_value=max_val,
                        help=f"Range: {min_val:.2f} to {max_val:.2f}"
                    )
        
        if categorical_features:
            st.subheader("📝 Categorical Features")
            n_cols = 2
            cols = st.columns(n_cols)
            
            for idx, col in enumerate(categorical_features):
                with cols[idx % n_cols]:
                    unique_vals = sorted(df[col].dropna().unique().tolist())
                    if len(unique_vals) <= 20:
                        default_val = df[col].mode().iloc[0] if not df[col].mode().empty else unique_vals[0]
                        new_data[col] = st.selectbox(
                            f"{col}:", 
                            options=unique_vals, 
                            index=unique_vals.index(default_val) if default_val in unique_vals else 0
                        )
                    else:
                        default_val = str(df[col].mode().iloc[0]) if not df[col].mode().empty else ""
                        new_data[col] = st.text_input(f"{col}:", value=default_val)
        
        if st.button("🎯 Predict Single Record", type="primary", use_container_width=True):
            with st.spinner("Generating prediction..."):
                try:
                    # Create single row dataframe
                    new_row = pd.DataFrame([new_data])
                    new_row = new_row[feature_cols]  # Ensure correct order
                    
                    # Make prediction
                    pred = predict_model(model, data=new_row)
                    
                    st.success("✅ Prediction Complete!")
                    
                    if 'prediction_label' in pred.columns:
                        pred_value = pred['prediction_label'].iloc[0]
                        
                        if task == "classification":
                            st.markdown(f"### 🏷️ Predicted Class: **{pred_value}**")
                            if 'prediction_score' in pred.columns:
                                score = pred['prediction_score'].iloc[0]
                                st.metric("Confidence Score", f"{score:.2%}")
                        else:  # regression
                            st.markdown(f"### 📈 Predicted Value: **{pred_value:.2f}**")
                            st.metric("Prediction", f"{pred_value:.4f}")
                    
                    st.session_state['preds'] = pred
                    
                except Exception as e:
                    st.error(f"❌ Prediction error: {str(e)}")
    
    st.markdown("---")
    
    # Export Section
    st.subheader("💾 Export Results")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Export Trained Model**")
        if st.button("📦 Download Model", use_container_width=True):
            try:
                model_path = "models/best_model"
                save_model(model, model_path)
                
                with open(f"{model_path}.pkl", "rb") as f:
                    model_bytes = f.read()
                
                st.download_button(
                    label="⬇️ Download Model File",
                    data=model_bytes,
                    file_name=f"{task}_model.pkl",
                    mime="application/octet-stream",
                    use_container_width=True
                )
            except Exception as e:
                st.error(f"❌ Export error: {str(e)}")
    
    with col2:
        st.write("**Export Predictions**")
        if 'preds' in st.session_state:
            try:
                csv = st.session_state['preds'].to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="⬇️ Download Predictions",
                    data=csv,
                    file_name=f"{task}_predictions.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            except Exception as e:
                st.error(f"❌ Export error: {str(e)}")
        else:
            st.info("Generate predictions first")
    
    st.markdown("---")
    
    # Navigation
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("⬅️ Back to Visualization", use_container_width=True):
            update_page("Visualize Results")
    
    with col2:
        if st.button("🏠 Start Over", use_container_width=True):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()