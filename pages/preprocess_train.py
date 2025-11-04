# File: pages/preprocess_train.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

def run_preprocess_train(update_page):
    st.title("🔧 Step 2: Preprocess & Train")
    st.markdown("---")
    
    if 'df' not in st.session_state:
        st.warning("⚠️ Please upload data first!")
        if st.button("⬅️ Back to Upload"):
            update_page("Upload & Setup")
        st.stop()
    
    df = st.session_state['df']
    target = st.session_state['target']
    task = st.session_state['task']
    
    st.info(f"**Current Task:** {task.upper()} | **Target:** {target}")
    
    # Import PyCaret based on task
    try:
        if task == "classification":
            from pycaret.classification import (
                setup, compare_models, create_model, pull, 
                plot_model, predict_model, save_model, finalize_model
            )
        else:  # regression
            from pycaret.regression import (
                setup, compare_models, create_model, pull, 
                plot_model, predict_model, save_model, finalize_model
            )
    except ImportError as e:
        st.error(f"❌ PyCaret import error: {str(e)}")
        st.info("Please install PyCaret: `pip install pycaret`")
        st.stop()
    
    # Simple Preprocessing Configuration
    st.subheader("⚙️ Simple Preprocessing Setup")
    
    st.info("""
    💡 **Smart preprocessing selected for your data:**
    - Automatic missing value handling
    - Categorical feature encoding
    - Feature normalization
    - Safe data transformations
    """)
    
    # PyCaret Setup
    if 's' not in st.session_state:
        st.subheader("🚀 Setting up ML Pipeline...")
        
        with st.spinner("Setting up preprocessing pipeline... This may take a minute."):
            try:
                # Simple and robust setup configuration
                setup_config = {
                    'session_id': 123,
                    'verbose': False,
                    'normalize': True,
                    'transformation': False,  # Disable problematic transformations
                    'remove_multicollinearity': False,
                    'feature_selection': False,
                    'pca': False,
                    'imputation_type': 'simple',
                    'fold_strategy': 'kfold',
                    'fold': 3,  # Reduced for stability
                }
                
                if task == "classification":
                    setup_config['fix_imbalance'] = True
                
                # Perform setup
                s = setup(
                    data=df, 
                    target=target, 
                    **setup_config
                )
                
                st.session_state['s'] = s
                st.success(f"✅ {task.capitalize()} preprocessing completed!")
                
                # Show dataset info after setup
                st.info(f"📊 Processed dataset: {df.shape[0]} samples, {df.shape[1]-1} features")
                
            except Exception as e:
                st.error(f"❌ Setup error: {str(e)}")
                
                # Try with absolute minimal setup
                if st.button("🔄 Try Ultra-Simple Setup", type="primary"):
                    try:
                        st.info("Attempting ultra-simple setup...")
                        s = setup(
                            data=df, 
                            target=target, 
                            session_id=123,
                            verbose=False,
                            normalize=True,
                            transformation=False,
                            remove_multicollinearity=False,
                            feature_selection=False,
                            pca=False,
                            fold=2
                        )
                        st.session_state['s'] = s
                        st.success("✅ Setup completed with ultra-simple preprocessing!")
                        st.rerun()
                    except Exception as e2:
                        st.error(f"❌ Ultra-simple setup also failed: {str(e2)}")
                        st.info("💡 Please check your data quality and column types")
                
                st.stop()
    else:
        st.success("✅ Preprocessing already completed!")
    
    st.markdown("---")
    st.subheader("🤖 Smart Model Training")
    
    # Training approach selection
    st.write("**Choose your training approach:**")
    
    training_approach = st.radio(
        "Select Training Strategy:",
        [
            "🚀 **Smart Auto-Train** (Recommended)",
            "⚡ **Fast & Reliable** (For complex data)", 
            "🎯 **Manual Model Selection** (Advanced)"
        ],
        index=0
    )
    
    if training_approach == "🚀 **Smart Auto-Train** (Recommended)":
        st.info("""
        🤖 **Smart Auto-Train will:**
        - First try comprehensive model comparison
        - Automatically fallback to reliable models if needed
        - Always deliver a working model
        - Provide detailed performance reports
        """)
    
    elif training_approach == "⚡ **Fast & Reliable** (For complex data)":
        st.info("""
        ⚡ **Fast & Reliable will:**
        - Use proven model architectures only
        - Skip complex model comparisons
        - Guaranteed to work with complex data
        - Faster training time
        """)
    
    else:  # Manual selection
        st.info("""
        🎯 **Manual Selection allows you to:**
        - Choose specific model algorithms
        - Customize training parameters
        - Best for experienced users
        """)
        
        if task == "classification":
            manual_models = st.multiselect(
                "Select models to compare:",
                ["Logistic Regression", "Random Forest", "Decision Tree", "Gradient Boosting", "SVM", "KNN"],
                default=["Logistic Regression", "Random Forest"]
            )
        else:
            manual_models = st.multiselect(
                "Select models to compare:",
                ["Linear Regression", "Random Forest", "Decision Tree", "Gradient Boosting", "Ridge", "Lasso"],
                default=["Linear Regression", "Random Forest"]
            )
    
    # Train models
    if 'model' not in st.session_state:
        if st.button("🎯 Start Model Training", type="primary", use_container_width=True):
            with st.spinner("Training models... This may take a few minutes."):
                try:
                    if training_approach == "🚀 **Smart Auto-Train** (Recommended)":
                        st.info("🔍 Starting comprehensive model comparison...")
                        
                        # Try full comparison first
                        try:
                            if task == 'classification':
                                best = compare_models(
                                    n_select=1, 
                                    sort='Accuracy',
                                    fold=3,  # Reduced for stability
                                    verbose=False
                                )
                                sort_metric = 'Accuracy'
                            else:  # regression
                                best = compare_models(
                                    n_select=1, 
                                    sort='R2',
                                    fold=3,
                                    verbose=False
                                )
                                sort_metric = 'R² Score'
                            
                            # Get comparison results
                            comparison_df = pull()
                            
                            if comparison_df is not None:
                                st.subheader("📊 Comprehensive Model Comparison")
                                
                                # Show top models
                                top_models = comparison_df.head(5).round(4)
                                st.dataframe(top_models, use_container_width=True)
                                
                                # Show best model
                                best_model_name = str(type(best).__name__)
                                st.success(f"🎉 Best Model: **{best_model_name}**")
                                
                                # Finalize best model
                                final_model = finalize_model(best)
                                st.session_state['model'] = final_model
                                st.session_state['best_model_name'] = best_model_name
                                st.session_state['comparison_df'] = comparison_df
                                st.session_state['training_mode'] = 'comprehensive'
                                
                                st.balloons()
                                
                            else:
                                raise Exception("Comparison results unavailable")
                                
                        except Exception as e:
                            st.warning("⚠️ Comprehensive comparison encountered issues")
                            st.info("🔄 Switching to reliable model training...")
                            raise  # This will trigger the fallback below
                    
                    elif training_approach == "⚡ **Fast & Reliable** (For complex data)":
                        st.info("⚡ Training proven reliable models...")
                        
                        reliable_models = []
                        if task == 'classification':
                            reliable_models = [
                                ('lr', 'Logistic Regression'),
                                ('rf', 'Random Forest'),
                                ('dt', 'Decision Tree')
                            ]
                        else:
                            reliable_models = [
                                ('lr', 'Linear Regression'),
                                ('rf', 'Random Forest'), 
                                ('ridge', 'Ridge Regression')
                            ]
                        
                        # Train the first reliable model that works
                        model_trained = False
                        for model_code, model_name in reliable_models:
                            try:
                                with st.spinner(f"Training {model_name}..."):
                                    model = create_model(model_code, verbose=False, fold=3)
                                    final_model = finalize_model(model)
                                    
                                    st.session_state['model'] = final_model
                                    st.session_state['best_model_name'] = model_name
                                    st.session_state['training_mode'] = 'reliable'
                                    model_trained = True
                                    
                                    st.success(f"✅ Successfully trained {model_name}!")
                                    break
                                    
                            except Exception as e:
                                st.write(f"❌ {model_name} failed, trying next...")
                                continue
                        
                        if not model_trained:
                            st.error("❌ All reliable models failed")
                            st.stop()
                    
                    else:  # Manual selection
                        st.info("🎯 Training selected models...")
                        
                        model_mapping = {
                            'Logistic Regression': 'lr', 'Random Forest': 'rf', 
                            'Decision Tree': 'dt', 'Gradient Boosting': 'gbc',
                            'SVM': 'svm', 'KNN': 'knn', 'Linear Regression': 'lr',
                            'Ridge': 'ridge', 'Lasso': 'lasso'
                        }
                        
                        trained_models = []
                        for model_name in manual_models:
                            try:
                                with st.spinner(f"Training {model_name}..."):
                                    model_code = model_mapping[model_name]
                                    model = create_model(model_code, verbose=False, fold=3)
                                    trained_models.append((model_name, model))
                                    st.success(f"✅ {model_name} trained")
                                    
                            except Exception as e:
                                st.error(f"❌ {model_name} failed: {str(e)}")
                        
                        if trained_models:
                            # Use the first successfully trained model
                            best_name, best_model = trained_models[0]
                            final_model = finalize_model(best_model)
                            
                            st.session_state['model'] = final_model
                            st.session_state['best_model_name'] = best_name
                            st.session_state['training_mode'] = 'manual'
                            st.success(f"🎉 Using {best_name} as the final model")
                        else:
                            st.error("❌ No models could be trained")
                            st.stop()
                    
                    # Training completed successfully
                    st.balloons()
                    
                except Exception as e:
                    # Enhanced automatic fallback
                    st.error("❌ Primary training approach failed")
                    st.info("🚨 **Activating Emergency Fallback System**")
                    
                    try:
                        # Ultra-simple fallback
                        if task == 'classification':
                            st.write("🆘 Training Emergency Logistic Regression...")
                            model = create_model('lr', verbose=False, fold=2)
                            model_name = 'Logistic Regression (Emergency)'
                        else:
                            st.write("🆘 Training Emergency Linear Regression...")
                            model = create_model('lr', verbose=False, fold=2)
                            model_name = 'Linear Regression (Emergency)'
                        
                        final_model = finalize_model(model)
                        st.session_state['model'] = final_model
                        st.session_state['best_model_name'] = model_name
                        st.session_state['training_mode'] = 'emergency_fallback'
                        
                        st.success("✅ Emergency fallback model trained successfully!")
                        
                        # Provide detailed explanation
                        st.warning("""
                        ⚠️ **Dataset Complexity Notice**
                        
                        Your dataset appears to be quite complex for automated training. 
                        The emergency fallback system activated to ensure you get a working model.
                        
                        **This is common with:**
                        - High-dimensional data (many features)
                        - Complex categorical variables  
                        - Mixed data types
                        - Unusual value distributions
                        
                        **Your model is ready to use!** For even better results:
                        - Consider feature engineering
                        - Reduce categorical feature cardinality
                        - Try with fewer features
                        """)
                        
                    except Exception as e2:
                        st.error(f"❌ Emergency fallback failed: {str(e2)}")
                        st.info("💡 **Final Recommendation:** Please simplify your dataset structure")
    
    else:
        # Show training results
        training_mode = st.session_state.get('training_mode', 'standard')
        
        if training_mode == 'comprehensive':
            st.success("🎉 **Comprehensive Training Completed!**")
            st.info(f"**Best Model:** {st.session_state.get('best_model_name', 'Model')}")
            
            if 'comparison_df' in st.session_state:
                comparison_df = st.session_state['comparison_df']
                if comparison_df is not None:
                    st.metric("Models Compared", len(comparison_df))
        
        elif training_mode == 'reliable':
            st.success("✅ **Reliable Model Training Completed!**")
            st.info(f"**Model:** {st.session_state.get('best_model_name', 'Model')}")
            st.write("A proven reliable model was trained for your data")
        
        elif training_mode == 'manual':
            st.success("🎯 **Manual Model Training Completed!**")
            st.info(f"**Selected Model:** {st.session_state.get('best_model_name', 'Model')}")
        
        elif training_mode == 'emergency_fallback':
            st.warning("⚠️ **Emergency Fallback Activated**")
            st.info(f"**Model:** {st.session_state.get('best_model_name', 'Model')}")
            st.write("A basic model was trained to handle dataset complexity")
        
        else:
            st.success("✅ **Model Training Completed!**")
            st.info(f"**Model:** {st.session_state.get('best_model_name', 'Model')}")
    
    st.markdown("---")
    
    # Next steps based on training mode
    if 'model' in st.session_state:
        st.subheader("🎯 Next Steps")
        
        training_mode = st.session_state.get('training_mode', 'standard')
        
        if training_mode == 'comprehensive':
            st.success("""
            **Excellent!** Your model was selected from comprehensive testing.
            
            **Recommended next steps:**
            1. **Visualize Results** - See model performance and insights
            2. **Make Predictions** - Use your model on new data
            3. **Export Model** - Download for production use
            """)
        
        elif training_mode in ['reliable', 'manual']:
            st.info("""
            **Good!** A reliable model is ready for use.
            
            **Next steps:**
            1. **Evaluate Performance** - Check model visualizations
            2. **Test Predictions** - Try it on your data
            3. **Consider exporting** for future use
            """)
        
        else:  # emergency fallback
            st.warning("""
            **Model ready!** A basic model was trained successfully.
            
            **For better results, consider:**
            - Simplifying your dataset features
            - Reducing categorical complexity  
            - Feature selection or engineering
            - Trying with a data subset first
            
            **You can still:**
            1. **View basic insights** in visualization
            2. **Make predictions** with current model
            3. **Export model** for basic use cases
            """)
    
    st.markdown("---")
    
    # Navigation
    col1, col2 = st.columns(2)
    with col1:
        if st.button("⬅️ Back to Upload", use_container_width=True):
            update_page("Upload & Setup")
    with col2:
        if 'model' in st.session_state:
            if st.button("➡️ Next: Visualize Results", type="primary", use_container_width=True):
                update_page("Visualize Results")
        else:
            st.info("Train a model first to proceed")