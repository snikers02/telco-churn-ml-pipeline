import streamlit as st
import xgboost as xgb
import shap

@st.cache_resource
def train_default_model(X_tr, y_tr):
    # Default high-performance parameters from Optuna tuning phase
    params = {
        'n_estimators': 150,
        'max_depth': 5,
        'learning_rate': 0.05,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'min_child_weight': 3,
        'random_state': 42,
        'eval_metric': 'logloss'
    }
    model = xgb.XGBClassifier(**params)
    model.fit(X_tr, y_tr)
    return model

@st.cache_resource
def get_shap_explainer(_model):
    # Pre-calculates the TreeExplainer to bypass parameter hashing
    return shap.TreeExplainer(_model)

@st.cache_data
def get_shap_values(X_t_scaled, _explainer):
    # Calculates and caches local SHAP values for the test set
    return _explainer(X_t_scaled)
