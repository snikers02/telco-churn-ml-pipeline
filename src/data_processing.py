import streamlit as st
import pandas as pd
import numpy as np
import urllib.request
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from imblearn.over_sampling import SMOTE

DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
LOCAL_FILE = "Telco-Customer-Churn.csv"

@st.cache_data
def download_and_load_data():
    if not os.path.exists(LOCAL_FILE):
        with st.spinner("Завантаження набору даних з серверу IBM..."):
            urllib.request.urlretrieve(DATA_URL, LOCAL_FILE)
            
    df = pd.read_csv(LOCAL_FILE)
    df['TotalCharges'] = df['TotalCharges'].replace(' ', np.nan)
    df['TotalCharges'] = df['TotalCharges'].astype(float)
    df['TotalCharges'] = df['TotalCharges'].fillna(df['MonthlyCharges'])
    df['Churn_numeric'] = df['Churn'].apply(lambda x: 1 if x == 'Yes' else 0)
    return df

@st.cache_data
def preprocess_data(df):
    df_copy = df.copy()
    
    # 1. Feature Engineering
    df_copy['TotalCharges_per_Tenure'] = df_copy.apply(
        lambda row: row['TotalCharges'] / row['tenure'] if row['tenure'] > 0 else row['MonthlyCharges'], 
        axis=1
    )
    
    cols_to_drop = ['customerID', 'Churn', 'Churn_numeric']
    X = df_copy.drop(columns=cols_to_drop)
    y = df_copy['Churn_numeric']
    
    numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'TotalCharges_per_Tenure']
    binary_cols = []
    categorical_cols = []
    
    for col in X.columns:
        if col not in numeric_cols:
            if X[col].nunique() == 2:
                binary_cols.append(col)
            else:
                categorical_cols.append(col)
                
    # Encoding binary features
    le = LabelEncoder()
    for col in binary_cols:
        X[col] = le.fit_transform(X[col])
        
    # One-Hot encoding multi-class features
    X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
    
    # Convert booleans to 0/1 integers
    for col in X.columns:
        if X[col].dtype == bool:
            X[col] = X[col].astype(int)
            
    feature_names = X.columns.tolist()
    
    # Stratified Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Backup original unscaled features for DSS metrics and waterfall charts
    X_test_orig = X_test.copy()
    
    # Address class imbalance with SMOTE
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    
    # Scale numeric features
    scaler = StandardScaler()
    X_train_res_scaled = X_train_res.copy()
    X_test_scaled = X_test.copy()
    
    X_train_res_scaled[numeric_cols] = scaler.fit_transform(X_train_res[numeric_cols])
    X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])
    
    return (X_train_res_scaled, y_train_res, X_test_scaled, y_test, 
            X_test_orig, feature_names, numeric_cols, X_train, y_train)
