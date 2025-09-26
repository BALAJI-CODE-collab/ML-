import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib

# Configure the page
st.set_page_config(page_title="Alzheimer's Detection System", layout="wide")

st.title("Alzheimer's Detection System")
st.write("Enter patient data below for analysis")

# Create two columns for better layout
col1, col2 = st.columns(2)

with col1:
    st.subheader("Patient Demographics")
    
    # Essential input fields for Alzheimer's prediction
    age = st.slider("Patient Age", 50, 100, 65)
    gender = st.selectbox("Gender", ["Male", "Female"])
    education = st.slider("Education Level (years)", 1, 25, 12)
    
with col2:
    st.subheader("Cognitive Test Scores")
    
    # Common cognitive test scores used in Alzheimer's detection
    mmse = st.slider("MMSE Score (0-30)", 0, 30, 25)  # Mini-Mental State Examination
    cdr = st.slider("CDR Global Score (0-3)", 0.0, 3.0, 0.5, 0.5)  # Clinical Dementia Rating
    asf = st.slider("ASF Score", 0.5, 1.5, 1.0, 0.1)  # Atlas Scaling Factor

# Additional medical data
st.subheader("Brain MRI Measurements")
etiv = st.number_input("eTIV (estimated Total Intracranial Volume)", value=1500)
nwbv = st.slider("nWBV (normalized Whole Brain Volume)", 0.6, 0.9, 0.75, 0.01)

# Prediction button
if st.button(" Analyze for Alzheimer's", type="primary"):
    
    # Simple rule-based prediction (replace with actual ML model)
    risk_factors = 0
    
    if age > 75:
        risk_factors += 1
    if mmse < 24:  # MMSE below 24 suggests cognitive impairment
        risk_factors += 2
    if cdr >= 1.0:  # CDR >= 1.0 indicates dementia
        risk_factors += 2
    if nwbv < 0.72:  # Lower brain volume
        risk_factors += 1
    if education < 12:  # Lower education level
        risk_factors += 1
    
    # Determine prediction result
    if risk_factors >= 4:
        result = "High likelihood of Alzheimer's Disease"
        confidence = f"{(min(90, 60 + risk_factors * 5))}%"
        icon = ""
        color = "red"
    elif risk_factors >= 2:
        result = "Moderate risk - Further evaluation recommended"
        confidence = f"{(40 + risk_factors * 10)}%"
        icon = ""
        color = "orange"
    else:
        result = "Low likelihood of Alzheimer's Disease"
        confidence = f"{(max(10, 30 - risk_factors * 5))}%"
        icon = ""
        color = "green"
    
    # Display results
    st.markdown("---")
    st.subheader("Analysis Results")
    
    # Create a result box with color coding
    st.markdown(f"""
    <div style="background-color: {color}20; padding: 20px; border-radius: 10px; border-left: 5px solid {color};">
        <h3 style="color: {color}; margin-top: 0;">{icon} {result}</h3>
        <p><strong>Confidence Level:</strong> {confidence}</p>
        <p><strong>Risk Factors Identified:</strong> {risk_factors}/7</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Show detailed breakdown
    with st.expander(" View Detailed Analysis"):
        st.write(f"""
        **Risk Factor Analysis:**
       - Age > 75: {'Yes (+1)' if age > 75 else 'No'}
       - MMSE < 24 (Cognitive Impairment): {'Yes (+2)' if mmse < 24 else 'No'}
       - CDR ≥ 1.0 (Dementia Indication): {'Yes (+2)' if cdr >= 1.0 else 'No'} 
       - nWBV < 0.72 (Low Brain Volume): {'Yes (+1)' if nwbv < 0.72 else 'No'}
       - Education < 12 years: {'Yes (+1)' if education < 12 else 'No'}
        """)
        
        st.info(" **Note:** This is a simplified assessment. Always consult healthcare professionals for accurate diagnosis.")

# Footer
st.markdown("---")
st.caption(" This tool is for educational and screening purposes only. It is not a substitute for professional medical diagnosis.")