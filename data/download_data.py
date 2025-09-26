import os
import pandas as pd
import numpy as np

class AlzheimerDataLoader:
    def __init__(self, data_path="./data/raw"):
        self.data_path = data_path
        os.makedirs(data_path, exist_ok=True)
    
    def load_oasis_data(self):
        """Load OASIS Alzheimer's dataset from local file"""
        print(" Loading OASIS Alzheimer's Dataset...")
        
        file_path = os.path.join(self.data_path, "oasis_cross-sectional.csv")
        
        if os.path.exists(file_path):
            df = pd.read_csv(file_path)
            print(" OASIS dataset loaded successfully!")
            return self.clean_oasis_data(df)
        else:
            print(f"File not found: {file_path}")
            print("Available files:", os.listdir(self.data_path))
            return None
    
    def clean_oasis_data(self, df):
        """Clean and prepare OASIS data for Alzheimer's detection"""
        print(" Cleaning and preparing data...")
        
        # Create a copy
        df_clean = df.copy()
        
        # Handle missing values
        df_clean['MMSE'] = df_clean['MMSE'].fillna(df_clean['MMSE'].median())
        df_clean['CDR'] = df_clean['CDR'].fillna(0)  # Assume missing CDR means no dementia
        df_clean['SES'] = df_clean['SES'].fillna(df_clean['SES'].median())
        df_clean['Educ'] = df_clean['Educ'].fillna(df_clean['Educ'].median())
        
        # Create Alzheimer's target variable (CDR > 0 means dementia)
        df_clean['Alzheimer_Status'] = (df_clean['CDR'] > 0).astype(int)
        
        # Create detailed diagnosis categories
        conditions = [
            (df_clean['CDR'] == 0),
            (df_clean['CDR'] == 0.5), 
            (df_clean['CDR'] >= 1)
        ]
        choices = ['Healthy', 'MCI', 'Alzheimer']
        df_clean['Diagnosis'] = np.select(conditions, choices, default='Unknown')
        
        # Convert gender to numerical
        df_clean['Gender'] = df_clean['M/F'].map({'M': 0, 'F': 1})
        
        print(f" Dataset Info:")
        print(f"   - Total subjects: {len(df_clean)}")
        print(f"   - Healthy (CDR=0): {len(df_clean[df_clean['CDR'] == 0])}")
        print(f"   - MCI (CDR=0.5): {len(df_clean[df_clean['CDR'] == 0.5])}")
        print(f"   - Alzheimer's (CDR>=1): {len(df_clean[df_clean['CDR'] >= 1])}")
        
        return df_clean