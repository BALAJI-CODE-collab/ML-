import pandas as pd
import numpy as np
from sklearn.datasets import make_classification, make_regression

class DataLoader:
    def __init__(self):
        self.data_path = "./data/raw"
    
    def load_sample_data(self, problem_type='classification', n_samples=1000, n_features=20):
        """
        Load sample dataset for demonstration
        Options: 'classification' or 'regression'
        """
        print(f"Creating {problem_type} dataset...")
        
        if problem_type == 'classification':
            X, y = make_classification(
                n_samples=n_samples,
                n_features=n_features,
                n_informative=15,
                n_redundant=5,
                n_classes=2,
                random_state=42,
                n_clusters_per_class=1,
                flip_y=0.05
            )
            
        elif problem_type == 'regression':
            X, y = make_regression(
                n_samples=n_samples,
                n_features=n_features,
                noise=10.0,
                random_state=42,
                bias=5.0
            )
        else:
            raise ValueError("problem_type must be 'classification' or 'regression'")
        
        # Create DataFrame with meaningful feature names
        feature_names = [f'feature_{i:02d}' for i in range(n_features)]
        df = pd.DataFrame(X, columns=feature_names)
        df['target'] = y
        
        print(f"Created {problem_type} dataset:")
        print(f"   - Samples: {n_samples}")
        print(f"   - Features: {n_features}")
        print(f"   - Target range: {y.min():.2f} to {y.max():.2f}")
        
        if problem_type == 'classification':
            unique, counts = np.unique(y, return_counts=True)
            print(f"   - Class distribution: {dict(zip(unique, counts))}")
        
        return df
    
    def load_csv_data(self, file_path):
        """Load data from CSV file"""
        try:
            df = pd.read_csv(file_path)
            print(f" Loaded data from {file_path}")
            print(f"   - Shape: {df.shape}")
            print(f"   - Columns: {list(df.columns)}")
            return df
        except FileNotFoundError:
            print(f"File {file_path} not found. Using sample data instead.")
            return self.load_sample_data()
    
    def explore_data(self, df):
        """Explore the dataset"""
        print("\n" + "="*50)
        print("DATA EXPLORATION")
        print("="*50)
        
        print(f"Dataset shape: {df.shape}")
        print(f"\nData types:")
        print(df.dtypes)
        
        print(f"\nMissing values:")
        print(df.isnull().sum())
        
        print(f"\nBasic statistics:")
        print(df.describe())
        
        if 'target' in df.columns:
            print(f"\nTarget distribution:")
            print(df['target'].value_counts())