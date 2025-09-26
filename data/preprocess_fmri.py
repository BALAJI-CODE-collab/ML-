import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif

class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='median')
        self.encoder = LabelEncoder()
        self.is_fitted = False
    
    def prepare_data(self, df, target_column='target', feature_selection=False, k_features=15):
        """
        Prepare data for machine learning
        Returns: X (features), y (target)
        """
        print("Preprocessing data...")
        
        # Create copy to avoid modifying original
        df_processed = df.copy()
        
        # Separate features and target
        if target_column not in df_processed.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataframe")
        
        X = df_processed.drop(columns=[target_column])
        y = df_processed[target_column]
        
        print(f"Initial shape - X: {X.shape}, y: {y.shape}")
        
        # Handle missing values
        missing_values = X.isnull().sum().sum()
        if missing_values > 0:
            print(f"Handling {missing_values} missing values...")
            X = pd.DataFrame(self.imputer.fit_transform(X), columns=X.columns)
        
        # Encode categorical variables
        categorical_cols = X.select_dtypes(include=['object', 'category']).columns
        if len(categorical_cols) > 0:
            print(f"Encoding {len(categorical_cols)} categorical variables...")
            for col in categorical_cols:
                X[col] = self.encoder.fit_transform(X[col].astype(str))
        
        # Scale numerical features
        numerical_cols = X.select_dtypes(include=[np.number]).columns
        if len(numerical_cols) > 0:
            print(f"Scaling {len(numerical_cols)} numerical features...")
            X[numerical_cols] = self.scaler.fit_transform(X[numerical_cols])
        
        # Feature selection
        if feature_selection and len(X.columns) > k_features:
            print(f"Selecting top {k_features} features...")
            selector = SelectKBest(score_func=f_classif, k=k_features)
            X_selected = selector.fit_transform(X, y)
            selected_features = X.columns[selector.get_support()]
            X = pd.DataFrame(X_selected, columns=selected_features)
        
        print(f"Final shape - X: {X.shape}, y: {y.shape}")
        self.is_fitted = True
        
        return X, y
    
    def create_new_features(self, df):
        """Create additional features for better model performance"""
        print("Creating new features...")
        
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        numerical_cols = [col for col in numerical_cols if col != 'target']
        
        new_features_count = 0
        
        # Create polynomial features for top correlated features
        if len(numerical_cols) > 0:
            for col in numerical_cols[:3]:  # Top 3 features
                df[f'{col}_squared'] = df[col] ** 2
                df[f'{col}_sqrt'] = np.sqrt(np.abs(df[col]))
                new_features_count += 2
        
        # Create interaction features
        if len(numerical_cols) > 1:
            df['feature_interaction_1'] = df[numerical_cols[0]] * df[numerical_cols[1]]
            new_features_count += 1
        
        # Create statistical features
        if len(numerical_cols) > 2:
            df['feature_mean'] = df[numerical_cols].mean(axis=1)
            df['feature_std'] = df[numerical_cols].std(axis=1)
            new_features_count += 2
        
        print(f"Created {new_features_count} new features")
        return df
    
    def get_preprocessing_info(self):
        """Get information about the preprocessing steps"""
        if not self.is_fitted:
            return "Preprocessor not fitted yet"
        
        info = {
            'scaler_fitted': hasattr(self.scaler, 'mean_'),
            'imputer_fitted': hasattr(self.imputer, 'statistics_'),
            'features_scaled': True if hasattr(self.scaler, 'mean_') else False
        }
        
        return info