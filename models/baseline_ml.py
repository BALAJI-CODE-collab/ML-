import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import accuracy_score, mean_squared_error
import xgboost as xgb
from lightgbm import LGBMClassifier, LGBMRegressor

class BaselineModels:
    def __init__(self):
        # Classification models
        self.classification_models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Decision Tree': DecisionTreeClassifier(random_state=42),
            'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
            'SVM': SVC(random_state=42, probability=True),
            'K-Nearest Neighbors': KNeighborsClassifier(),
            'Gradient Boosting': GradientBoostingClassifier(random_state=42),
            'XGBoost': xgb.XGBClassifier(random_state=42, eval_metric='logloss'),
            'LightGBM': LGBMClassifier(random_state=42)
        }
        
        # Regression models
        self.regression_models = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(random_state=42),
            'Lasso Regression': Lasso(random_state=42),
            'Decision Tree Regressor': DecisionTreeRegressor(random_state=42),
            'Random Forest Regressor': RandomForestRegressor(random_state=42),
            'SVR': SVR(),
            'K-Nearest Neighbors Regressor': KNeighborsRegressor(),
            'Gradient Boosting Regressor': GradientBoostingRegressor(random_state=42),
            'XGBoost Regressor': xgb.XGBRegressor(random_state=42),
            'LightGBM Regressor': LGBMRegressor(random_state=42)
        }
    
    def detect_problem_type(self, y):
        """Detect if problem is classification or regression"""
        unique_values = len(np.unique(y))
        if unique_values <= 10:  # Classification
            return 'classification'
        else:  # Regression
            return 'regression'
    
    def train_all_models(self, X_train, X_test, y_train, y_test):
        """Train all appropriate models based on problem type"""
        problem_type = self.detect_problem_type(y_train)
        print(f" Problem type detected: {problem_type}")
        
        if problem_type == 'classification':
            models = self.classification_models
            metric_name = 'accuracy'
        else:
            models = self.regression_models
            metric_name = 'mse'
        
        results = {}
        print(f" Training {len(models)} {problem_type} models...")
        
        for name, model in models.items():
            try:
                print(f"   Training {name}...", end=' ')
                
                # Train model
                model.fit(X_train, y_train)
                
                # Make predictions
                y_pred = model.predict(X_test)
                
                # Calculate metrics
                if problem_type == 'classification':
                    accuracy = accuracy_score(y_test, y_pred)
                    y_pred_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None
                    
                    results[name] = {
                        'model': model,
                        'accuracy': accuracy,
                        'predictions': y_pred,
                        'probabilities': y_pred_proba,
                        'problem_type': 'classification'
                    }
                    print(f"Accuracy: {accuracy:.4f}")
                    
                else:
                    mse = mean_squared_error(y_test, y_pred)
                    
                    results[name] = {
                        'model': model,
                        'mse': mse,
                        'predictions': y_pred,
                        'problem_type': 'regression'
                    }
                    print(f"MSE: {mse:.4f}")
                    
            except Exception as e:
                print(f"Error: {str(e)}")
                continue
        
        print(f"Successfully trained {len(results)} models")
        self.results = results
        return results
    
    def get_best_model(self):
        """Get the best performing model"""
        if not hasattr(self, 'results') or len(self.results) == 0:
            print("No models have been trained yet")
            return None, None
        
        # Determine problem type from first result
        first_result = next(iter(self.results.values()))
        problem_type = first_result['problem_type']
        
        if problem_type == 'classification':
            # Classification - higher accuracy is better
            best_model_name = max(self.results.keys(), 
                                 key=lambda x: self.results[x]['accuracy'])
            best_score = self.results[best_model_name]['accuracy']
            print(f"🏆 Best classification model: {best_model_name} (Accuracy: {best_score:.4f})")
        else:
            # Regression - lower MSE is better
            best_model_name = min(self.results.keys(),
                                 key=lambda x: self.results[x]['mse'])
            best_score = self.results[best_model_name]['mse']
            print(f"🏆 Best regression model: {best_model_name} (MSE: {best_score:.4f})")
        
        return best_model_name, self.results[best_model_name]