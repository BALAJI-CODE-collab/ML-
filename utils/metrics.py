import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pandas as pd

class ModelEvaluator:
    def __init__(self):
        self.results = {}
    
    def evaluate_classification(self, y_true, y_pred, model_name):
        """Evaluate classification model"""
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='weighted')
        recall = recall_score(y_true, y_pred, average='weighted')
        f1 = f1_score(y_true, y_pred, average='weighted')
        
        results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        }
        
        self.results[model_name] = results
        return results
    
    def evaluate_regression(self, y_true, y_pred, model_name):
        """Evaluate regression model"""
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        rmse = np.sqrt(mse)
        
        results = {
            'mse': mse,
            'mae': mae,
            'r2': r2,
            'rmse': rmse
        }
        
        self.results[model_name] = results
        return results
    
    def compare_models(self, results_dict, y_test):
        """Compare all models and print results"""
        print("\n" + "="*60)
        print("MODEL COMPARISON RESULTS")
        print("="*60)
        
        comparison_data = []
        
        for model_name, result in results_dict.items():
            if 'accuracy' in result:
                # Classification model
                y_pred = result['predictions']
                metrics = self.evaluate_classification(y_test, y_pred, model_name)
                
                print(f"\n{model_name}:")
                print(f"  Accuracy:  {metrics['accuracy']:.4f}")
                print(f"  Precision: {metrics['precision']:.4f}")
                print(f"  Recall:    {metrics['recall']:.4f}")
                print(f"  F1-Score:  {metrics['f1_score']:.4f}")
                
                comparison_data.append({
                    'Model': model_name,
                    'Accuracy': metrics['accuracy'],
                    'Precision': metrics['precision'],
                    'Recall': metrics['recall'],
                    'F1-Score': metrics['f1_score']
                })
                
            else:
                # Regression model
                y_pred = result['predictions']
                metrics = self.evaluate_regression(y_test, y_pred, model_name)
                
                print(f"\n{model_name}:")
                print(f"  MSE:  {metrics['mse']:.4f}")
                print(f"  MAE:  {metrics['mae']:.4f}")
                print(f"  R²:   {metrics['r2']:.4f}")
                print(f"  RMSE: {metrics['rmse']:.4f}")
                
                comparison_data.append({
                    'Model': model_name,
                    'MSE': metrics['mse'],
                    'MAE': metrics['mae'],
                    'R2': metrics['r2'],
                    'RMSE': metrics['rmse']
                })
        
        # Create comparison DataFrame
        self.comparison_df = pd.DataFrame(comparison_data)
        return self.comparison_df
    
    def get_best_model(self):
        """Get the best model based on primary metric"""
        if hasattr(self, 'comparison_df'):
            df = self.comparison_df
            
            if 'Accuracy' in df.columns:
                # Classification - higher accuracy is better
                best_idx = df['Accuracy'].idxmax()
                best_model = df.loc[best_idx, 'Model']
                best_score = df.loc[best_idx, 'Accuracy']
                print(f"\n🎯 BEST MODEL: {best_model} (Accuracy: {best_score:.4f})")
            else:
                # Regression - lower RMSE is better
                best_idx = df['RMSE'].idxmin()
                best_model = df.loc[best_idx, 'Model']
                best_score = df.loc[best_idx, 'RMSE']
                print(f"\n🎯 BEST MODEL: {best_model} (RMSE: {best_score:.4f})")
            
            return best_model, best_score