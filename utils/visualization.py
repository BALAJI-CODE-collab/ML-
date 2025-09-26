import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

class DataVisualizer:
    def __init__(self):
        plt.style.use('seaborn-v0_8')
        self.alzheimer_colors = ['#2ecc71', '#f39c12', '#e74c3c']  # Green, Orange, Red for CN, MCI, AD
    
    def plot_alzheimer_confusion_matrix(self, y_true, y_pred, label_encoder, model_name):
        """Plot confusion matrix for Alzheimer's stages"""
        from sklearn.metrics import confusion_matrix
        
        cm = confusion_matrix(y_true, y_pred)
        class_names = label_encoder.classes_
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names,
                   yticklabels=class_names)
        plt.title(f'Alzheimer\'s Detection - {model_name}\nConfusion Matrix', fontsize=14, fontweight='bold')
        plt.ylabel('True Diagnosis')
        plt.xlabel('Predicted Diagnosis')
        plt.tight_layout()
        plt.savefig(f'results/alzheimer_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_alzheimer_feature_importance(self, model, feature_names, label_encoder, top_n=15):
        """Plot feature importance for Alzheimer's biomarkers"""
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            indices = np.argsort(importances)[::-1]
            
            plt.figure(figsize=(12, 8))
            bars = plt.barh(range(top_n), importances[indices[:top_n]][::-1], 
                           color=self.alzheimer_colors[0])
            plt.title('Top Alzheimer\'s Biomarkers', fontsize=16, fontweight='bold')
            plt.xlabel('Feature Importance')
            plt.yticks(range(top_n), [feature_names[i] for i in indices[:top_n]][::-1])
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.savefig('results/alzheimer_biomarkers.png', dpi=300, bbox_inches='tight')
            plt.show()
    
    def plot_clinical_correlations(self, df):
        """Plot correlations between clinical features"""
        clinical_features = ['Age', 'MMSE', 'CDR', 'Memory_Score', 'Executive_Function', 'Language_Score']
        clinical_features = [f for f in clinical_features if f in df.columns]
        
        if len(clinical_features) > 1:
            # Correlation matrix
            corr_matrix = df[clinical_features].corr()
            
            plt.figure(figsize=(10, 8))
            sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                       square=True, fmt='.2f')
            plt.title('Clinical Features Correlation Matrix\n(Alzheimer\'s Disease)', 
                     fontsize=14, fontweight='bold')
            plt.tight_layout()
            plt.savefig('results/clinical_correlations.png', dpi=300, bbox_inches='tight')
            plt.show()