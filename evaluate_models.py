"""
Script to evaluate model performance with real metrics
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import joblib
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

def evaluate_all_models():
    """Evaluate all models with proper metrics"""
    
    # Load your processed data
    df = pd.read_csv('processed_flight_data.csv')
    
    # For supervised models, you need labels - create synthetic anomalies for testing
    # In real scenario, you should have labeled anomalies
    print(f"Data shape: {df.shape}")
    print(f"Features: {df.columns.tolist()}")
    
    # Select features
    features = ['velocity', 'baro_altitude', 'velocity_diff', 'heading_diff']
    X = df[features].fillna(0).replace([np.inf, -np.inf], 0)
    
    # Create synthetic labels for evaluation (5% anomalies)
    np.random.seed(42)
    n_samples = len(X)
    y_true = np.zeros(n_samples)
    anomaly_indices = np.random.choice(n_samples, size=int(n_samples * 0.05), replace=False)
    y_true[anomaly_indices] = 1
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_true, test_size=0.3, random_state=42, stratify=y_true
    )
    
    results = {}
    
    # 1. Evaluate Isolation Forest
    print("\n" + "="*50)
    print("EVALUATING ISOLATION FOREST")
    print("="*50)
    
    from sklearn.ensemble import IsolationForest
    iso_forest = IsolationForest(
        n_estimators=100,
        contamination=0.05,
        random_state=42
    )
    
    # Isolation Forest expects only normal data for training
    normal_indices = np.where(y_train == 0)[0]
    iso_forest.fit(X_train.iloc[normal_indices])
    
    # Predict (returns -1 for anomalies, 1 for normal)
    iso_predictions = iso_forest.predict(X_test)
    # Convert to 0/1 (1 = anomaly, 0 = normal)
    iso_predictions_binary = (iso_predictions == -1).astype(int)
    
    # Calculate metrics
    results['Isolation Forest'] = calculate_metrics(
        y_test, iso_predictions_binary, iso_forest.score_samples(X_test)
    )
    
    # 2. Evaluate LSTM (if you have labeled data for supervised training)
    print("\n" + "="*50)
    print("EVALUATING LSTM")
    print("="*50)
    
    # You need to adapt your LSTM for supervised learning
    # For now, skip or implement sequence-based evaluation
    
    # Save evaluation results
    save_results_to_csv(results, X_test, y_test)
    
    # Generate visualizations
    generate_evaluation_plots(results)
    
    return results

def calculate_metrics(y_true, y_pred, anomaly_scores=None):
    """Calculate comprehensive evaluation metrics"""
    
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, zero_division=0),
        'confusion_matrix': confusion_matrix(y_true, y_pred).tolist()
    }
    
    if anomaly_scores is not None:
        try:
            metrics['roc_auc'] = roc_auc_score(y_true, -anomaly_scores)
        except:
            metrics['roc_auc'] = 0.0
    
    # Print metrics
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1-Score: {metrics['f1_score']:.4f}")
    if 'roc_auc' in metrics:
        print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
    
    tn, fp, fn, tp = metrics['confusion_matrix'][0][0], metrics['confusion_matrix'][0][1], \
                      metrics['confusion_matrix'][1][0], metrics['confusion_matrix'][1][1]
    print(f"Confusion Matrix:")
    print(f"  True Negatives: {tn}")
    print(f"  False Positives: {fp}")
    print(f"  False Negatives: {fn}")
    print(f"  True Positives: {tp}")
    
    return metrics

def save_results_to_csv(results, X_test, y_test):
    """Save evaluation results to CSV"""
    
    results_df = pd.DataFrame({
        'Model': list(results.keys()),
        'Accuracy': [results[m]['accuracy'] for m in results],
        'Precision': [results[m]['precision'] for m in results],
        'Recall': [results[m]['recall'] for m in results],
        'F1_Score': [results[m]['f1_score'] for m in results],
        'ROC_AUC': [results[m].get('roc_auc', 0) for m in results]
    })
    
    results_df.to_csv('model_evaluation_results.csv', index=False)
    print(f"\n✅ Evaluation results saved to 'model_evaluation_results.csv'")
    
    # Save test data with predictions
    test_data_with_results = X_test.copy()
    test_data_with_results['true_label'] = y_test
    
    for model_name in results:
        # You'd need to store predictions here
        pass
    
    return results_df

def generate_evaluation_plots(results):
    """Generate visualization plots for evaluation"""
    
    # Model comparison bar plot
    models = list(results.keys())
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1_Score']
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    for idx, metric in enumerate(metrics):
        metric_key = metric.lower().replace(' ', '_')
        values = [results[model][metric_key] for model in models]
        
        axes[idx].bar(models, values, color=['skyblue', 'lightgreen', 'lightcoral'])
        axes[idx].set_title(f'{metric} Comparison')
        axes[idx].set_ylabel(metric)
        axes[idx].set_ylim([0, 1])
        axes[idx].tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for i, v in enumerate(values):
            axes[idx].text(i, v + 0.02, f'{v:.3f}', ha='center')
    
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
    print("✅ Model comparison plot saved as 'model_comparison.png'")
    
    # Confusion matrices
    n_models = len(models)
    fig, axes = plt.subplots(1, n_models, figsize=(5*n_models, 4))
    
    if n_models == 1:
        axes = [axes]
    
    for idx, model_name in enumerate(models):
        cm = np.array(results[model_name]['confusion_matrix'])
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   ax=axes[idx], cbar=False,
                   xticklabels=['Normal', 'Anomaly'],
                   yticklabels=['Normal', 'Anomaly'])
        
        axes[idx].set_title(f'{model_name}\nConfusion Matrix')
        axes[idx].set_xlabel('Predicted')
        axes[idx].set_ylabel('Actual')
    
    plt.tight_layout()
    plt.savefig('confusion_matrices.png', dpi=150, bbox_inches='tight')
    print("✅ Confusion matrices saved as 'confusion_matrices.png'")

if __name__ == "__main__":
    print("Starting comprehensive model evaluation...")
    results = evaluate_all_models()
    
    # Print summary
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    
    for model_name, metrics in results.items():
        print(f"\n{model_name}:")
        print(f"  F1-Score: {metrics['f1_score']:.4f}")
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  ROC-AUC: {metrics.get('roc_auc', 0):.4f}")