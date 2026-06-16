import time
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, confusion_matrix, classification_report, 
    roc_curve, precision_recall_curve
)

def evaluate_model(pipeline, X_test, y_test, pos_label=None):
    """
    Evaluates a trained pipeline on test data and returns a dictionary of metrics.
    Automatically detects the positive class label if not specified.
    """
    # Auto-detect positive class label
    unique_classes = list(np.unique(y_test))
    if pos_label is None:
        if 'positive' in unique_classes:
            pos_label = 'positive'
        elif 'pos' in unique_classes:
            pos_label = 'pos'
        elif 1 in unique_classes:
            pos_label = 1
        elif '1' in unique_classes:
            pos_label = '1'
        else:
            # Fallback to the last alphabetically
            pos_label = sorted(unique_classes)[-1]
            
    # Time predictions
    start_time = time.time()
    y_pred = pipeline.predict(X_test)
    prediction_time = time.time() - start_time
    
    # Probabilities for ROC-AUC
    y_prob = None
    roc_auc = None
    if hasattr(pipeline, "predict_proba"):
        try:
            probs = pipeline.predict_proba(X_test)
            # Find index of positive class
            pos_idx = list(pipeline.classes_).index(pos_label)
            y_prob = probs[:, pos_idx]
            
            # Map true values to binary 0/1 for ROC-AUC
            y_true_binary = np.where(y_test == pos_label, 1, 0)
            roc_auc = roc_auc_score(y_true_binary, y_prob)
        except Exception as e:
            print(f"Failed to calculate probabilities: {e}")
            
    # Calculate basic classification metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, pos_label=pos_label, zero_division=0)
    recall = recall_score(y_test, y_pred, pos_label=pos_label, zero_division=0)
    f1 = f1_score(y_test, y_pred, pos_label=pos_label, zero_division=0)
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred, labels=pipeline.classes_)
    
    # Classification Report
    report_dict = classification_report(y_test, y_pred, output_dict=True)
    report_str = classification_report(y_test, y_pred)
    
    # ROC and PR Curve calculations
    roc_data = {}
    pr_data = {}
    if y_prob is not None:
        # ROC Curve
        fpr, tpr, thresholds_roc = roc_curve(y_true_binary, y_prob)
        roc_data = {
            'fpr': fpr.tolist(),
            'tpr': tpr.tolist(),
            'thresholds': thresholds_roc.tolist()
        }
        
        # PR Curve
        precision_vals, recall_vals, thresholds_pr = precision_recall_curve(y_true_binary, y_prob)
        pr_data = {
            'precision': precision_vals.tolist(),
            'recall': recall_vals.tolist(),
            'thresholds': thresholds_pr.tolist()
        }
        
    return {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'roc_auc': float(roc_auc) if roc_auc is not None else None,
        'prediction_time': float(prediction_time),
        'confusion_matrix': cm.tolist(),
        'classes': [str(c) for c in pipeline.classes_],
        'pos_label': str(pos_label),
        'classification_report_dict': report_dict,
        'classification_report_str': report_str,
        'roc_data': roc_data,
        'pr_data': pr_data
    }

def compare_models(metrics_dict):
    """
    Compares metrics of multiple trained models side-by-side.
    metrics_dict: dict of {model_name: evaluation_result_dict}
    """
    comparison = []
    for model_name, metrics in metrics_dict.items():
        if not metrics:
            continue
        comparison.append({
            'Model': model_name,
            'Accuracy': metrics.get('accuracy'),
            'Precision': metrics.get('precision'),
            'Recall': metrics.get('recall'),
            'F1-Score': metrics.get('f1_score'),
            'ROC-AUC': metrics.get('roc_auc'),
            'Prediction Time (s)': metrics.get('prediction_time')
        })
    return pd.DataFrame(comparison)
