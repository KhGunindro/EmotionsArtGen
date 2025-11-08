# utils/metrics.py
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

def compute_classification_metrics(y_true, y_pred, labels=None):
    metrics = {}
    metrics['accuracy'] = float(accuracy_score(y_true, y_pred))
    metrics['f1_weighted'] = float(f1_score(y_true, y_pred, average='weighted'))
    metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred).tolist()
    metrics['classification_report'] = classification_report(y_true, y_pred, labels=labels, output_dict=True)
    return metrics
