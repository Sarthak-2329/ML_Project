from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
import numpy as np

def compute_metrics(true_labels, pred_labels):
    wa = accuracy_score(true_labels, pred_labels)
    ua = balanced_accuracy_score(true_labels, pred_labels)
    cm = confusion_matrix(true_labels, pred_labels)
    return wa, ua, cm