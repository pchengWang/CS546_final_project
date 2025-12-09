
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, f1_score
import numpy as np

def compute_metrics(y_true, y_prob, is_multiclass=False):
    if is_multiclass:
        # y_prob is (n_samples, n_classes)
        y_pred = np.argmax(y_prob, axis=1)
        # Use macro/weighted averaging for multiclass
        # AUROC usually requires 'ovr' or 'ovo' for multiclass
        try:
            auroc = float(roc_auc_score(y_true, y_prob, multi_class='ovr'))
        except ValueError:
            auroc = 0.0 # Handle cases where not all classes are present in y_true
            
        return {
            "auroc": auroc,
            # AUPR is not standard for multiclass in the same way, usually we skip or do macro
            # For simplicity, let's omit AUPR or use macro average of per-class AUPR if strictly needed
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "f1_macro": float(f1_score(y_true, y_pred, average='macro')),
            "f1_weighted": float(f1_score(y_true, y_pred, average='weighted')),
        }
    else:
        y_pred = (y_prob >= 0.5).astype(int)
        return {
            "auroc": float(roc_auc_score(y_true, y_prob)),
            "aupr": float(average_precision_score(y_true, y_prob)),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "f1": float(f1_score(y_true, y_pred)),
        }
