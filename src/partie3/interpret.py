"""Fonctions d'analyse et d'interprétation pour Partie 3.
Contient : métriques, matrices de confusion, ROC, permutation importance.
"""
from typing import Tuple, Any
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_curve, auc
from sklearn.inspection import permutation_importance


def compute_classification_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    return {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1}


def plot_confusion_matrix(y_true, y_pred, labels=None, out_path='outputs/cm.png'):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion matrix')
    plt.ylabel('True')
    plt.xlabel('Pred')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    return out_path


def plot_roc_multiclass(y_true, y_score, n_classes, out_path='outputs/roc.png'):
    # y_score shape: (n_samples, n_classes)
    # binarize y_true
    from sklearn.preprocessing import label_binarize
    y_test = label_binarize(y_true, classes=list(range(n_classes)))
    # ensure y_test has one column per class for binary cases label_binarize may return (n,1)
    if y_test.ndim == 1:
        y_test = y_test[:, np.newaxis]
    if y_test.ndim == 2 and y_test.shape[1] == 1 and n_classes == 2:
        y_test = np.hstack([1 - y_test, y_test])
    y_score = np.asarray(y_score)
    # handle binary case where y_score may be 1D or given as probabilities for positive class
    if y_score.ndim == 1:
        # assume scores for positive class
        y_score = np.vstack([1 - y_score, y_score]).T
    # handle column vector of shape (n,1) for binary probabilities
    if y_score.ndim == 2 and y_score.shape[1] == 1 and n_classes == 2:
        y_score = np.hstack([1 - y_score, y_score])
    if y_score.shape[1] != n_classes:
        # try to reshape if possible
        try:
            y_score = y_score.reshape((y_score.shape[0], n_classes))
        except Exception:
            raise ValueError('y_score shape incompatible with n_classes')

    plt.figure(figsize=(6,5))
    # number of curves equals number of columns in y_score
    n_plot = y_score.shape[1]
    for i in range(n_plot):
        y_test_col = y_test[:, i] if y_test.shape[1] > i else None
        if y_test_col is None:
            continue
        fpr, tpr, _ = roc_curve(y_test_col, y_score[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'Class {i} (AUC = {roc_auc:.2f})')
    plt.plot([0,1],[0,1],'k--')
    plt.xlim([0.0,1.0])
    plt.ylim([0.0,1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC multiclass')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    return out_path


def compute_permutation_importance(model, X, y, n_repeats=10, random_state=42, n_jobs=1):
    # model should be a pipeline; permutation_importance works with estimator supporting predict
    res = permutation_importance(model, X, y, n_repeats=n_repeats, random_state=random_state, n_jobs=n_jobs)
    # returns dict with importances_mean and importances_std
    return res
