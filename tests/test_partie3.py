import os
import numpy as np
from src.partie3.interpret import compute_classification_metrics, plot_confusion_matrix, plot_roc_multiclass


def test_metrics_and_plots(tmp_path):
    y_true = np.array([0,1,0,1])
    y_pred = np.array([0,1,1,0])
    metrics = compute_classification_metrics(y_true, y_pred)
    assert 'accuracy' in metrics and 'f1' in metrics

    cm_path = tmp_path / 'cm.png'
    p = plot_confusion_matrix(y_true, y_pred, out_path=str(cm_path))
    assert os.path.exists(p)

    # ROC requires score matrix
    y_score = np.array([[0.8,0.2],[0.1,0.9],[0.6,0.4],[0.4,0.6]])
    roc_path = tmp_path / 'roc.png'
    p2 = plot_roc_multiclass(y_true, y_score, n_classes=2, out_path=str(roc_path))
    assert os.path.exists(p2)
