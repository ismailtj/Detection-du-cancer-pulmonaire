#!/usr/bin/env python3
"""Script d'analyse et d'interprétation (Partie 3).
Usage:
  python scripts/analysis_partie3.py --model_tab models/partie1_rf.pkl --test_csv outputs/partie1_test.csv --out_dir outputs/partie3
"""
import argparse
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

from src.partie3.interpret import compute_classification_metrics, plot_confusion_matrix, plot_roc_multiclass, compute_permutation_importance


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_tab', required=True, help='Modèle tabulaire sauvegardé (joblib)')
    parser.add_argument('--test_csv', required=True, help='Fichier test CSV (avec target)')
    parser.add_argument('--target', default='risque_malignite')
    parser.add_argument('--out_dir', default='outputs/partie3')
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # charger modèle tabulaire et test set
    model = joblib.load(args.model_tab)
    df = pd.read_csv(args.test_csv)
    if args.target not in df.columns:
        raise ValueError(f"Colonne target '{args.target}' introuvable dans {args.test_csv}")

    X_test = df.drop(columns=[args.target])
    y_test = df[args.target]

    # predictions
    preds = model.predict(X_test)
    metrics = compute_classification_metrics(y_test, preds)

    # probabilities if available
    try:
        probas = model.predict_proba(X_test)
    except Exception:
        probas = None

    # write report
    report_path = out_dir / 'partie3_report.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('--- Partie 3 : Analyse et interprétation ---\n')
        f.write(str(metrics) + '\n')

    # confusion matrix plot
    cm_path = plot_confusion_matrix(y_test, preds, out_path=str(out_dir / 'confusion_matrix.png'))
    print('Confusion matrix saved to', cm_path)

    # ROC multiclass if probabilites exist
    if probas is not None:
        n_classes = probas.shape[1]
        roc_path = plot_roc_multiclass(y_test, probas, n_classes=n_classes, out_path=str(out_dir / 'roc.png'))
        print('ROC plot saved to', roc_path)

    # permutation importance (on a subset to save time)
    try:
        X_sub = X_test.sample(n=min(100, len(X_test)), random_state=42)
        y_sub = y_test.loc[X_sub.index]
        perm = compute_permutation_importance(model, X_sub, y_sub, n_repeats=5, n_jobs=1)
        # save top importances
        importances = sorted(list(zip(X_sub.columns, perm.importances_mean)), key=lambda x: -abs(x[1]))
        with open(out_dir / 'permutation_importance.txt', 'w', encoding='utf-8') as f:
            for col, imp in importances[:30]:
                f.write(f'{col}: {imp}\n')
        print('Permutation importance saved')
    except Exception as e:
        print('Permutation importance failed:', e)

    print('Report saved to', report_path)


if __name__ == '__main__':
    main()
