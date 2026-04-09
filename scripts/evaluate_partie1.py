#!/usr/bin/env python3
"""Évaluation du modèle tabulaire (Partie 1).
Usage:
  python scripts/evaluate_partie1.py --model models/partie1_rf.pkl --test outputs/partie1_test.csv
"""
import argparse
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--test', required=True)
    parser.add_argument('--target', default='risque_malignite')
    args = parser.parse_args(argv)

    model_path = Path(args.model)
    test_path = Path(args.test)
    if not model_path.exists():
        raise FileNotFoundError(f'Model introuvable: {model_path}')
    if not test_path.exists():
        raise FileNotFoundError(f'Fichier test introuvable: {test_path}')

    model = joblib.load(str(model_path))
    df = pd.read_csv(str(test_path))
    if args.target not in df.columns:
        raise ValueError(f"Colonne target '{args.target}' introuvable dans le fichier test")

    X_test = df.drop(columns=[args.target])
    y_test = df[args.target]

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, preds, average='weighted', zero_division=0)
    cm = confusion_matrix(y_test, preds)

    print('Accuracy:', acc)
    print('Precision (weighted):', prec)
    print('Recall (weighted):', rec)
    print('F1 (weighted):', f1)
    print('Confusion matrix:\n', cm)


if __name__ == '__main__':
    main()
