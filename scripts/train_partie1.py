#!/usr/bin/env python3
"""Script d'entraînement pour la Partie 1 (modèle tabulaire).
Usage:
  python scripts/train_partie1.py --data patients_cancer_poumon.csv --target risque_malignite --out models/partie1_rf.pkl --quick
"""
import argparse
from pathlib import Path
import joblib
import numpy as np

from src.partie1.preprocess import load_data, split_features_target
from src.partie1.model import build_pipeline, train_model, save_model


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--target', required=True)
    parser.add_argument('--out', default='models/partie1_rf.pkl')
    parser.add_argument('--test_out', default='outputs/partie1_test.csv')
    parser.add_argument('--quick', action='store_true', help='Mode rapide (moins d\'estimators)')
    parser.add_argument('--random_state', type=int, default=42)
    args = parser.parse_args(argv)

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f'Fichier de données introuvable: {data_path}')

    df = load_data(str(data_path))
    X_train, X_test, y_train, y_test = split_features_target(df, args.target, test_size=0.2, random_state=args.random_state)

    pipeline = build_pipeline(X_train, random_state=args.random_state, quick=args.quick)
    model = train_model(pipeline, X_train, y_train, do_grid=False)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_model(model, str(out_path))

    # sauvegarder jeu de test pour l'évaluation
    test_out = Path(args.test_out)
    test_out.parent.mkdir(parents=True, exist_ok=True)
    test_df = X_test.copy()
    test_df[args.target] = y_test.values
    test_df.to_csv(str(test_out), index=False)

    print(f'Model saved to {out_path}')
    print(f'Test set saved to {test_out}')


if __name__ == '__main__':
    main()
