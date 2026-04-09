#!/usr/bin/env python3
"""Script d'analyse exploratoire (Partie 0).
Usage:
  python scripts/eda_partie0.py --data patients_cancer_poumon.csv --out outputs/partie0_report.txt
"""
import argparse
import sys
from pathlib import Path

from src.partie0.preprocess import load_data, get_head, get_summary, detect_candidate_targets


def main(argv=None):
    parser = argparse.ArgumentParser(description='EDA Partie 0')
    parser.add_argument('--data', required=True, help='Chemin vers patients_cancer_poumon.csv')
    parser.add_argument('--out', default='outputs/partie0_report.txt', help='Chemin de sortie pour le rapport')
    args = parser.parse_args(argv)

    data_path = Path(args.data)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        print(f"ERREUR: fichier de données introuvable: {data_path}")
        sys.exit(2)

    print('Chargement des données...')
    df = load_data(str(data_path))
    print(f'Données chargées : {df.shape[0]} lignes, {df.shape[1]} colonnes')

    head = get_head(df, n=10)
    summary = get_summary(df)
    candidates = detect_candidate_targets(df)

    # Écrire rapport textuel
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('--- Rapport EDA - Partie 0 ---\n')
        f.write(f'Data file: {data_path}\n')
        f.write(f'Rows,Cols: {df.shape}\n\n')
        f.write('--- Aperçu (10 premières lignes) ---\n')
        try:
            f.write(head.to_csv(index=False))
        except Exception:
            f.write(str(head))
        f.write('\n--- Types de colonnes ---\n')
        for col, typ in summary['dtypes'].items():
            f.write(f'{col}: {typ}\n')
        f.write('\n--- Valeurs manquantes (par colonne) ---\n')
        for col, miss in summary['missing'].items():
            f.write(f'{col}: {miss}\n')
        f.write('\n--- Statistiques numériques (aperçu) ---\n')
        try:
            f.write(str(summary['describe'].head()))
        except Exception:
            f.write('Impossible d\'afficher describe')
        f.write('\n\n--- Colonnes candidates pour cible / labels ---\n')
        for c in candidates:
            f.write(f'- {c}\n')

    print(f'Rapport sauvegardé dans: {out_path}')
    print('Colonnes candidates pour cible:', candidates)


if __name__ == '__main__':
    main()
