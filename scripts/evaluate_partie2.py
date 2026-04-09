#!/usr/bin/env python3
"""Évaluation pour le modèle image-only (Partie 2)."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--test_csv', required=True)
    parser.add_argument('--image_col', default='image_path')
    parser.add_argument('--images_dir', default='jsrt_subset')
    parser.add_argument('--target', default='cancer_image')
    args = parser.parse_args(argv)

    model = joblib.load(args.model)
    df = pd.read_csv(args.test_csv)
    # map to images like in train script
    from src.partie2.preprocess import list_image_paths_from_csv, build_feature_matrix_from_paths
    df = df[df[args.image_col].notnull()]
    paths = []
    labels = []
    from pathlib import Path
    base = Path(args.images_dir)
    for _, row in df.iterrows():
        fname = row[args.image_col]
        candidates = list(base.rglob(fname))
        if candidates:
            paths.append(str(candidates[0]))
            labels.append(row[args.target])

    if not paths:
        raise FileNotFoundError('Aucune image trouvée pour le test')

    X = build_feature_matrix_from_paths(paths, size=(224,224))
    y = np.array(labels)

    preds = model.predict(X)
    acc = accuracy_score(y, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(y, preds, average='weighted', zero_division=0)
    cm = confusion_matrix(y, preds)

    print('Accuracy:', acc)
    print('Precision (weighted):', prec)
    print('Recall (weighted):', rec)
    print('F1 (weighted):', f1)
    print('Confusion matrix:\n', cm)


if __name__ == '__main__':
    main()
