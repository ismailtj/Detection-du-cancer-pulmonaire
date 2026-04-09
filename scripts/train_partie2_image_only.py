#!/usr/bin/env python3
"""Entraînement image-only (Partie 2) avec features HOG+LBP + RandomForest.
Usage:
  python scripts/train_partie2_image_only.py --data patients_cancer_poumon.csv --images_dir jsrt_subset --out models/partie2_image_rf.pkl --quick
"""
import argparse
from pathlib import Path
import pandas as pd
from src.partie2.preprocess import list_image_paths_from_csv, build_feature_matrix_from_paths
from src.partie2.model_sklearn import build_image_pipeline, train_image_model, save_model
import numpy as np


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--images_dir', required=True)
    parser.add_argument('--image_col', default='image_path')
    parser.add_argument('--target', default='cancer_image')
    parser.add_argument('--out', default='models/partie2_image_rf.pkl')
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args(argv)

    df = pd.read_csv(args.data)
    # filter rows with image path
    df = df[df[args.image_col].notnull()]
    # get resolved image paths (may be fewer than rows)
    paths = list_image_paths_from_csv(df, args.images_dir, image_col=args.image_col)
    labels = []
    # map each resolved path back to the dataframe to get the label
    for p in paths:
        basename = Path(p).name
        # try exact match on the CSV value, then endswith, then contains
        col_vals = df[args.image_col].astype(str)
        mask = col_vals == basename
        if not mask.any():
            mask = col_vals.str.endswith(basename)
        if not mask.any():
            mask = col_vals.str.contains(basename)
        if not mask.any():
            # fallback: try matching by patient id prefix in filename
            pid = Path(basename).stem
            mask = df['patient_id'].astype(str).str.contains(pid)
        if not mask.any():
            # unable to find a label for this image; skip it
            continue
        labels.append(df.loc[mask, args.target].iloc[0])

    if len(paths) == 0:
        raise FileNotFoundError('Aucune image trouvée en correspondant aux valeurs de image_path dans le CSV')
    if len(labels) == 0:
        raise ValueError('Aucun label trouvé pour les images résolues du CSV')

    print(f'Images trouvées: {len(paths)}')
    X = build_feature_matrix_from_paths(paths, size=(224,224))
    y = np.array(labels)

    pipeline = build_image_pipeline(quick=args.quick)
    model = train_image_model(pipeline, X, y)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_model(model, str(out_path))
    print('Model saved to', out_path)


if __name__ == '__main__':
    main()
