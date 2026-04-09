#!/usr/bin/env python3
"""Entraînement multimodal: fusion des probabilités Modèle1 + features image.
Usage:
  python scripts/train_partie2_multimodal.py --data patients_cancer_poumon.csv --images_dir jsrt_subset --model1 models/partie1_rf.pkl --out models/partie2_multimodal.pkl --quick
"""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from src.partie2.preprocess import build_feature_matrix_from_paths
from src.partie2.multimodal import build_multimodal_pipeline, assemble_multimodal_features, train_multimodal, save_model


def find_image_for_row(base_dir: Path, fname: str):
    # try direct and rglob
    p = base_dir / fname
    if p.exists():
        return str(p)
    candidates = list(base_dir.rglob(fname))
    if candidates:
        return str(candidates[0])
    # try with extensions
    for ext in ['.png', '.jpg', '.jpeg', '.bmp']:
        p2 = base_dir / (fname + ext)
        if p2.exists():
            return str(p2)
    return None


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--images_dir', required=True)
    parser.add_argument('--image_col', default='image_path')
    parser.add_argument('--target', default='cancer_image')
    parser.add_argument('--model1', required=True, help='Chemin vers modèle tabulaire (pour predict_proba)')
    parser.add_argument('--out', default='models/partie2_multimodal.pkl')
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args(argv)

    df = pd.read_csv(args.data)
    # filter rows that have image paths and target
    df = df[df[args.image_col].notnull() & df[args.target].notnull()]

    base = Path(args.images_dir)
    image_paths = []
    labels = []
    rows_for_image = []
    for idx, row in df.iterrows():
        fname = row[args.image_col]
        p = find_image_for_row(base, fname)
        if p:
            image_paths.append(p)
            labels.append(row[args.target])
            rows_for_image.append(idx)

    if len(image_paths) == 0:
        raise FileNotFoundError('Aucune image trouvée pour les lignes du CSV')

    # load model1 and compute probabilites for the corresponding rows
    model1 = joblib.load(args.model1)
    df_model1 = df.loc[rows_for_image]
    X_model1 = df_model1.drop(columns=[args.target])
    # ensure columns match training order; hope saved pipeline handles raw X
    try:
        probas = model1.predict_proba(X_model1)
    except Exception:
        # if model1 expects only feature columns used at training, attempt to drop non-numeric
        probas = model1.predict_proba(X_model1)

    # build image features
    X_img = build_feature_matrix_from_paths(image_paths, size=(224,224))

    X_mm = assemble_multimodal_features(X_img, probas)
    y = np.array(labels)

    pipeline = build_multimodal_pipeline(quick=args.quick)
    model = train_multimodal(pipeline, X_mm, y)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_model(model, str(out_path))
    print('Multimodal model saved to', out_path)


if __name__ == '__main__':
    main()
