"""Application Streamlit minimal pour la Partie 4 : déploiement local.
Fonctions exportées pour tests : `load_models`, `predict_tabular`, `predict_image`, `predict_multimodal`.
L'UI Streamlit est simple : upload CSV row or image and show predictions.
"""
import os
import sys
from pathlib import Path
import joblib
import streamlit as st
import pandas as pd
import numpy as np

# Ensure project root is on sys.path so `src` imports work when running from app/
_HERE = Path(__file__).resolve()
_PROJECT_ROOT = str(_HERE.parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.partie1.model import load_model as load_model_tab
from src.partie2.model_sklearn import load_model as load_model_image
from src.partie2.multimodal import load_model as load_model_mm
from src.partie2.preprocess import preprocess_image, extract_hog_lbp_features


def load_models(models_dir='models'):
    """Charge les modèles si présents, retourne dict de modèles ou None."""
    models = {'tab': None, 'image': None, 'multimodal': None}
    md = Path(models_dir)
    try:
        tab_path = md / 'partie1_rf.pkl'
        if tab_path.exists():
            models['tab'] = load_model_tab(str(tab_path))
    except Exception:
        models['tab'] = None
    try:
        img_path = md / 'partie2_image_rf.pkl'
        if img_path.exists():
            models['image'] = load_model_image(str(img_path))
    except Exception:
        models['image'] = None
    try:
        mm_path = md / 'partie2_multimodal.pkl'
        if mm_path.exists():
            models['multimodal'] = load_model_mm(str(mm_path))
    except Exception:
        models['multimodal'] = None
    return models


def predict_tabular(model, df_row: pd.DataFrame):
    """Prédit à partir d'un DataFrame 1 ligne (raw features)."""
    if model is None:
        raise RuntimeError('Modèle tabulaire non chargé')
    return model.predict(df_row)


def predict_image(model, image_path: str):
    if model is None:
        raise RuntimeError('Modèle image non chargé')
    arr = preprocess_image(ImageOpen=image_path)
    feat = extract_hog_lbp_features(arr)
    feat = feat.reshape(1, -1)
    return model.predict(feat)


def preprocess_image(ImageOpen):
    # wrapper to accept a path or PIL Image
    from PIL import Image
    if isinstance(ImageOpen, str):
        img = Image.open(ImageOpen)
    else:
        img = ImageOpen
    arr = img.convert('L').resize((224,224))
    return np.array(arr).astype(np.uint8)


def predict_multimodal(model, image_path: str, model1_probas: np.ndarray):
    if model is None:
        raise RuntimeError('Modèle multimodal non chargé')
    arr = preprocess_image(image_path)
    img_feat = extract_hog_lbp_features(arr).reshape(1, -1)
    mm_feat = np.hstack([img_feat, model1_probas.reshape(1, -1)])
    return model.predict(mm_feat)


def main():
    st.title('TP — Détection cancer pulmonaire — Démo de prédiction')
    st.sidebar.title('Options')
    models = load_models()
    st.sidebar.write('Modèles chargés:')
    for k, v in models.items():
        status = 'OK' if v is not None else 'absent'
        st.sidebar.write(f'{k}: {status}')

    tab_input = st.file_uploader('Charger une ligne CSV (1 ligne) pour la prédiction tabulaire', type=['csv'])
    if tab_input is not None and models['tab'] is not None:
        df = pd.read_csv(tab_input)
        if df.shape[0] > 1:
            st.warning('Le fichier contient plus d\'une ligne; seule la première sera utilisée')
        row = df.iloc[[0]]
        pred = predict_tabular(models['tab'], row)
        st.write('Prediction (tabulaire):', pred.tolist())

    img = st.file_uploader('Uploader une image thoracique', type=['png','jpg','jpeg'])
    if img is not None and models['image'] is not None:
        from PIL import Image
        pil = Image.open(img)
        st.image(pil, caption='Image uploadée', use_column_width=True)
        arr = preprocess_image(pil)
        feat = extract_hog_lbp_features(arr).reshape(1, -1)
        pred_img = models['image'].predict(feat)
        st.write('Prediction (image-only):', pred_img.tolist())

    st.write('---')
    st.write('Note: modèle multimodal nécessite d\'avoir le modèle tabulaire et image entraînés.')


if __name__ == '__main__':
    main()
