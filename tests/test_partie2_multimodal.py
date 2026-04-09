import os
import joblib
import tempfile
import numpy as np
import pandas as pd

from src.partie2.preprocess import build_feature_matrix_from_paths
from src.partie2.multimodal import build_multimodal_pipeline, assemble_multimodal_features, train_multimodal, save_model, load_model


def test_multimodal_small_flow():
    # find two images
    base = os.path.join(os.getcwd(), 'jsrt_subset')
    imgs = []
    for root, dirs, files in os.walk(base):
        for f in files:
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                imgs.append(os.path.join(root, f))
            if len(imgs) >= 2:
                break
        if len(imgs) >= 2:
            break
    assert len(imgs) >= 1, 'Aucune image trouvée dans jsrt_subset'

    X_img = build_feature_matrix_from_paths(imgs[:2], size=(128,128))
    # fake model1 probabilities (2 samples, 3 classes)
    probas = np.zeros((X_img.shape[0], 3))
    probas[:,0] = 1.0

    X_mm = assemble_multimodal_features(X_img, probas)
    y = np.array([0,0][:X_img.shape[0]])

    pipeline = build_multimodal_pipeline(quick=True)
    model = train_multimodal(pipeline, X_mm, y)

    td = tempfile.mkdtemp()
    mpath = os.path.join(td, 'mm.pkl')
    save_model(model, mpath)
    loaded = load_model(mpath)
    preds = loaded.predict(X_mm)
    assert len(preds) == X_mm.shape[0]
