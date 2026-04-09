"""FastAPI app for serving predictions (Partie 4 - API).
Endpoints:
- POST /predict_tabular  JSON row -> prediction
- POST /predict_image    file upload -> prediction
- POST /predict_multimodal  multipart (image file + model1_probas json) -> prediction
"""
import sys
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import numpy as np
import joblib

# ensure project root on path
_HERE = Path(__file__).resolve()
_ROOT = str(_HERE.parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.partie1.model import load_model as load_model_tab
from src.partie2.model_sklearn import load_model as load_model_image
from src.partie2.multimodal import load_model as load_model_mm
from src.partie2.preprocess import preprocess_image, extract_hog_lbp_features

app = FastAPI(title='TP Cancer Pulmonaire - API')


class TabularRow(BaseModel):
    data: dict


def load_models(models_dir='models'):
    md = Path(models_dir)
    models = {'tab': None, 'image': None, 'multimodal': None}
    try:
        p = md / 'partie1_rf.pkl'
        if p.exists():
            models['tab'] = load_model_tab(str(p))
    except Exception:
        models['tab'] = None
    try:
        p = md / 'partie2_image_rf.pkl'
        if p.exists():
            models['image'] = load_model_image(str(p))
    except Exception:
        models['image'] = None
    try:
        p = md / 'partie2_multimodal.pkl'
        if p.exists():
            models['multimodal'] = load_model_mm(str(p))
    except Exception:
        models['multimodal'] = None
    return models


@app.on_event('startup')
def startup_event():
    app.state.models = load_models()


@app.post('/predict_tabular')
def predict_tabular(row: TabularRow):
    model = app.state.models.get('tab')
    if model is None:
        raise HTTPException(status_code=503, detail='Modèle tabulaire non disponible')
    import pandas as pd
    df = pd.DataFrame([row.data])
    try:
        preds = model.predict(df)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    return JSONResponse({'prediction': preds.tolist()})


@app.post('/predict_image')
async def predict_image(file: UploadFile = File(...)):
    model = app.state.models.get('image')
    if model is None:
        raise HTTPException(status_code=503, detail='Modèle image non disponible')
    contents = await file.read()
    from PIL import Image
    try:
        img = Image.open(Path(file.filename))
    except Exception:
        # fallback: open from bytes
        from io import BytesIO
        img = Image.open(BytesIO(contents))
    arr = preprocess_image(img)
    feat = extract_hog_lbp_features(arr).reshape(1, -1)
    preds = model.predict(feat)
    return JSONResponse({'prediction': preds.tolist()})


@app.post('/predict_multimodal')
async def predict_multimodal(file: UploadFile = File(...), model1_probas: str = Form(...)):
    # model1_probas expected json string of list
    model = app.state.models.get('multimodal')
    if model is None:
        raise HTTPException(status_code=503, detail='Modèle multimodal non disponible')
    from PIL import Image
    from io import BytesIO
    import json
    contents = await file.read()
    img = Image.open(BytesIO(contents))
    arr = preprocess_image(img)
    img_feat = extract_hog_lbp_features(arr).reshape(1, -1)
    try:
        probas = np.asarray(json.loads(model1_probas))
    except Exception as e:
        raise HTTPException(status_code=400, detail='model1_probas invalide: ' + str(e))
    if probas.ndim == 1:
        probas = probas.reshape(1, -1)
    X_mm = np.hstack([img_feat, probas])
    preds = model.predict(X_mm)
    return JSONResponse({'prediction': preds.tolist()})
