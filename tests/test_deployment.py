import os
from app import streamlit_app


def test_load_models_returns_dict():
    models = streamlit_app.load_models(models_dir='models')
    assert isinstance(models, dict)
    # keys exist
    assert set(models.keys()) >= {'tab', 'image', 'multimodal'}


def test_predict_tabular_missing_model_raises():
    try:
        streamlit_app.predict_tabular(None, None)
        raised = False
    except RuntimeError:
        raised = True
    assert raised
