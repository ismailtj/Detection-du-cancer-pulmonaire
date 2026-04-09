import os
import tempfile
import joblib
import pandas as pd

from src.partie1.preprocess import load_data, split_features_target
from src.partie1.model import build_pipeline, train_model, save_model, load_model


def test_train_pipeline_and_save_load():
    path = os.path.join(os.getcwd(), 'patients_cancer_poumon.csv')
    df = load_data(path)
    # use small subset for speed
    df_small = df.sample(n=min(40, len(df)), random_state=42)
    X_train, X_test, y_train, y_test = split_features_target(df_small, 'risque_malignite', test_size=0.2, random_state=42)

    pipeline = build_pipeline(X_train, random_state=42, quick=True)
    model = train_model(pipeline, X_train, y_train, do_grid=False)

    # predict
    preds = model.predict(X_test)
    assert len(preds) == len(y_test)

    # save and load
    td = tempfile.mkdtemp()
    mpath = os.path.join(td, 'm.pkl')
    save_model(model, mpath)
    loaded = load_model(mpath)
    preds2 = loaded.predict(X_test)
    assert (preds == preds2).all()
