"""Fusion multimodale : combine probabilités du Modèle1 avec features image.
Renvoie pipeline entraîné et fonctions utilitaires.
"""
from typing import Tuple
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42


def build_multimodal_pipeline(quick: bool = True, random_state: int = RANDOM_STATE) -> Pipeline:
    n_estimators = 50 if quick else 200
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', RandomForestClassifier(n_estimators=n_estimators, random_state=random_state, n_jobs=-1))
    ])
    return pipe


def assemble_multimodal_features(image_feats: np.ndarray, model1_probas: np.ndarray) -> np.ndarray:
    # model1_probas shape: (n_samples, n_classes)
    # concatenate along feature axis
    return np.hstack([image_feats, model1_probas])


def train_multimodal(pipeline: Pipeline, X: np.ndarray, y: np.ndarray):
    pipeline.fit(X, y)
    return pipeline


def save_model(model, path: str):
    joblib.dump(model, path)


def load_model(path: str):
    return joblib.load(path)
