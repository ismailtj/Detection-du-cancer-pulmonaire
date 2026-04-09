"""Modèle scikit-learn pour la Partie 2 (image-only features).
Pipeline: feature extraction wrapper (precomputed) + RandomForest.
"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib


def build_image_pipeline(quick: bool = True, random_state: int = 42):
    n_estimators = 50 if quick else 200
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', RandomForestClassifier(n_estimators=n_estimators, random_state=random_state, n_jobs=-1))
    ])
    return pipe


def train_image_model(pipeline, X, y):
    pipeline.fit(X, y)
    return pipeline


def save_model(model, path: str):
    joblib.dump(model, path)


def load_model(path: str):
    return joblib.load(path)
