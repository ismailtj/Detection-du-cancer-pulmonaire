"""Pipeline et fonctions d'entraînement pour la Partie 1.
Utilise scikit-learn Pipeline + RandomForest.
"""
from typing import Tuple, Any
import numpy as np
import joblib

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

from src.partie1.preprocess import get_column_types


RANDOM_STATE = 42


def build_pipeline(df_X, random_state: int = RANDOM_STATE, quick: bool = True) -> Pipeline:
    num_cols, cat_cols = get_column_types(df_X)

    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])

    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('ohe', OneHotEncoder(handle_unknown='ignore')),
    ])

    preprocessor = ColumnTransformer([
        ('num', num_pipeline, num_cols),
        ('cat', cat_pipeline, cat_cols),
    ], remainder='drop')

    n_estimators = 50 if quick else 200
    clf = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state, n_jobs=-1)

    pipe = Pipeline([
        ('pre', preprocessor),
        ('clf', clf),
    ])

    return pipe


def train_model(pipeline: Pipeline, X, y, do_grid: bool = False) -> Any:
    """Entraîne la pipeline. Si do_grid True, réalise un petit GridSearchCV."""
    if do_grid:
        param_grid = {
            'clf__n_estimators': [50, 100],
            'clf__max_depth': [None, 10],
        }
        cv = GridSearchCV(pipeline, param_grid, cv=3, scoring='f1_weighted', n_jobs=-1)
        cv.fit(X, y)
        return cv
    else:
        pipeline.fit(X, y)
        return pipeline


def save_model(model, path: str):
    joblib.dump(model, path)


def load_model(path: str):
    return joblib.load(path)
