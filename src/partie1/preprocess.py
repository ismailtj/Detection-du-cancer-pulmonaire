"""Prétraitement pour la Partie 1 (modèle tabulaire).
Fonctions : load_data, split_features_target, build_preprocessor
"""
from typing import Tuple, List
import pandas as pd
from sklearn.model_selection import train_test_split


def load_data(path: str) -> pd.DataFrame:
    """Charge le CSV en DataFrame pandas."""
    df = pd.read_csv(path)
    return df


def split_features_target(df: pd.DataFrame, target: str, test_size: float = 0.2, random_state: int = 42):
    """Sépare X et y et effectue un split stratifié si possible."""
    if target not in df.columns:
        raise ValueError(f"Colonne cible '{target}' introuvable dans le dataset")

    X = df.drop(columns=[target])
    y = df[target]

    # stratify si classification binaire/Multiclasse
    stratify = y if y.nunique() > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )
    return X_train, X_test, y_train, y_test


def get_column_types(df: pd.DataFrame):
    """Retourne listes de colonnes numériques et catégorielles."""
    num_cols = df.select_dtypes(include=['number']).columns.tolist()
    cat_cols = df.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
    return num_cols, cat_cols
