"""Prétraitement et fonctions utilitaires pour la Partie 0 (EDA).
Fichiers: src/partie0/preprocess.py
"""
from typing import Dict, Any, List
import pandas as pd


def load_data(path: str) -> pd.DataFrame:
    """Charge le CSV en DataFrame pandas. Lève FileNotFoundError si absent."""
    df = pd.read_csv(path)
    return df


def get_head(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    return df.head(n)


def get_summary(df: pd.DataFrame) -> Dict[str, Any]:
    dtypes = df.dtypes.apply(lambda x: str(x)).to_dict()
    missing = df.isnull().sum().to_dict()
    describe = df.describe(include='all')
    return {
        'dtypes': dtypes,
        'missing': missing,
        'describe': describe,
    }


def detect_candidate_targets(df: pd.DataFrame) -> List[str]:
    """Renvoie une liste de colonnes candidates comme cibles (heuristique)."""
    candidates = []
    preferred = ['risque_malignite', 'cancer_image', 'diagnostic_source', 'presence_nodule']
    for p in preferred:
        if p in df.columns:
            candidates.append(p)

    # ajout heuristique: colonnes ayant peu de modalités
    for col in df.columns:
        if col in candidates:
            continue
        try:
            nunique = df[col].nunique(dropna=True)
            if nunique <= 5:
                candidates.append(col)
        except Exception:
            continue

    return candidates
