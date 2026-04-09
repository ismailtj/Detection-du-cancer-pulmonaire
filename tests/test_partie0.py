import os
from src.partie0.preprocess import load_data, get_summary


def test_load_data_exists_and_not_empty():
    path = os.path.join(os.getcwd(), 'patients_cancer_poumon.csv')
    assert os.path.exists(path), f"Le fichier de données est introuvable: {path}"
    df = load_data(path)
    assert df.shape[0] > 0
    assert df.shape[1] > 0


def test_get_summary_structure():
    path = os.path.join(os.getcwd(), 'patients_cancer_poumon.csv')
    df = load_data(path)
    summary = get_summary(df)
    assert 'dtypes' in summary and 'missing' in summary and 'describe' in summary
