# TP Noté — Détection du cancer pulmonaire

Ce dépôt contient une solution complète pour le TP : prétraitement tabulaire, modèle tabulaire (Partie 1), modèle image-only et multimodal (Partie 2), EDA (Partie 0), tests et scripts d'évaluation.

Commandes principales (exemples rapides) :

1) Installer les dépendances :

```bash
pip install -r requirements.txt
```

2) Exécuter l'EDA (Partie 0) :

```bash
python scripts/eda_partie0.py --data patients_cancer_poumon.csv --out outputs/partie0_report.txt
```

3) Entraîner Modèle tabulaire (Partie 1) — quick mode :

```bash
python scripts/train_partie1.py --data patients_cancer_poumon.csv --target risque_malignite --out models/partie1_rf.pkl --quick
```

4) Entraîner modèle image-only (Partie 2) — quick mode :

```bash
python scripts/train_partie2_image_only.py --data patients_cancer_poumon.csv --images_dir jsrt_subset --out models/partie2_image_rf.pkl --quick
```

5) Entraîner modèle multimodal (fusion) :

```bash
python scripts/train_partie2_multimodal.py --data patients_cancer_poumon.csv --images_dir jsrt_subset --model1 models/partie1_rf.pkl --out models/partie2_multimodal.pkl --quick
```

6) Évaluer (exemples) :

```bash
python scripts/evaluate_partie1.py --model models/partie1_rf.pkl --test outputs/partie1_test.csv
python scripts/evaluate_partie2.py --model models/partie2_image_rf.pkl --test_csv outputs/partie1_test.csv --images_dir jsrt_subset
```

7) Lancer les tests unitaires :

```bash
pytest -q
```

Notes :
- Les scripts ont un mode `--quick` pour développement (réduit le nombre d'estimators / taille).
- Les modèles sont sauvegardés dans `models/`.

8) Lancer l'application de démonstration Streamlit (local) :

```bash
streamlit run app/streamlit_app.py
```

Ou utiliser le script Windows inclus :

```bash
scripts\run_api.bat
```

9) Docker (optionnel) :

```bash
docker build -t tp_cancer .
docker run -p 8501:8501 tp_cancer
```
