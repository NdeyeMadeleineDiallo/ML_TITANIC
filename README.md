# ML_TITANIC

Projet complet de Data Science et Machine Learning sur le dataset Titanic.

## Objectif
Construire, comparer, optimiser et déployer plusieurs modèles de classification pour prédire la survie des passagers du Titanic.

## Contenu du projet
- Exploration des données
- Visualisation
- Préparation des données
- Modélisation avec 8 algorithmes
- Analyse du surapprentissage
- Validation croisée
- Grid Search CV
- Ensemble Learning
- MLOps : sauvegarde, API Flask, interface Streamlit, monitoring, réentraînement

## Modèles testés
- Régression Logistique
- KNN
- Arbre de décision
- Random Forest
- Gradient Boosting
- SVM
- Naive Bayes
- XGBoost

## Fichiers principaux
- `Titanic.ipynb` : notebook principal du projet
- `train.csv` : base de données
- `app.py` : API Flask pour le déploiement
- `streamlit_app.py` : interface utilisateur Streamlit
- `pipeline_titanic_v1.pkl` : pipeline sauvegardé

## Lancer le projet localement

### 1. Créer et activer l’environnement virtuel
```bash
python -m venv .venv
.venv\Scripts\activate
````

### 2. Installer les dépendances

```bash
pip install pandas numpy scikit-learn plotly xgboost flask streamlit joblib
```

### 3. Lancer l’API Flask

```bash
python app.py
```

### 4. Lancer l’interface Streamlit

```bash
streamlit run streamlit_app.py
```

## Résultat

Le projet montre comment passer d’une simple analyse exploratoire à un modèle déployé et exploitable en conditions réelles.

## Auteur

Ndeye Madeleine DIALLO - M2 ISM CDSD

````

