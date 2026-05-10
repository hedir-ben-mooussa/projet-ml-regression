# 🏠 Prédiction du Prix des Maisons - Machine Learning

Projet de Machine Learning pour prédire le prix de vente de maisons en utilisant le dataset **House Prices** de Kaggle.

## 📋 Description

Ce projet met en pratique les concepts fondamentaux du Machine Learning à travers la résolution d'un problème de **régression**. 

L'objectif est de prédire le prix de vente d'une maison à partir de ses caractéristiques (surface, qualité, année de construction, etc.).

## 🎯 Objectifs

- Construire un pipeline de Machine Learning complet
- Tester plusieurs modèles de régression
- Optimiser les hyperparamètres avec **GridSearch**
- Comparer les performances avec différentes métriques
- Créer une application web pour démontrer le modèle

## 📊 Dataset

- **Source** : [Kaggle - House Prices](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)
- **Taille** : 1460 maisons × 81 caractéristiques
- **Variable cible** : `SalePrice` (prix de vente en $)

## 🛠️ Technologies utilisées

- Python 3.12
- Pandas, NumPy
- Scikit-learn
- Matplotlib, Seaborn
- Streamlit (application web)
- Jupyter Notebook

## 🤖 Modèles testés

1. **Linear Regression** (modèle linéaire)
2. **Ridge** (régression avec régularisation L2)
3. **Lasso** (régression avec régularisation L1)
4. **Decision Tree** (arbre de décision)
5. **Random Forest** (forêt aléatoire)
6. **Gradient Boosting** (boosting)

## 📈 Métriques d'évaluation

- **RMSE** (Root Mean Squared Error)
- **MAE** (Mean Absolute Error)
- **R²** (Coefficient de détermination)

## 📁 Structure du projet

\`\`\`
projet_ml_regression/
├── data/                    # Données (train.csv, test.csv)
├── notebooks/               # Notebook principal
│   └── regression_projet.ipynb
├── models/                  # Modèles sauvegardés
├── images/                  # Graphiques générés
├── app/                     # Application Streamlit
│   └── app.py
├── presentation/            # Slides de présentation
├── requirements.txt         # Bibliothèques nécessaires
└── README.md
\`\`\`

## 🚀 Installation et utilisation

### 1. Cloner le repository
\`\`\`bash
git clone https://github.com/TON_USERNAME/projet_ml_regression.git
cd projet_ml_regression
\`\`\`

### 2. Installer les dépendances
\`\`\`bash
pip install -r requirements.txt
\`\`\`

### 3. Lancer le notebook
\`\`\`bash
python -m jupyter notebook notebooks/regression_projet.ipynb
\`\`\`

### 4. Lancer l'application web
\`\`\`bash
cd app
python -m streamlit run app.py
\`\`\`



## 📝 Licence

Projet réalisé dans le cadre du module Machine Learning.