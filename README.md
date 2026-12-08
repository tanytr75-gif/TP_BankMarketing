# TP Streamlit et Machine Learning - Bank Marketing

Application Streamlit pour analyser les données Bank Marketing et prédire
si un client va souscrire à un dépôt à terme.

## Lancer l'application

```
pip install -r requirements.txt
streamlit run app.py
```

## Données

Fichier bank-full.csv (UCI Machine Learning Repository), placé dans le dossier data/.
Lien : https://archive.ics.uci.edu/dataset/222/bank+marketing

## Pages

- Accueil : présentation
- Données : 10 premières lignes, dimensions, statistiques, valeurs manquantes, filtre sur l'âge
- Visualisation : 4 graphiques Plotly
- Apprentissage : Régression logistique, Arbre de décision, Forêt aléatoire
- Évaluation : Accuracy, Precision, Recall, F1-score, matrice de confusion, comparaison
- Prédiction : formulaire pour un nouveau client
