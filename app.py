# TP Streamlit et Machine Learning - Bank Marketing
# Exécution : streamlit run app.py

import os
import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix


st.markdown("""
<style>
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #FFC2DD, #FF8CC6);
}
h1, h2, h3 {
    color: #E0218A;
    font-family: 'Comic Sans MS', 'Segoe Print', cursive;
}
.stButton button, .stFormSubmitButton button {
    background-color: #FF4FA3;
    color: white;
    border-radius: 25px;
    border: none;
    font-weight: bold;
}
.stButton button:hover, .stFormSubmitButton button:hover {
    background-color: #E0218A;
    color: white;
}
[data-testid="stMetricValue"] {
    color: #E0218A;
}
</style>
""", unsafe_allow_html=True)


px.defaults.color_discrete_sequence = ["#FF4FA3", "#FFB6D9", "#C2185B", "#F8BBD0", "#AD1457"]
px.defaults.color_continuous_scale = "RdPu"


num_cols = ["age", "balance"]                                  # variables numériques
cat_cols = ["job", "marital", "education", "housing", "loan"]  # variables catégorielles
features = num_cols + cat_cols                                 # les 7 variables explicatives

# ---------------------------------------------------------------
# Chargement des données (séparateur = point-virgule)
# ---------------------------------------------------------------
fichier = st.sidebar.file_uploader("Charger un autre fichier CSV", type="csv")
if fichier is not None:
    df = pd.read_csv(fichier, sep=";")
else:
    # on cherche bank-full.csv dans le dossier data/ ou à côté de app.py
    dossier = os.path.dirname(os.path.abspath(__file__))
    chemin1 = os.path.join(dossier, "data", "bank-full.csv")
    chemin2 = os.path.join(dossier, "bank-full.csv")
    if os.path.exists(chemin1):
        df = pd.read_csv(chemin1, sep=";")
    elif os.path.exists(chemin2):
        df = pd.read_csv(chemin2, sep=";")
    else:
        st.error("Fichier bank-full.csv introuvable. Mettez-le dans le dossier data/ "
                 "à côté de app.py, ou chargez-le avec le bouton à gauche.")
        st.stop()

df = df[features + ["y"]]   # on garde les 8 variables du TP

# ---------------------------------------------------------------
# Préparation des données (exercice 4)
# ---------------------------------------------------------------
X = df[features]                       # variables explicatives
y = df["y"].map({"no": 0, "yes": 1})   # cible : no -> 0 , yes -> 1

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# on garde les modèles entraînés quand on change de page
if "modeles" not in st.session_state:
    st.session_state["modeles"] = {}

# ---------------------------------------------------------------
# Menu latéral (exercice 1)
# ---------------------------------------------------------------
st.sidebar.title("🎀 Menu principal")
page = st.sidebar.radio("Pages", ["Accueil", "Données", "Visualisation",
                                  "Apprentissage", "Évaluation", "Prédiction"])

# ---------------------------------------------------------------
# Page Accueil
# ---------------------------------------------------------------
if page == "Accueil":
    st.title("💖 Bank Marketing - Machine Learning")
    st.header("Machine Learning Dashboard")
    st.write("Bienvenue dans l'application 🌸")

    col1, col2 = st.columns(2)
    col1.metric("Clients", len(df))
    col2.metric("Variables retenues", df.shape[1])

    st.markdown("""
Cette application permet d'**analyser** les données bancaires, de faire des **graphiques**,
d'**entraîner** des modèles et de **prédire** si un client va souscrire à un dépôt à terme.

Utilisez le **menu à gauche** pour changer de page.
""")

# ---------------------------------------------------------------
# Page Données (exercice 2)
# ---------------------------------------------------------------
elif page == "Données":
    st.title("🎀 Données")

    st.subheader("Les 10 premières lignes")
    st.dataframe(df.head(10))

    col1, col2, col3 = st.columns(3)
    col1.metric("Nombre de lignes", df.shape[0])
    col2.metric("Nombre de colonnes", df.shape[1])
    col3.metric("Taux de souscription", f"{(df['y'] == 'yes').mean() * 100:.2f}%")

    st.subheader("Statistiques descriptives")
    st.dataframe(df.describe())

    st.subheader("Valeurs manquantes")
    st.dataframe(df.isnull().sum())

    st.subheader("Filtre sur l'âge")
    age_min, age_max = st.slider("Âge des clients", 18, 95, (25, 60))
    df_filtre = df[(df["age"] >= age_min) & (df["age"] <= age_max)]
    st.write(f"Nombre de clients entre {age_min} et {age_max} ans : {len(df_filtre)}")
    st.dataframe(df_filtre)

# ---------------------------------------------------------------
# Page Visualisation (exercice 3)
# ---------------------------------------------------------------
elif page == "Visualisation":
    st.title("🌸 Visualisation")

    # 1. distribution des souscriptions
    fig1 = px.pie(df, names="y", title="Distribution des souscriptions")
    st.plotly_chart(fig1)

    # 2. distribution de l'âge
    fig2 = px.histogram(df, x="age", nbins=40, title="Distribution de l'âge des clients")
    st.plotly_chart(fig2)

    # 3. taux de souscription par profession (yes -> 1 , no -> 0)
    df_temp = df.copy()
    df_temp["souscrit"] = df_temp["y"].map({"no": 0, "yes": 1})
    taux = df_temp.groupby("job")["souscrit"].mean() * 100
    taux = taux.sort_values(ascending=False).reset_index()
    fig3 = px.bar(taux, x="job", y="souscrit", title="Taux de souscription par profession (%)",
                  labels={"souscrit": "Taux (%)", "job": "Profession"})
    st.plotly_chart(fig3)

    # 4. solde bancaire selon la souscription
    fig4 = px.box(df, x="y", y="balance", title="Solde bancaire selon la souscription")
    fig4.update_yaxes(range=[-2000, 10000])   # zoom : les valeurs extrêmes écrasent le graphique
    st.plotly_chart(fig4)

# ---------------------------------------------------------------
# Page Apprentissage (exercice 5)
# ---------------------------------------------------------------
elif page == "Apprentissage":
    st.title("💕 Apprentissage")
    st.write(f"Données d'entraînement : {len(X_train)} lignes , données de test : {len(X_test)} lignes")

    nom = st.selectbox("Algorithme", ["Logistic Regression", "Decision Tree", "Random Forest"])

    # chaque modèle a son hyperparamètre
    if nom == "Logistic Regression":
        C = st.slider("C", 0.01, 10.0, 1.0)
        modele = LogisticRegression(C=C, max_iter=1000)
    elif nom == "Decision Tree":
        max_depth = st.slider("max_depth", 1, 30, 5)
        modele = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
    else:
        n_estimators = st.slider("Nombre d'arbres", 10, 500, 100, step=10)
        modele = RandomForestClassifier(n_estimators=n_estimators, random_state=42)

    if st.button("Entraîner le modèle"):
        with st.spinner("Entraînement en cours..."):
            # normalisation des numériques + encodage des catégorielles
            preprocessing = ColumnTransformer([
                ("num", StandardScaler(), num_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ])
            # le Pipeline associe le prétraitement et le modèle
            pipeline = Pipeline([("preprocessing", preprocessing), ("model", modele)])
            pipeline.fit(X_train, y_train)   # prétraitement ajusté seulement sur le train
            st.session_state["modeles"][nom] = pipeline
        st.success(f"Modèle {nom} entraîné ! 💖")

    st.write("Modèles déjà entraînés :", ", ".join(st.session_state["modeles"].keys()))

# ---------------------------------------------------------------
# Page Évaluation (exercice 6)
# ---------------------------------------------------------------
elif page == "Évaluation":
    st.title("🦄 Évaluation")

    if len(st.session_state["modeles"]) == 0:
        st.warning("Entraînez d'abord un modèle dans la page Apprentissage.")
    else:
        resultats = []
        for nom, pipeline in st.session_state["modeles"].items():
            y_pred = pipeline.predict(X_test)
            resultats.append({
                "Modèle": nom,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred, zero_division=0),
                "Recall": recall_score(y_test, y_pred, zero_division=0),
                "F1-score": f1_score(y_test, y_pred, zero_division=0),
            })
        df_resultats = pd.DataFrame(resultats)

        st.subheader("Métriques sur les données de test")
        st.dataframe(df_resultats)

        st.subheader("Matrice de confusion")
        choix = st.selectbox("Modèle", list(st.session_state["modeles"].keys()))
        y_pred = st.session_state["modeles"][choix].predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        fig_cm = px.imshow(cm, text_auto=True, x=["Prédit no", "Prédit yes"],
                           y=["Réel no", "Réel yes"], title=f"Matrice de confusion - {choix}")
        st.plotly_chart(fig_cm)

        st.subheader("Comparaison des modèles")
        df_long = df_resultats.melt(id_vars="Modèle", var_name="Métrique", value_name="Score")
        fig_comp = px.bar(df_long, x="Métrique", y="Score", color="Modèle", barmode="group")
        st.plotly_chart(fig_comp)

# ---------------------------------------------------------------
# Page Prédiction (exercice 7)
# ---------------------------------------------------------------
else:
    st.title("🔮 Prédiction bancaire")

    if len(st.session_state["modeles"]) == 0:
        st.warning("Entraînez d'abord un modèle dans la page Apprentissage.")
    else:
        choix = st.selectbox("Modèle utilisé", list(st.session_state["modeles"].keys()))

        with st.form("client"):
            age = st.number_input("Âge", min_value=18, max_value=95, value=35)
            job = st.selectbox("Profession", sorted(df["job"].unique()))
            marital = st.selectbox("Situation matrimoniale", sorted(df["marital"].unique()))
            education = st.selectbox("Niveau d'études", sorted(df["education"].unique()))
            balance = st.number_input("Solde bancaire", value=2500)
            housing = st.selectbox("Crédit immobilier", ["no", "yes"])
            loan = st.selectbox("Prêt personnel", ["no", "yes"])
            valide = st.form_submit_button("Prédire 💖")

        if valide:
            # DataFrame avec les mêmes colonnes que les données d'entraînement
            client = pd.DataFrame([{
                "age": age, "balance": balance, "job": job, "marital": marital,
                "education": education, "housing": housing, "loan": loan,
            }])
            pipeline = st.session_state["modeles"][choix]
            classe = pipeline.predict(client)[0]
            proba = pipeline.predict_proba(client)[0][1]   # probabilité de "yes"

            if classe == 1:
                st.success("Souscription : Oui 🎉")
            else:
                st.error("Souscription : Non")
            st.metric("Probabilité de souscription", f"{proba * 100:.1f} %")
