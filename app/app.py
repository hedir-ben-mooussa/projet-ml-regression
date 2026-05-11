# ============================================================
# APPLICATION WEB - PREDICTION DU PRIX DES MAISONS
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# --- Configuration de la page ---
st.set_page_config(
    page_title="Prediction Prix Maison",
    page_icon="🏠",
    layout="centered",
    initial_sidebar_state="collapsed"   # SIDEBAR FERMEE PAR DEFAUT
)

# --- Calculer le chemin vers les modeles ---
DOSSIER_APP = os.path.dirname(os.path.abspath(__file__))
DOSSIER_PROJET = os.path.dirname(DOSSIER_APP)
DOSSIER_MODELS = os.path.join(DOSSIER_PROJET, 'models')

# --- Charger le modele ---
@st.cache_resource
def charger_modele():
    chemin_modele = os.path.join(DOSSIER_MODELS, 'best_model.pkl')
    chemin_exemple = os.path.join(DOSSIER_MODELS, 'exemple_maison.pkl')
    
    if not os.path.exists(chemin_modele):
        st.error(f"❌ Fichier introuvable : {chemin_modele}")
        st.stop()
    
    if not os.path.exists(chemin_exemple):
        st.error(f"❌ Fichier introuvable : {chemin_exemple}")
        st.stop()
    
    modele = joblib.load(chemin_modele)
    exemple = joblib.load(chemin_exemple)
    return modele, exemple

modele, exemple_maison = charger_modele()

# --- Titre de l'application ---
st.title("🏠 Prediction du Prix d'une Maison")
st.write("Entrez les caracteristiques de la maison pour predire son prix")
st.write("---")

# --- Formulaire de saisie ---
st.header("Caracteristiques de la maison")

col1, col2 = st.columns(2)

with col1:
    surface = st.number_input(
        "Surface habitable (sq ft)",
        min_value=0,
        max_value=5000,
        value=0,            # VALEUR PAR DEFAUT = 0
        step=100
    )
    
    qualite = st.slider(
        "Qualite globale (1-10)",
        min_value=1,
        max_value=10,
        value=1             # VALEUR PAR DEFAUT = 1 (minimum)
    )
    
    annee = st.number_input(
        "Annee de construction",
        min_value=1900,
        max_value=2024,
        value=1900          # VALEUR PAR DEFAUT = minimum
    )
    
    chambres = st.number_input(
        "Nombre de chambres",
        min_value=0,
        max_value=8,
        value=0             # VALEUR PAR DEFAUT = 0
    )

with col2:
    garage = st.number_input(
        "Places de garage",
        min_value=0,
        max_value=4,
        value=0             # VALEUR PAR DEFAUT = 0
    )
    
    sous_sol = st.number_input(
        "Surface du sous-sol (sq ft)",
        min_value=0,
        max_value=3000,
        value=0,            # VALEUR PAR DEFAUT = 0
        step=100
    )
    
    sdb = st.number_input(
        "Salles de bain",
        min_value=0,
        max_value=5,
        value=0             # VALEUR PAR DEFAUT = 0
    )
    
    cuisine_qual = st.selectbox(
        "Qualite de la cuisine",
        options=["TA (Moyenne)", "Ex (Excellente)", "Gd (Bonne)", "Fa (Faible)"],
        index=0             # PREMIER CHOIX PAR DEFAUT
    )

st.write("---")

# --- Bouton de prediction ---
if st.button("PREDIRE LE PRIX", type="primary", use_container_width=True):
    
    # Verifier que les valeurs ne sont pas toutes a 0
    if surface == 0:
        st.warning("⚠️ Veuillez entrer une surface habitable")
    else:
        # Creer la maison a partir de l'exemple
        maison = exemple_maison.copy()
        
        # Mettre les valeurs saisies
        maison['GrLivArea'] = surface
        maison['OverallQual'] = qualite
        maison['YearBuilt'] = annee
        maison['BedroomAbvGr'] = chambres
        maison['GarageCars'] = garage
        maison['TotalBsmtSF'] = sous_sol
        maison['FullBath'] = sdb
        maison['KitchenQual'] = cuisine_qual.split(' ')[0]
        
        # Predire
        prediction_log = modele.predict(maison)
        prix_predit = np.expm1(prediction_log)[0]
        
        # Afficher le resultat
        st.write("---")
        st.success(f"## 💰 Prix predit : ${prix_predit:,.2f}")
        
        # Quelques informations
        st.info(f"""
        **Resume de la maison :**
        - Surface : {surface} sq ft
        - Qualite : {qualite}/10
        - Annee : {annee}
        - {chambres} chambres, {sdb} salles de bain
        - Garage : {garage} voitures
        - Sous-sol : {sous_sol} sq ft
        """)

st.write("---")
st.caption("Projet Machine Learning - Prediction prix immobilier")