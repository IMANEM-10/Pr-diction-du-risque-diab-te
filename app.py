import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

# Configuration de la page Streamlit
st.set_page_config(
    page_title="Prédiction du Risque de Diabète",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Chargement de styles CSS personnalisés pour une esthétique moderne (Glassmorphism & Gradients)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .main-title {
        background: linear-gradient(135deg, #FF4B4B 0%, #FF8F8F 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
    }
    
    .sub-title {
        font-size: 1.2rem;
        color: #555555;
        margin-bottom: 2rem;
    }
    
    .medical-disclaimer {
        background-color: #FFF3CD;
        border-left: 6px solid #FFA000;
        padding: 1rem;
        border-radius: 8px;
        color: #856404;
        font-weight: 500;
        margin-bottom: 2rem;
    }
    
    .card-low-risk {
        background: rgba(230, 247, 237, 0.95);
        border-left: 8px solid #2ecc71;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 8px 32px 0 rgba(46, 204, 113, 0.1);
        margin-top: 1rem;
    }
    
    .card-high-risk {
        background: rgba(253, 237, 237, 0.95);
        border-left: 8px solid #e74c3c;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 8px 32px 0 rgba(231, 76, 60, 0.1);
        margin-top: 1rem;
    }
    
    .result-title {
        font-size: 1.8rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    
    .result-proba {
        font-size: 1.3rem;
        font-weight: 600;
        color: #333333;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- Chargement des ressources -----------------

@st.cache_data
def load_data(filepath):
    """Charge le dataset original pour la section d'exploration."""
    if os.path.exists(filepath):
        return pd.read_csv(filepath)
    return None

@st.cache_resource
def load_models_and_medians():
    """Charge les modèles entraînés et les médianes de prétraitement."""
    try:
        best_model = joblib.load('models/best_model.pkl')
        dt_model = joblib.load('models/decision_tree_model.pkl')
        rf_model = joblib.load('models/random_forest_model.pkl')
        medians = joblib.load('models/medians.pkl')
        return best_model, dt_model, rf_model, medians
    except Exception as e:
        st.error(f"Erreur lors du chargement des modèles : {e}")
        return None, None, None, None

# Chargement effectif des données et modèles
df_raw = load_data('diabetes.csv')
best_model, dt_model, rf_model, medians = load_models_and_medians()

# ----------------- Interface Principale -----------------

st.markdown('<div class="main-title">🩺 Prédiction du Risque de Diabète</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Application pédagogique d\'évaluation préventive basée sur l\'apprentissage automatique</div>', unsafe_allow_html=True)

# Message pédagogique et médical
st.markdown("""
<div class="medical-disclaimer">
    <strong>⚠️ Avertissement médical important :</strong><br>
    Cette application est un outil pédagogique destiné à illustrer le fonctionnement des algorithmes de Machine Learning. 
    Les prédictions générées ne constituent pas un diagnostic médical et ne remplacent en aucun cas l'avis, le diagnostic ou le traitement d'un professionnel de santé. 
    Consultez toujours un médecin pour toute question relative à votre état de santé.
</div>
""", unsafe_allow_html=True)

# Vérifier si les modèles sont chargés
if best_model is None or medians is None:
    st.warning("⚠️ Les modèles entraînés n'ont pas été trouvés. Veuillez d'abord exécuter le script d'entraînement `train_model.py` pour générer les fichiers requis.")
else:
    # ----------------- Barre Latérale : Formulaire Saisie -----------------
    st.sidebar.header("📋 Mesures Cliniques du Patient")
    st.sidebar.write("Ajustez les curseurs ci-dessous avec les données cliniques :")

    # Création des sliders de saisie basés sur les plages réelles du dataset
    pregnancies = st.sidebar.slider("Grossesses (Pregnancies)", min_value=0, max_value=17, value=3, step=1)
    glucose = st.sidebar.slider("Glycémie (Glucose) - mg/dL", min_value=44, max_value=199, value=117, step=1)
    blood_pressure = st.sidebar.slider("Pression artérielle (BloodPressure) - mmHg", min_value=24, max_value=122, value=72, step=1)
    skin_thickness = st.sidebar.slider("Épaisseur du pli cutané (SkinThickness) - mm", min_value=7, max_value=99, value=29, step=1)
    insulin = st.sidebar.slider("Insuline (Insulin) - µU/mL", min_value=14, max_value=846, value=125, step=1)
    bmi = st.sidebar.slider("Indice de Masse Corporelle (BMI)", min_value=18.2, max_value=67.1, value=32.0, step=0.1)
    dpf = st.sidebar.slider("Indicateur d'Hérédité (DiabetesPedigreeFunction)", min_value=0.08, max_value=2.42, value=0.37, step=0.01)
    age = st.sidebar.slider("Âge (Age) - ans", min_value=21, max_value=81, value=29, step=1)

    # ----------------- Section de Prédiction -----------------
    st.header("🔍 Résultats de l'Évaluation")

    # Préparer le vecteur de caractéristiques pour la prédiction
    input_data = pd.DataFrame([[
        pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age
    ]], columns=['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'])

    # Bouton de prédiction
    if st.button("🚀 Prédire le risque", type="primary"):
        # Faire la prédiction
        pred = best_model.predict(input_data)[0]
        proba = best_model.predict_proba(input_data)[0][1] * 100

        # Affichage dynamique en fonction de la classe prédite
        if pred == 1:
            st.markdown(f"""
            <div class="card-high-risk">
                <div class="result-title">🔴 Risque Élevé de Diabète Détecté</div>
                <div class="result-proba">Probabilité estimée : {proba:.1f}%</div>
                <p style="margin-top: 1rem; color: #333;">
                    Les mesures cliniques indiquent des facteurs de risque comparables à ceux des patients diabétiques de notre base historique.
                    <strong>Recommandation :</strong> Nous vous suggérons vivement de consulter un médecin pour effectuer des examens complémentaires (comme un test d'hémoglobine glyquée HbA1c).
                </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="card-low-risk">
                <div class="result-title">🟢 Risque Faible Détecté</div>
                <div class="result-proba">Probabilité estimée : {proba:.1f}%</div>
                <p style="margin-top: 1rem; color: #333;">
                    Les mesures cliniques fournies indiquent une probabilité faible de risque de diabète à ce stade.
                    <strong>Conseil :</strong> Continuez à maintenir une alimentation saine, une activité physique régulière et à faire vos bilans de santé annuels préconisés.
                </p>
            </div>
            """, unsafe_allow_html=True)

# ----------------- Section Exploration des Données -----------------
st.write("---")
st.header("📊 Exploration & Analyse des Données")

tabs = st.tabs(["📊 Données globales", "📈 Importance des Variables", "🌳 Arbre de Décision"])

# Onglet 1 : Aperçu global du Dataset
with tabs[0]:
    if df_raw is not None:
        st.subheader("Aperçu du Dataset original (diabetes.csv)")
        st.dataframe(df_raw.head(10), use_container_width=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Statistiques descriptives")
            st.dataframe(df_raw.describe(), use_container_width=True)
            
        with col2:
            st.subheader("Répartition des classes (Outcome)")
            # Graphique de répartition de la variable Outcome
            fig, ax = plt.subplots(figsize=(6, 4))
            counts = df_raw['Outcome'].value_counts()
            bars = ax.bar(['Non Diabétique (0)', 'Risque Diabétique (1)'], counts, color=['#2ecc71', '#e74c3c'], width=0.5)
            ax.set_ylabel("Nombre de patients")
            ax.set_title("Répartition des patients dans le dataset")
            
            # Ajouter les étiquettes de valeur sur les barres
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height}',
                            xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 3),  # 3 points de décalage vertical
                            textcoords="offset points",
                            ha='center', va='bottom')
            
            st.pyplot(fig)
    else:
        st.warning("Impossible de charger les données historiques `diabetes.csv`.")

# Onglet 2 : Importance des variables
with tabs[1]:
    if rf_model is not None:
        st.subheader("Importance des variables cliniques (Random Forest)")
        st.write("Ce graphique montre la contribution relative de chaque mesure clinique dans la prédiction finale effectuée par la Forêt Aléatoire.")
        
        # Récupérer l'importance des variables
        importances = rf_model.feature_importances_
        feature_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
        indices = np.argsort(importances)
        
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(range(len(indices)), importances[indices], color='#3498db', align='center')
        ax.set_yticks(range(len(indices)))
        ax.set_yticklabels([feature_names[i] for i in indices])
        ax.set_xlabel("Importance Relative")
        ax.set_title("Classement de l'importance des caractéristiques cliniques")
        
        st.pyplot(fig)
    else:
        st.warning("Le modèle Random Forest n'est pas chargé pour afficher l'importance des variables.")

# Onglet 3 : Structure de l'Arbre de Décision
with tabs[2]:
    if dt_model is not None:
        st.subheader("Visualisation de l'Arbre de Décision")
        st.write("Cet arbre illustre le processus logique de découpage des données par le modèle Decision Tree (profondeur max = 4) pour classer le risque du patient.")
        
        feature_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
        class_names = ['Non Diabétique', 'Risque Diabétique']
        
        # Tracer l'arbre de décision
        fig, ax = plt.subplots(figsize=(18, 10))
        plot_tree(
            dt_model,
            feature_names=feature_names,
            class_names=class_names,
            filled=True,
            rounded=True,
            fontsize=8,
            ax=ax,
            max_depth=3 # Afficher seulement jusqu'à la profondeur 3 pour la lisibilité
        )
        st.pyplot(fig)
    else:
        st.warning("Le modèle Decision Tree n'est pas chargé pour afficher l'arbre de décision.")
