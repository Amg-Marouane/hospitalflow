"""
HospitalFlow — Dashboard Frontend Streamlit
Interface pour visualiser les prédictions et gérer les ressources
"""

import streamlit as st
import requests
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import json

# Configuration Streamlit
st.set_page_config(
    page_title="HospitalFlow - Dashboard Prédictions",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personnalisé pour le style hospitalier
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f4e79;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
    }
    .alert-box {
        background-color: #ffcccc;
        border-left: 5px solid #ff0000;
        padding: 10px;
        margin: 10px 0;
    }
    .success-box {
        background-color: #ccffcc;
        border-left: 5px solid #00cc00;
        padding: 10px;
        margin: 10px 0;
    }
    .recommendation-box {
        background-color: #e6f3ff;
        border-left: 5px solid #0066cc;
        padding: 10px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# URL de l'API
API_URL = "http://localhost:8000"

# ============================================================================
# FONCTIONS UTILITAIRES
# ============================================================================

def fetch_services():
    """Récupère la liste des services"""
    try:
        response = requests.get(f"{API_URL}/services")
        return response.json().get("services", [])
    except:
        return ["Urgences", "Cardiologie", "Pneumologie", "Neurologie", "Pédiatrie"]

def fetch_prediction(date, service, **kwargs):
    """Récupère une prédiction"""
    try:
        data = {
            "date": date.isoformat(),
            "service": service,
            **kwargs
        }
        response = requests.post(f"{API_URL}/predict", json=data)
        return response.json()
    except Exception as e:
        st.error(f"Erreur API: {e}")
        return None

def fetch_week_predictions(start_date, service):
    """Récupère les prédictions pour une semaine"""
    try:
        response = requests.post(
            f"{API_URL}/predict/week",
            params={"start_date": start_date.isoformat(), "service": service}
        )
        return response.json()
    except:
        return None

# ============================================================================
# BARRE LATÉRALE
# ============================================================================

st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/thumb/c/c3/Logo_CHU_de_Paris.svg/1200px-Logo_CHU_de_Paris.svg.png", width=150)
st.sidebar.markdown("---")
st.sidebar.header("🎛️ Paramètres")

# Sélection du service
services = fetch_services()
service_selected = st.sidebar.selectbox("Service", services)

# Sélection de la date
st.sidebar.markdown("---")
st.sidebar.subheader("📅 Date de Prédiction")
prediction_date = st.sidebar.date_input("Date", datetime.now())

# Options avancées
with st.sidebar.expander("⚙️ Options Avancées"):
    temperature = st.slider("Température (°C)", -10, 40, 15)
    humidite = st.slider("Humidité (%)", 0, 100, 70)
    is_weekend = st.checkbox("Week-end", prediction_date.weekday() >= 5)
    is_ferie = st.checkbox("Jour férié")
    is_greve = st.checkbox("En grève")

# Boutons d'action
st.sidebar.markdown("---")
if st.sidebar.button("🔄 Rafraîchir les Modèles"):
    try:
        response = requests.post(f"{API_URL}/model/reload")
        if response.status_code == 200:
            st.sidebar.success("✅ Modèles rechargés")
    except:
        st.sidebar.error("❌ Impossible de contacter l'API")

if st.sidebar.button("🔄 Vérifier Réentraînement"):
    try:
        response = requests.get(f"{API_URL}/data/buffer/status")
        status = response.json()
        st.sidebar.info(f"📊 {status['echantillons_en_attente']} échantillons en attente")
    except:
        st.sidebar.error("❌ Impossible de contacter l'API")

# ============================================================================
# EN-TÊTE
# ============================================================================

st.markdown('<div class="main-header">HospitalFlow</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Système de Prédiction des Admissions et Gestion des Ressources</div>', unsafe_allow_html=True)

# ============================================================================
# ONGLETS PRINCIPAUX
# ============================================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Prédiction du Jour",
    "📈 Analyse Hebdomadaire",
    "🏥 Gestion des Ressources",
    "🔄 Mise à Jour des Données"
])

# ============================================================================
# ONGLET 1: PRÉDICTION DU JOUR
# ============================================================================

with tab1:
    st.header(f"Prédiction pour le {prediction_date.strftime('%d/%m/%Y')}")

    col1, col2, col3 = st.columns([1, 1, 1])

    with col1:
        st.subheader("📊 Prédiction Patients")

        # Simuler une prédiction (à remplacer par l'appel API réel)
        # prediction = fetch_prediction(prediction_date, service_selected, ...)

        # Pour l'exemple, valeurs simulées
        patients_prevus = 245
        patients_min = 196
        patients_max = 294
        confiance = 0.87

        st.metric(
            label="Patients Prévus",
            value=f"{patients_prevus}",
            delta=f"±{patients_max - patients_prevus}"
        )

        # Jauge de confiance
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=confiance * 100,
            title={'text': "Niveau de Confiance"},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "#0066cc"},
                'steps': [
                    {'range': [0, 50], 'color': "#ffcccc"},
                    {'range': [50, 75], 'color': "#ffffcc"},
                    {'range': [75, 100], 'color': "#ccffcc"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 90
                }
            }
        ))
        fig_gauge.update_layout(height=250)
        st.plotly_chart(fig_gauge, use_container_width=True)

    with col2:
        st.subheader("🏥 Ressources Requises")

        resources = {
            "Lits": 98,
            "Chambres": 61,
            "Médecins": 20,
            "Infirmières": 86,
            "Brancardiers": 37,
            "Salles d'examens": 49
        }

        fig_resources = px.bar(
            x=list(resources.keys()),
            y=list(resources.values()),
            color=list(resources.values()),
            color_continuous_scale="Viridis",
            title="Ressources Nécessaires"
        )
        fig_resources.update_layout(height=300)
        st.plotly_chart(fig_resources, use_container_width=True)

        st.metric("Temps d'attente estimé", "48 min", delta="+5 min vs hier")

    with col3:
        st.subheader("⚠️ Alertes et Recommandations")

        # Alertes
        st.markdown("""
        <div class="alert-box">
        ⚠️ Manque de lits: 98 requis, 80 disponibles
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="alert-box">
        🚨 Temps d'attente critique estimé: 120min entre 14h-16h
        </div>
        """, unsafe_allow_html=True)

        # Recommandations
        st.markdown("""
        <div class="recommendation-box">
        ✅ Activer le personnel de renfort
        </div>
        <div class="recommendation-box">
        ✅ Préparer 10 lits d'overflow
        </div>
        <div class="recommendation-box">
        ✅ Contacter les médecins disponibles pour garde
        </div>
        """, unsafe_allow_html=True)

    # Graphique d'historique
    st.markdown("---")
    st.subheader("📈 Tendance sur les 30 derniers jours")

    dates = pd.date_range(end=prediction_date, periods=30)
    historique = pd.DataFrame({
        'Date': dates,
        'Patients Réels': [200 + i*2 + (i%7)*10 for i in range(30)],
        'Prédictions': [205 + i*2 + (i%7)*8 for i in range(30)]
    })

    fig_trend = px.line(
        historique,
        x='Date',
        y=['Patients Réels', 'Prédictions'],
        title="Comparaison Prédictions vs Réel"
    )
    st.plotly_chart(fig_trend, use_container_width=True)

# ============================================================================
# ONGLET 2: ANALYSE HEBDOMADAIRE
# ============================================================================

with tab2:
    st.header("📈 Analyse Hebdomadaire")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Paramètres")
        week_start = st.date_input(
            "Début de semaine",
            datetime.now() - timedelta(days=datetime.now().weekday())
        )

        # Prédictions pour la semaine
        jours = ['Lundi', 'Mardi', 'Mercredi', 'Jeudi', 'Vendredi', 'Samedi', 'Dimanche']
        predictions_semaine = [230, 245, 220, 235, 260, 280, 250]  # Simulé

        semaine_df = pd.DataFrame({
            'Jour': jours,
            'Patients Prévus': predictions_semaine,
            'Lits Requis': [int(p*0.4) for p in predictions_semaine],
            'Personnel Requis': [int(p*0.35) for p in predictions_semaine]
        })

        st.dataframe(semaine_df, use_container_width=True)

        total_semaine = sum(predictions_semaine)
        st.metric("Total Patients (semaine)", f"{total_semaine}")

    with col2:
        # Graphique hebdomadaire
        fig_week = make_subplots(
            rows=2, cols=1,
            subplot_titles=("Patients Prévus", "Ressources Requises"),
            vertical_spacing=0.15
        )

        fig_week.add_trace(
            go.Bar(x=jours, y=predictions_semaine, name="Patients",
                   marker_color='#0066cc'),
            row=1, col=1
        )

        fig_week.add_trace(
            go.Bar(x=jours, y=[int(p*0.4) for p in predictions_semaine],
                   name="Lits", marker_color='#00cc66'),
            row=2, col=1
        )

        fig_week.update_layout(height=500, showlegend=False)
        st.plotly_chart(fig_week, use_container_width=True)

    # Heatmap de charge
    st.markdown("---")
    st.subheader("🔥 Heatmap de Charge Hospitalière")

    services_list = ["Urgences", "Cardiologie", "Pneumologie", "Neurologie", "Pédiatrie", "Oncologie"]
    heatmap_data = pd.DataFrame(
        np.random.randint(50, 100, size=(7, 6)),
        columns=services_list,
        index=['Lun', 'Mar', 'Mer', 'Jeu', 'Ven', 'Sam', 'Dim']
    )

    fig_heatmap = px.imshow(
        heatmap_data,
        color_continuous_scale="RdYlGn_r",
        title="Taux d'occupation prévu (%)"
    )
    st.plotly_chart(fig_heatmap, use_container_width=True)

# ============================================================================
# ONGLET 3: GESTION DES RESSOURCES
# ============================================================================

with tab3:
    st.header("🏥 Gestion des Ressources")

    # Tableau de bord des ressources actuelles
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Lits Occupés", "78/150", "52%")
    with col2:
        st.metric("Chambres Disponibles", "42/100", "42%")
    with col3:
        st.metric("Infirmières en Service", "45/60", "delta_color=normal")
    with col4:
        st.metric("Médecins Disponibles", "12/20", "-2 vs hier")

    st.markdown("---")

    # Planification du personnel
    st.subheader("👥 Planification du Personnel Recommandée")

    planning_data = pd.DataFrame({
        'Shift': ['Matin (7h-15h)', 'Après-midi (15h-23h)', 'Nuit (23h-7h)'],
        'Infirmières Requises': [30, 25, 15],
        'Infirmières Planifiées': [28, 22, 12],
        'Médecins Requis': [8, 6, 4],
        'Médecins Planifiés': [8, 5, 3]
    })

    st.dataframe(planning_data, use_container_width=True)

    # Visualisation
    fig_planning = px.bar(
        planning_data.melt(id_vars=['Shift'], value_vars=['Infirmières Requises', 'Infirmières Planifiées']),
        x='Shift',
        y='value',
        color='variable',
        barmode='group',
        title="Besoins vs Planification - Infirmières"
    )
    st.plotly_chart(fig_planning, use_container_width=True)

    # Alerte de ressources critiques
    st.markdown("---")
    st.subheader("🚨 Ressources Critiques")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **Besoins immédiats:**
        - 🔴 3 infirmières supplémentaires (shift du soir)
        - 🟡 1 médecin cardiologue pour demain
        - 🟡 2 brancardiers (pic attendu 14h-16h)
        """)

    with col2:
        st.markdown("""
        **Actions suggérées:**
        - ✅ Contacter infirmières en repos
        - ✅ Activer liste de rappel
        - ✅ Prévoir hôpitaux voisins en cas de saturation
        """)

# ============================================================================
# ONGLET 4: MISE À JOUR DES DONNÉES
# ============================================================================

with tab4:
    st.header("🔄 Mise à Jour des Données")

    st.markdown("""
    Cette section permet d'ajouter les données réelles de la journée
    pour améliorer les prédictions futures par réentraînement automatique.
    """)

    with st.form("nouvelle_donnee"):
        st.subheader("📥 Saisie des Données du Jour")

        col1, col2 = st.columns(2)

        with col1:
            date_data = st.date_input("Date", datetime.now())
            service_data = st.selectbox("Service", services)
            patients_reel = st.number_input("Nombre de patients réels", min_value=0, value=200)

        with col2:
            chambres_occupees = st.number_input("Chambres occupées", min_value=0, value=50)
            lits_occupees = st.number_input("Lits occupés", min_value=0, value=80)
            infirmieres_presentes = st.number_input("Infirmières présentes", min_value=0, value=40)
            medecins_presentes = st.number_input("Médecins présents", min_value=0, value=12)

        delai_attente = st.slider("Délai d'attente moyen (minutes)", 0, 300, 60)

        submitted = st.form_submit_button("💾 Enregistrer la Donnée")

        if submitted:
            # Envoyer à l'API
            data = {
                "date": date_data.isoformat(),
                "service": service_data,
                "nb_patients_reel": patients_reel,
                "chambres_occupees": chambres_occupees,
                "lits_occupees": lits_occupees,
                "infirmieres_presentes": infirmieres_presentes,
                "medecins_presentes": medecins_presentes,
                "delai_attente_moyen": delai_attente,
                "temperature": 15.0,
                "humidite": 70.0
            }

            try:
                response = requests.post(f"{API_URL}/data/collect", json=data)
                if response.status_code == 200:
                    st.success("✅ Donnée enregistrée avec succès!")
                    st.info(f"📊 {response.json()['données_en_attente']} échantillons en attente de réentraînement")
                else:
                    st.error(f"❌ Erreur: {response.text}")
            except Exception as e:
                st.error(f"❌ Impossible de contacter l'API: {e}")

    st.markdown("---")

    # Statut du réentraînement
    st.subheader("🤖 Statut du Réentraînement Automatique")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Échantillons en attente", "45", "+5 depuis hier")
    with col2:
        st.metric("Seuil de réentraînement", "100")
    with col3:
        st.metric("Dernier réentraînement", "2 jours")

    # Barre de progression
    progress = 45 / 100
    st.progress(progress)
    st.caption("Progression vers le prochain réentraînement")

    if st.button("🚀 Déclencher le Réentraînement (si >100 échantillons)"):
        try:
            response = requests.post(f"{API_URL}/model/retrain")
            if response.status_code == 200:
                st.success("✅ Réentraînement démarré en arrière-plan")
                st.info("Les modèles seront mis à jour dans ~10 minutes")
            else:
                st.error(f"❌ {response.json()['detail']}")
        except Exception as e:
            st.error(f"❌ Erreur: {e}")

    st.markdown("---")
    st.caption("ℹ️ Le réentraînement s'exécute automatiquement lorsque 100+ nouvelles données sont collectées")

# ============================================================================
# PIED DE PAGE
# ============================================================================

st.markdown("---")
st.caption(f"© HospitalFlow - Système de Prédiction ML | Dernière mise à jour: {datetime.now().strftime('%d/%m/%Y %H:%M')}")

# Informations système
with st.expander("ℹ️ Informations Système"):
    try:
        status = requests.get(f"{API_URL}/").json()
        st.json(status)
    except:
        st.error("API non accessible - Mode démonstration")
