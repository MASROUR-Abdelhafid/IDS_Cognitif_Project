import streamlit as st
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import random
from datetime import datetime

# Import des modules du projet
from models.cnn_moe import IDS_Hybrid_Model
from llm.explainer import LLM_Explainer

# Configuration de la page
st.set_page_config(page_title="IDS Cognitif Pro", page_icon="🛡️", layout="wide")

# Chemins
DATA_PATH = "data/raw/train_test_network.csv"
MODEL_PATH = "saved_models/ids_model.pth"
DEVICE = torch.device("cpu")

# --- FONCTIONS ---

@st.cache_resource
def load_model():
    model = IDS_Hybrid_Model(num_classes=2)
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        model.eval()
        return model
    except Exception as e:
        st.error(f"Erreur modèle : {e}")
        return None

@st.cache_resource
def load_explainer():
    return LLM_Explainer()

def get_random_sample():
    # Lecture optimisée
    df = pd.read_csv(DATA_PATH, nrows=50000) 
    random_idx = random.randint(0, len(df)-1)
    sample = df.iloc[random_idx]
    
    exclude = ['ts', 'src_ip', 'dst_ip', 'type', 'label']
    features = sample.drop(labels=[c for c in exclude if c in sample.index])
    
    true_label = sample['label'] if 'label' in sample else 0
    attack_type = sample['type'] if 'type' in sample else "normal"
    
    return features.values, true_label, attack_type, sample

def preprocess_for_viz(sample_values):
    sample_values = pd.to_numeric(sample_values, errors='coerce')
    sample_values = np.nan_to_num(sample_values)
    sample_norm = (sample_values - sample_values.min()) / (sample_values.max() - sample_values.min() + 1e-5)
    
    target_size = 49
    if len(sample_norm) < target_size:
        sample_norm = np.pad(sample_norm, (0, target_size - len(sample_norm)))
    else:
        sample_norm = sample_norm[:target_size]
        
    matrix_7x7 = sample_norm.reshape(7, 7)
    tensor_input = torch.tensor(matrix_7x7, dtype=torch.float32).reshape(1, 1, 7, 7)
    return matrix_7x7, tensor_input

# --- INTERFACE ---

# Initialisation de l'historique dans la session
if 'history' not in st.session_state:
    st.session_state.history = []

st.title("🛡️ IDS Cognitif")
st.markdown("Surveillance réseau temps réel avec **Deep Learning (CNN+MoE)** et **IA Explicative (LLM)**.")

col1, col2 = st.columns([1, 2])

with st.spinner("Initialisation des moteurs IA..."):
    model = load_model()
    explainer = load_explainer()

with col1:
    st.subheader("📡 Centre de Contrôle")
    if st.button("🔄 Scanner un paquet réseau", type="primary", use_container_width=True):
        raw, label, a_type, full_row = get_random_sample()
        mat, tens = preprocess_for_viz(raw)
        
        # Prédiction
        with torch.no_grad():
            logits, gate_out = model(tens)
            probs = torch.softmax(logits, dim=1)
            confidence, predicted_class = torch.max(probs, 1)
        
        conf_score = confidence.item()
        is_attack = (predicted_class.item() == 1)
        
        # Enregistrement dans l'état actuel
        st.session_state.current = {
            'matrix': mat,
            'is_attack': is_attack,
            'conf': conf_score,
            'type': a_type,
            'timestamp': datetime.now().strftime("%H:%M:%S")
        }
        
        # Ajout à l'historique
        st.session_state.history.insert(0, st.session_state.current)

    # Affichage du paquet actuel
    if 'current' in st.session_state:
        curr = st.session_state.current
        
        st.write("---")
        st.write(f"**Heure :** {curr['timestamp']}")
        
        # Jauge de menace
        if curr['is_attack']:
            st.error(f"🚨 MENACE : {curr['type'].upper()}")
            st.metric("Niveau de Confiance", f"{curr['conf']*100:.2f}%")
        else:
            st.success("🟢 TRAFIC NORMAL")
            st.metric("Niveau de Confiance", f"{curr['conf']*100:.2f}%")

        st.caption("Signature Réseau (CNN Input)")
        fig, ax = plt.subplots(figsize=(2,2))
        sns.heatmap(curr['matrix'], cmap="inferno", cbar=False, ax=ax)
        ax.axis('off')
        st.pyplot(fig)

with col2:
    # Onglets pour organiser l'affichage
    tab1, tab2 = st.tabs(["🔍 Analyse Cognitive", "📜 Historique des Logs"])
    
    with tab1:
        if 'current' in st.session_state and st.session_state.current['is_attack']:
            st.subheader("🤖 Rapport de l'Agent Intelligent")
            
            # Génération LLM (Corrigée pour éviter les répétitions)
            report_key = f"rep_{st.session_state.current['timestamp']}"
            if report_key not in st.session_state:
                with st.spinner("Rédaction du rapport en cours..."):
                    # On utilise les nouvelles options de génération pour éviter les boucles
                    prompt = (
                        f"Alert: Detected {st.session_state.current['type']} attack.\n"
                        f"Impact: High network load and potential data leak.\n"
                        f"Action required:"
                    )
                    # Appel direct au generator avec paramètres anti-répétition
                    response = explainer.generator(
                        prompt, 
                        max_new_tokens=80, 
                        num_return_sequences=1, 
                        do_sample=True,
                        top_k=50,
                        top_p=0.95,
                        repetition_penalty=1.5  # <--- C'est ici qu'on corrige le problème
                    )
                    st.session_state[report_key] = response[0]['generated_text']
            
            st.info(st.session_state[report_key])
            
            st.markdown("#### 🛡️ Contre-mesures suggérées")
            st.markdown(f"""
            1. **Blocage IP** : Configurer le pare-feu pour bloquer la source.
            2. **Kill Process** : Terminer le PID suspect (ex: 3282).
            3. **Isolation** : Mettre le segment réseau en quarantaine VLAN.
            """)
            
        elif 'current' in st.session_state:
            st.image("https://img.icons8.com/color/96/ok--v1.png", width=100)
            st.markdown("### Système Sécurisé\nAucune anomalie détectée par les experts MoE.")
        else:
            st.info("En attente de scan...")

    with tab2:
        st.subheader("Derniers événements")
        if st.session_state.history:
            # Création d'un petit DataFrame pour l'affichage
            hist_df = pd.DataFrame(st.session_state.history)
            # On simplifie pour l'affichage
            display_df = hist_df[['timestamp', 'type', 'conf', 'is_attack']].copy()
            display_df['Statut'] = display_df['is_attack'].apply(lambda x: "🔴 Attaque" if x else "🟢 Normal")
            st.dataframe(display_df[['timestamp', 'Statut', 'type', 'conf']], use_container_width=True)
        else:
            st.text("Aucun historique.")