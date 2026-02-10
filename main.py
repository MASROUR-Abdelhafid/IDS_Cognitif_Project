import torch
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import random

# Import de nos modules
from src.models.cnn_moe import IDS_Hybrid_Model
from src.llm.explainer import LLM_Explainer

# Configuration
DATA_PATH = "data/raw/train_test_network.csv"
MODEL_PATH = "saved_models/ids_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_random_sample():
    """
    Simule l'arrivée d'un nouveau paquet réseau en prenant une ligne au hasard du CSV.
    """
    print("\n📡 Capture d'un paquet réseau...")
    # On lit un petit bout du fichier pour ne pas tout charger
    df = pd.read_csv(DATA_PATH, nrows=50000)
    
    # On choisit une ligne au hasard
    random_idx = random.randint(0, len(df)-1)
    sample = df.iloc[random_idx]
    
    # On sépare les features (tout sauf label et infos inutiles)
    # Note: On doit refaire le même nettoyage que dans processor.py
    exclude = ['ts', 'src_ip', 'dst_ip', 'type', 'label']
    features = sample.drop(labels=[c for c in exclude if c in sample.index])
    
    # Label réel (pour vérifier si le modèle a raison)
    true_label = sample['label'] if 'label' in sample else "Inconnu"
    attack_type = sample['type'] if 'type' in sample else "Inconnu"
    
    return features.values, true_label, attack_type

def preprocess_sample(sample_values):
    """
    Transforme la ligne brute en Image 7x7 pour le CNN
    """
    # 1. Normalisation (Simulation simple)
    # Dans un vrai projet, on chargerait le scaler sauvegardé. Ici on fait une approx min-max locale.
    sample_values = pd.to_numeric(sample_values, errors='coerce')
    sample_values = np.nan_to_num(sample_values)
    
    # Normalisation simple entre 0 et 1
    sample_norm = (sample_values - sample_values.min()) / (sample_values.max() - sample_values.min() + 1e-5)
    
    # 2. Reshape en 7x7 (49 features)
    # Si on a moins de 49 features, on pad avec des zéros
    target_size = 49
    current_size = len(sample_norm)
    
    if current_size < target_size:
        sample_norm = np.pad(sample_norm, (0, target_size - current_size))
    else:
        sample_norm = sample_norm[:target_size]
        
    # Format PyTorch : [Batch=1, Channel=1, H=7, W=7]
    tensor_img = torch.tensor(sample_norm, dtype=torch.float32).reshape(1, 1, 7, 7)
    return tensor_img

def main():
    print("="*50)
    print("🛡️  DÉMARRAGE DU SYSTÈME IDS COGNITIF  🛡️")
    print("="*50)

    # 1. Chargement du modèle CNN+MoE
    print("⚙️  Chargement du modèle Hybride...")
    model = IDS_Hybrid_Model(num_classes=2).to(DEVICE)
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        model.eval()
        print("✅ Modèle chargé avec succès.")
    except Exception as e:
        print(f"❌ Erreur chargement modèle : {e}")
        return

    # 2. Simulation temps réel
    # On boucle pour tester plusieurs paquets si on veut, ici une fois.
    raw_data, true_label, true_type = get_random_sample()
    input_tensor = preprocess_sample(raw_data).to(DEVICE)

    # 3. Prédiction (Cerveau Rapide)
    with torch.no_grad():
        logits, gate_output = model(input_tensor)
        probs = torch.softmax(logits, dim=1)
        confidence, predicted_class = torch.max(probs, 1)

    is_attack = (predicted_class.item() == 1)
    conf_pct = confidence.item() * 100

    print(f"\n🔍 ANALYSE DU PAQUET :")
    print(f"   -> Prédiction Modèle : {'🚨 ATTAQUE' if is_attack else '🟢 NORMAL'}")
    print(f"   -> Confiance : {conf_pct:.2f}%")
    print(f"   -> Vérité Terrain (CSV) : {'Attaque' if true_label==1 else 'Normal'} ({true_type})")

    # 4. Activation du Cerveau Intelligent (LLM) si Attaque
    if is_attack:
        print("\n⚠️  MENACE CONFIRMÉE. ACTIVATION DU MODULE COGNITIF...")
        explainer = LLM_Explainer()
        
        # On demande au LLM d'expliquer
        report = explainer.generate_explanation(attack_type=true_type, confidence=conf_pct)
        
        print("\n" + "="*20 + " RAPPORT D'INCIDENT GÉNÉRÉ PAR IA " + "="*20)
        print(report)
        print("="*60)
    else:
        print("\n✅ Trafic légitime. Aucune action requise.")

if __name__ == "__main__":
    main()