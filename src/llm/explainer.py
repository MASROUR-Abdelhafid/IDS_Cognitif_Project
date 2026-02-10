import pandas as pd
import torch
from transformers import pipeline, set_seed

# Configuration
# On charge les logs Linux pour donner du contexte (Article 2 - Multimodalité)
LOG_PROCESS_PATH = "data/raw/Train_Test_Linux_process.csv"
LOG_MEMORY_PATH = "data/raw/Train_test_linux_memory.csv" # Attention à la casse du nom de fichier selon votre système

class LLM_Explainer:
    def __init__(self):
        print("⏳ Chargement du modèle LLM (Cognitive Layer)...")
        # On utilise GPT-2 (léger et efficace pour la démo anglaise)
        # Pour du français, on pourrait utiliser 'camembert' ou 'flaubert' mais c'est plus lourd.
        self.generator = pipeline('text-generation', model='distilgpt2')
        set_seed(42)
        
        # Chargement d'échantillons de logs pour le contexte
        try:
            self.df_process = pd.read_csv(LOG_PROCESS_PATH, nrows=1000)
            self.df_memory = pd.read_csv(LOG_MEMORY_PATH, nrows=1000)
            print("✅ Logs système chargés pour contexte.")
        except Exception as e:
            print(f"⚠️ Attention: Impossible de charger les logs Linux ({e}). Le LLM fonctionnera sans contexte système.")
            self.df_process = None

    def get_system_context(self):
        """
        Simule la récupération de logs suspects au moment de l'attaque.
        Dans un vrai système, on prendrait les logs de la dernière minute.
        Ici, on prend un processus qui consomme beaucoup de CPU dans notre dataset.
        """
        if self.df_process is not None:
            # Exemple : trouver un processus avec haute utilisation CPU
            suspicious = self.df_process[self.df_process['PID'] > 1000].sample(1).iloc[0]
            return f"Suspicious Process: {suspicious.get('CMD', 'Unknown')} (PID: {suspicious.get('PID', 0)})"
        return "System Context: No specific process anomalies detected."

    def generate_explanation(self, attack_type, confidence):
        """
        Génère un rapport d'incident basé sur la détection (Article 2 - Section IV.C)
        """
        # 1. Récupération du contexte (Preuves)
        context = self.get_system_context()
        
        # 2. Construction du Prompt (La question posée au LLM)
        prompt = (
            f"Security Alert Report:\n"
            f"Detected Threat: {attack_type}\n"
            f"Confidence Level: {confidence:.2f}%\n"
            f"System Logs Analysis: {context}\n"
            f"Explanation and Mitigation:\n"
        )
        
        # 3. Génération de la réponse
        print("🤖 Le LLM rédige le rapport...")
        # max_new_tokens limite la longueur pour que ce soit rapide
        outputs = self.generator(prompt, max_new_tokens=60, num_return_sequences=1, truncation=True)
        
        report = outputs[0]['generated_text']
        return report

# Test rapide si on lance le fichier directement
if __name__ == "__main__":
    explainer = LLM_Explainer()
    print("-" * 50)
    # Simulation d'une détection faite par le CNN
    print(explainer.generate_explanation("DDoS Attack", 99.45))