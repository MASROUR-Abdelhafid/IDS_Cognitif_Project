import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import os

# Configuration
RAW_PATH = "data/raw/train_test_network.csv"
PROCESSED_DIR = "data/processed"
LABEL_COLUMN = "label"  # Colonne cible (0 pour normal, 1 pour attaque)
EXCLUDE_COLS = ['ts', 'src_ip', 'dst_ip', 'type'] # Colonnes non numériques ou inutiles pour le CNN

def process_data():
    print("⏳ Chargement du fichier Network...")
    # On lit le CSV (on prend un échantillon si le fichier est trop gros, ex: 100 000 lignes)
    # Pour le projet complet, enlevez 'nrows=100000' mais attention à la RAM
    df = pd.read_csv(RAW_PATH, nrows=200000) 
    
    print(f"✅ Données chargées : {df.shape}")

    # 1. Nettoyage basique
    # On supprime les colonnes d'identification qui ne sont pas des features comportementales
    cols_to_drop = [c for c in EXCLUDE_COLS if c in df.columns]
    df = df.drop(columns=cols_to_drop)
    
    # Gestion des valeurs manquantes et inf
    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    # 2. Séparation Features (X) et Label (y)
    # Dans TON_IoT, la colonne 'label' est souvent 0 ou 1
    y = df[LABEL_COLUMN].values
    X = df.drop(columns=[LABEL_COLUMN])

    # Encodage des colonnes textuelles (ex: proto, service) s'il y en a
    for col in X.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))

    # 3. Normalisation (Min-Max Scaling comme indiqué dans l'Article 1)
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    
    print("✅ Données normalisées.")

    # 4. Reshape pour CNN (Transformation en Matrice 2D)
    # L'article 1 transforme les features (1D) en matrice (2D).
    # Nous allons trouver la taille carrée la plus proche (ex: 8x8, 7x7)
    num_features = X_scaled.shape[1]
    side = int(np.ceil(np.sqrt(num_features)))
    padding = (side * side) - num_features
    
    # On rajoute des zéros (padding) pour compléter le carré si besoin
    if padding > 0:
        X_scaled = np.hstack([X_scaled, np.zeros((X_scaled.shape[0], padding))])
    
    # On redimensionne : (N_samples, 1, Side, Side) -> Format image (Batch, Channel, Height, Width)
    X_cnn = X_scaled.reshape(-1, 1, side, side)
    
    print(f"✅ Données transformées en images de taille : {side}x{side}")

    # 5. Split Train/Test (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X_cnn, y, test_size=0.2, random_state=42, stratify=y)

    # 6. Sauvegarde en format PyTorch (.pt)
    if not os.path.exists(PROCESSED_DIR):
        os.makedirs(PROCESSED_DIR)

    torch.save(torch.tensor(X_train, dtype=torch.float32), f"{PROCESSED_DIR}/train_data.pt")
    torch.save(torch.tensor(y_train, dtype=torch.long), f"{PROCESSED_DIR}/train_labels.pt")
    torch.save(torch.tensor(X_test, dtype=torch.float32), f"{PROCESSED_DIR}/test_data.pt")
    torch.save(torch.tensor(y_test, dtype=torch.long), f"{PROCESSED_DIR}/test_labels.pt")

    print(f"🚀 Terminé ! Fichiers sauvegardés dans {PROCESSED_DIR}")

if __name__ == "__main__":
    process_data()