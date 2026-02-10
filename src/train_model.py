import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import os
from tqdm import tqdm

# Importation de votre modèle
# (Assurez-vous que le dossier src contient un fichier __init__.py vide pour que l'import fonctionne)
from models.cnn_moe import IDS_Hybrid_Model

# Configuration
PROCESSED_DIR = "data/processed"
MODEL_SAVE_PATH = "saved_models/ids_model.pth"
BATCH_SIZE = 128    # Comme dans l'article (1024 c'est gros pour un PC, 128 c'est sûr)
EPOCHS = 10         # Nombre de fois qu'on voit toutes les données
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_data():
    print("⏳ Chargement des données pré-traitées...")
    X_train = torch.load(f"{PROCESSED_DIR}/train_data.pt")
    y_train = torch.load(f"{PROCESSED_DIR}/train_labels.pt")
    X_test = torch.load(f"{PROCESSED_DIR}/test_data.pt")
    y_test = torch.load(f"{PROCESSED_DIR}/test_labels.pt")
    
    # Création des DataLoaders (pour gérer les batchs automatiquement)
    train_dataset = TensorDataset(X_train, y_train)
    test_dataset = TensorDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    return train_loader, test_loader

def train():
    # 1. Préparation
    train_loader, test_loader = load_data()
    model = IDS_Hybrid_Model(num_classes=2).to(DEVICE)
    
    # Fonction de coût et Optimiseur
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
        
    print(f"🚀 Démarrage de l'entraînement sur {DEVICE} pour {EPOCHS} époques.")
    
    # 2. Boucle d'entraînement
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        # Barre de progression
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for inputs, labels in loop:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            
            # Remise à zéro des gradients
            optimizer.zero_grad()
            
            # Forward pass (Le modèle devine)
            outputs, gate_logits = model(inputs)
            
            # Calcul de l'erreur
            loss = criterion(outputs, labels)
            
            # Backward pass (Le modèle apprend)
            loss.backward()
            optimizer.step()
            
            # Stats
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Mise à jour de la barre
            loop.set_postfix(loss=loss.item(), acc=100 * correct / total)

        # 3. Évaluation (Test) à la fin de l'époque
        val_acc = evaluate(model, test_loader)
        print(f"🏁 Epoch {epoch+1} terminée. Loss: {running_loss/len(train_loader):.4f} | Test Accuracy: {val_acc:.2f}%")

    # 4. Sauvegarde
    if not os.path.exists("saved_models"):
        os.makedirs("saved_models")
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"💾 Modèle sauvegardé sous : {MODEL_SAVE_PATH}")

def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs, _ = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100 * correct / total

if __name__ == "__main__":
    train()