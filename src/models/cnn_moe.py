import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN_FeatureExtractor(nn.Module):
    """
    Partie 1 du modèle : Le CNN (Basé sur l'article 1, Section IV.B)
    Il transforme la matrice d'entrée (7x7) en un vecteur de caractéristiques dense.
    """
    def __init__(self):
        super(CNN_FeatureExtractor, self).__init__()
        # Entrée: [Batch, 1, 7, 7]
        
        # Cellule 1 : Conv -> BatchNorm -> ReLU -> MaxPool
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2) 
        # Sortie après pool : [Batch, 16, 3, 3] (car 7/2 = 3.5 -> 3 en entier)

        # Cellule 2
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        # Sortie après pool : [Batch, 32, 1, 1] (car 3/2 = 1.5 -> 1)

        # Cellule 3 (Pas de pooling car l'image est déjà 1x1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=1, padding=0) # Kernel 1x1 pour agir comme un dense layer
        self.bn3 = nn.BatchNorm2d(64)

    def forward(self, x):
        # Layer 1
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        # Layer 2
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        # Layer 3
        x = F.relu(self.bn3(self.conv3(x)))
        
        # Aplatir (Flatten) pour le MoE : [Batch, 64 * 1 * 1] -> [Batch, 64]
        x = x.view(x.size(0), -1)
        return x

class MoE_Layer(nn.Module):
    """
    Partie 2 : Mixture of Experts (Basé sur l'article 1, Section IV.C)
    Remplace une couche dense classique par des experts dynamiques.
    """
    def __init__(self, input_dim, output_dim, num_experts=8, top_k=2):
        super(MoE_Layer, self).__init__()
        self.num_experts = num_experts
        self.top_k = top_k # Nombre d'experts actifs par exemple
        
        # Les "Experts" sont des réseaux linéaires simples
        self.experts = nn.ModuleList([nn.Linear(input_dim, output_dim) for _ in range(num_experts)])
        
        # Le "Routeur" (Gating Network) décide du poids de chaque expert
        self.router = nn.Linear(input_dim, num_experts)

    def forward(self, x):
        # 1. Calcul des logits du routeur
        gate_logits = self.router(x) # [Batch, num_experts]
        
        # 2. Sélection des Top-K experts
        # On garde les k meilleures valeurs et leurs indices
        top_k_logits, top_k_indices = gate_logits.topk(self.top_k, dim=1)
        
        # 3. Normalisation (Softmax) sur les Top-K seulement
        top_k_weights = F.softmax(top_k_logits, dim=1)
        
        # 4. Calcul de la sortie
        # On initialise la sortie à 0
        final_output = torch.zeros(x.size(0), self.experts[0].out_features).to(x.device)
        
        # Pour chaque exemple dans le batch, on additionne la contribution des experts choisis
        # (Implémentation simplifiée par boucle pour la clarté, optimisable via scatter/gather)
        for i in range(self.top_k):
            expert_idx = top_k_indices[:, i] # Quel expert utiliser ?
            weight = top_k_weights[:, i].unsqueeze(1) # Avec quel poids ?
            
            # Astuce pour le calcul vectoriel : on devrait masquer, mais ici on fait simple :
            # On passe tout le batch dans chaque expert (un peu coûteux mais simple)
            # Dans une version pro, on utiliserait torch.einsum ou des masques.
            
            # Approche simple : on itère sur les experts
            current_expert_outputs = torch.stack([self.experts[j](x) for j in range(self.num_experts)], dim=1)
            
            # On sélectionne les outputs des experts choisis
            # Batch indices
            batch_indices = torch.arange(x.size(0)).to(x.device)
            selected_expert_output = current_expert_outputs[batch_indices, expert_idx]
            
            final_output += weight * selected_expert_output
            
        return final_output, gate_logits

class IDS_Hybrid_Model(nn.Module):
    def __init__(self, num_classes=2):
        super(IDS_Hybrid_Model, self).__init__()
        
        self.feature_extractor = CNN_FeatureExtractor()
        
        # Dimension sortie du CNN = 64. On entre ça dans le MoE.
        # On utilise 8 experts (l'article en utilise plus, mais 8 suffit pour un PC portable)
        self.moe = MoE_Layer(input_dim=64, output_dim=32, num_experts=8, top_k=2)
        
        # Classification finale
        self.classifier = nn.Linear(32, num_classes)

    def forward(self, x):
        features = self.feature_extractor(x)
        moe_out, gate_logits = self.moe(features)
        logits = self.classifier(moe_out)
        return logits, gate_logits