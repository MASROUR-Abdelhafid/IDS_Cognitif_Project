# IDS Cognitif : Détection d'Intrusion Hybride (CNN-MoE + LLM)

**Projet de Master - Machine Learning Avancé et Applications (MLAA)**
*Faculté des Sciences Dhar El Mahraz (FSDM), Fès*

Ce projet implémente un Système de Détection d'Intrusion (IDS) de nouvelle génération pour les réseaux 5G/IoT. Il propose une architecture hybride innovante mariant la rapidité du **Deep Learning** (pour la détection temps réel) et l'intelligence des **Large Language Models** (pour l'explicabilité et la réponse).

---

## 📌 Architecture du Système

Le système repose sur deux piliers principaux, inspirés de la littérature scientifique récente :

### 1. Le Moteur de Détection ("Cerveau Rapide")
* **Basé sur :** *Convolutional Neural Networks and Mixture of Experts for Intrusion Detection* [1].
* **Fonctionnement :**
    * Transformation des flux réseaux en matrices (images 7x7).
    * Extraction de caractéristiques via un **CNN** (Convolutional Neural Network).
    * Classification via une couche **Mixture of Experts (MoE)** composée de 8 experts spécialisés et d'un routeur dynamique.
* **Performance :** ~99.5% de précision sur le dataset de test.

### 2. L'Agent Cognitif ("Cerveau Intelligent")
* **Basé sur :** *Large Language Models for Network Intrusion Detection Systems* [2].
* **Fonctionnement :**
    * Activé uniquement en cas d'alerte confirmée.
    * Analyse contextuelle des logs système (Linux process/memory).
    * Génération via un **LLM (DistilGPT-2)** d'un rapport d'incident lisible par un humain, incluant des recommandations de mitigation.

---

## 📂 Structure du Projet

```text
IDS_Project/
├── data/
│   ├── raw/                 # Fichiers CSV du dataset TON_IoT (Network, Linux logs)
│   └── processed/           # Données transformées en tenseurs (.pt)
├── saved_models/            # Poids du modèle entraîné (ids_model.pth)
├── src/
│   ├── models/
│   │   └── cnn_moe.py       # Architecture PyTorch (Classes CNN + MoE)
│   ├── llm/
│   │   └── explainer.py     # Module de l'agent cognitif (Transformers)
│   ├── preprocessing/
│   │   └── processor.py     # Script de nettoyage et transformation des données
│   ├── train_model.py       # Script d'entraînement du modèle
│   └── app.py               # Dashboard de visualisation (Streamlit)
├── requirements.txt         # Liste des dépendances Python
└── README.md                # Documentation du projet