#!/usr/bin/env python
# coding: utf-8

# ## **Implémentation d'un mini-GPT pour générer du texte**
# 
# - Objectif : construire un Transformer autorégressif qui prédit le prochain caractère.

# In[1]:


# Importation des library
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import TensorDataset, DataLoader
from copy import deepcopy


# In[2]:


import torch
# Alors nous allons lire le fichier texte et créer un dictionnaire de caractères uniques, puis créer des mappages de caractères à indices et vice versa. Ensuite, nous allons convertir le texte en tokens numériques et créer un exemple d'entrée/cible pour l'entraînement
with open("corpus.txt", encoding="utf-8") as fichier:
    texte = fichier.read()

# Créer un dictionnaire de caractères uniques
caracteres = sorted(set(texte))
stoi = {c: i for i, c in enumerate(caracteres)}
itos = {i: c for c, i in stoi.items()}

# Convertir le texte en tokens numériques
tokens = torch.tensor([stoi[c] for c in texte], dtype=torch.long)

# Exemple d'une paire entrée/cible
longueur = 64
x = tokens[:longueur] 
y = tokens[1:longueur + 1]


# In[6]:


print("Taille du vocabulaire :", len(caracteres))
print("Nombre total de tokens :", len(tokens))

print("Dimension de x :", x.shape)
print("Dimension de y :", y.shape)

print("x décodé :", ''.join(itos[i.item()] for i in x[:20]))
print("y décodé :", ''.join(itos[i.item()] for i in y[:20]))


# In[ ]:


# ALors ici , on va créer un masque d'attention pour le modèle GPT. Le masque est une matrice triangulaire supérieure qui empêche le modèle de regarder les tokens futurs lors de la prédiction du token suivant. Cela garantit que le modèle ne peut utiliser que les informations disponibles jusqu'à la position actuelle....
longueur = 64

masque = torch.triu(
    torch.ones(longueur, longueur),
    diagonal=1
).bool()

print(masque)


# In[ ]:


# Un bloc GPT est composé d'une couche d'attention multi-têtes suivie d'un réseau feedforward, avec des connexions résiduelles et des normalisations de couche. Voici une implémentation simple d'un bloc GPT en PyTorch :  
class GPTBlock(nn.Module):
    def __init__(self, d_model=64, nhead=4):
        super().__init__()

        # Première normalisation
        self.ln1 = nn.LayerNorm(d_model)

        # Attention multi-têtes
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            batch_first=True
        )

        # Deuxième normalisation
        self.ln2 = nn.LayerNorm(d_model)

        # Réseau FeedForward : 64 -> 256 -> 64
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.GELU(),
            nn.Linear(256, d_model)
        )

    def forward(self, x):
        # Masque causal
        longueur = x.size(1)

        masque = torch.triu(
            torch.ones(
                longueur,
                longueur,
                device=x.device
            ),
            diagonal=1
        ).bool()

        # Première étape : attention + connexion résiduelle
        h = self.ln1(x)

        # Attention multi-têtes
        attention_out, _ = self.attention(
            h, h, h,
            attn_mask=masque,
            need_weights=False
        )

        x = x + attention_out

        # Deuxième étape : MLP + connexion résiduelle
        h = self.ln2(x)
        x = x + self.mlp(h)

        return x


# In[9]:


# Créer un bloc GPT
bloc = GPTBlock(d_model=64, nhead=4)

# Exemple : batch de 32 séquences de 64 positions
x_test = torch.randn(32, 64, 64)

# Passage dans le bloc
sortie = bloc(x_test)

print("Entrée :", x_test.shape)
print("Sortie :", sortie.shape)


# ### 2. Construire le modèle avec des embeddings de caractères et de positions,

# In[ ]:


#  Ici, nous allons définir le modèle MiniGPT. Le modèle comprend un embedding de tokens, un embedding de positions, plusieurs blocs GPT et une couche linéaire finale pour projeter les représentations vers le vocabulaire. Le modèle prend en entrée des indices de tokens et renvoie les logits pour chaque position dans la séquence
class MiniGPT(nn.Module):
    def __init__(
        self,
        vocab_size,
        d_model=64,
        nhead=4,
        num_layers=2,
        block_size=64
    ):
        super().__init__()

        self.block_size = block_size

        # 1. Embedding des caractères
        self.token_embedding = nn.Embedding(
            vocab_size,
            d_model
        )

        # 2. Embedding des positions
        self.position_embedding = nn.Embedding(
            block_size,
            d_model
        )

        # 3. Deux blocs GPT
        self.blocks = nn.Sequential(
            *[
                GPTBlock(d_model=d_model, nhead=nhead)
                for _ in range(num_layers)
            ]
        )

        # 4. Projection finale vers le vocabulaire
        self.lm_head = nn.Linear(
            d_model,
            vocab_size
        )

    def forward(self, idx):
        # idx : (batch, longueur)
        batch_size, longueur = idx.shape

        # Embedding des caractères
        token_emb = self.token_embedding(idx)

        # Positions : 0, 1, 2, ..., longueur-1
        positions = torch.arange(
            longueur,
            device=idx.device
        )

        pos_emb = self.position_embedding(positions)

        # Addition des deux embeddings
        x = token_emb + pos_emb

        # Passage dans les deux blocs GPT
        x = self.blocks(x)

        # Projection vers le vocabulaire
        logits = self.lm_head(x)

        return logits


# In[11]:


model = MiniGPT(
    vocab_size=len(caracteres),
    d_model=64,
    nhead=4,
    num_layers=2,
    block_size=64
)


# In[12]:


# Créer un batch de test
x_test = torch.randint(
    0,
    len(caracteres),
    (32, 64)
)

# Passage dans le modèle
logits = model(x_test)

print("Entrée :", x_test.shape)
print("Sortie :", logits.shape)


# ### 3. Entraîner avec la perte d’entropie croisée sur toutes les positions.

# In[18]:


import copy
import torch.optim as optim
import matplotlib.pyplot as plt
# Séparation chronologique : 90 % entraînement, 10 % validation
n = int(0.9 * len(tokens))

train_data = tokens[:n]
val_data = tokens[n:]

# Paramètres
batch_size = 32
block_size = 64

# Générer des batches pour l'entraînement et la validation
def get_batch(split):
    data = train_data if split == "train" else val_data

    ix = torch.randint(
        len(data) - block_size - 1,
        (batch_size,)
    )

    x = torch.stack([
        data[i:i + block_size] for i in ix
    ])

    y = torch.stack([
        data[i + 1:i + block_size + 1] for i in ix
    ])

    return x, y

# Vérification
xb, yb = get_batch("train")

print("Entrée :", xb.shape)
print("Cible :", yb.shape)


# In[19]:


vocab_size = len(caracteres)


# In[20]:


import copy
import torch.optim as optim
import matplotlib.pyplot as plt
# Configuration de l'appareil (GPU si disponible) pour accélérer l'entraînement
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

optimizer = optim.AdamW(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

max_epochs = 20
best_val_loss = float("inf")
best_model_state = None

# ici, on va stocker les pertes d'entraînement et de validation pour chaque époque afin de pouvoir les visualiser plus tard
train_losses = []
val_losses = []

# Ici , nous allons entraîner le modèle MiniGPT sur les données de texte. Nous allons effectuer un certain nombre d'époques, calculer la perte d'entraînement et de validation, et sauvegarder les meilleurs poids du modèle en fonction de la perte de validation. Enfin, nous visualiserons les pertes au fil des époques.
for epoch in range(max_epochs):

    model.train()
    total_train_loss = 0

    for step in range(100):
        x, y = get_batch("train")
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()

        logits = model(x)

        loss = criterion(
            logits.reshape(-1, vocab_size),
            y.reshape(-1)
        )

        loss.backward()
        optimizer.step()

        total_train_loss += loss.item()

    train_loss = total_train_loss / 100

    # alors ici , nous allons évaluer le modèle sur l'ensemble de validation pour calculer la perte de validation. Nous allons désactiver le calcul des gradients pour économiser de la mémoire et accélérer l'évaluation. Ensuite, nous allons comparer la perte de validation actuelle avec la meilleure perte de validation enregistrée et sauvegarder les poids du modèle si la perte actuelle est meilleure.
    model.eval()
    total_val_loss = 0

    with torch.no_grad():
        for step in range(20):
            x, y = get_batch("val")
            x, y = x.to(device), y.to(device)

            logits = model(x)

            loss = criterion(
                logits.reshape(-1, vocab_size),
                y.reshape(-1)
            )

            total_val_loss += loss.item()

    val_loss = total_val_loss / 20

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    # Sauvegarder les meilleurs poids
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_model_state = copy.deepcopy(model.state_dict())

    print(
        f"Époque [{epoch+1}/{max_epochs}] "
        f"| Train Loss: {train_loss:.4f} "
        f"| Val Loss: {val_loss:.4f}"
    )

# Restaurer le meilleur modèle
model.load_state_dict(best_model_state)




# In[21]:


# Visualiser les pertes
plt.figure(figsize=(10, 5))
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Validation Loss")
plt.xlabel("Époques")
plt.ylabel("CrossEntropy Loss")
plt.title("Entraînement du MiniGPT")
plt.legend()
plt.grid()
plt.show()


# ### 4. Générer 200 caractères à partir d’une amorce en échantillonnant le caractère suivant.

# In[38]:


# ici, nous allons définir une fonction pour générer du texte à partir du modèle MiniGPT entraîné. La fonction prend un modèle, une amorce (prompt) et le nombre maximum de nouveaux tokens à générer. Elle convertit l'amorce en indices, puis génère les caractères un par un en utilisant le modèle, en échantillonnant à partir des probabilités prédites pour chaque position. Enfin, elle convertit les indices générés en texte et retourne le texte généré. 
from numpy.ma import indices


def generate(model, prompt, max_new_tokens=200, temperature=1.0):
    model.eval()

    if temperature <= 0:
        raise ValueError("La température doit être positive.")
    # ici , nous allons convertir l'amorce en indices à l'aide du dictionnaire stoi (string to index) et créer un tenseur d'indices. Nous allons également déplacer ce tenseur sur le même appareil que le modèle (CPU ou GPU) pour assurer la compatibilité lors de la génération de texte
    indices = [stoi[c] for c in prompt]
    idx = torch.tensor([indices], dtype=torch.long).to(device)    
    idx = idx.to(device)

    # Génération de texte avec désactivation du calcul des gradients pour économiser de la mémoire et accélérer le processus. Pour chaque nouveau token à générer, nous prenons le contexte actuel (les derniers tokens), passons cela dans le modèle pour obtenir les logits, ajustons les probabilités avec la température, puis échantillonnons le prochain token à partir de ces probabilités. 
    # Nous ajoutons ensuite ce token à la séquence et répétons le processus jusqu'à ce que nous ayons généré le nombre maximum de nouveaux tokens
    with torch.no_grad():
        for _ in range(max_new_tokens):

            idx_context = idx[:, -model.block_size:]

            logits = model(idx_context)
            logits = logits[:, -1, :]

            # Ajuster les probabilités avec la température
            logits = logits / temperature

            probabilities = torch.softmax(logits, dim=-1)

            # Échantillonner le prochain caractère
            next_idx = torch.multinomial(probabilities, num_samples=1)

            idx = torch.cat((idx, next_idx), dim=1)
    # on retourne le texte généré en convertissant les indices en caractères à l'aide du dictionnaire itos (index to string)
    return ''.join(itos[i.item()] for i in idx[0])


# #### On teste la génération

# In[39]:


# Exemple d'utilisation de la fonction de génération de texte
amorce = "La technologie"

resultat = generate(
    model,
    amorce,
    max_new_tokens=200
)

print("Texte généré :")
print(resultat)

print("\nNombre de caractères générés :", len(resultat) - len(amorce))


# ### 5. Comparer les générations avec des températures de 0.5, 1.0 et 1.5.

# In[40]:


# Alors ici, nous allons générer du texte à partir du modèle MiniGPT entraîné en utilisant différentes températures. La température contrôle la créativité du modèle : une température plus basse (proche de 0) rend le modèle plus conservateur et prévisible, tandis qu'une température plus élevée (supérieure à 1) rend le modèle plus créatif et aléatoire. 
# Nous allons générer du texte pour trois températures différentes (0.5, 1.0 et 1.5) et afficher les résultats ainsi que le nombre de caractères générés pour chaque température
amorce = "La technologie"

for temperature in [0.5, 1.0, 1.5]:

    resultat = generate(
        model,
        amorce,
        max_new_tokens=200,
        temperature=temperature
    )

    print(f"\n{'='*20} Température : {temperature} {'='*20}")
    print(resultat)
    print("Caractères générés :", len(resultat) - len(amorce))


# In[28]:


T = x.shape[-1]

# True signifie : cette relation d'attention est interdite
masque = torch.triu(
    torch.ones(T, T, dtype=torch.bool, device=x.device),
    diagonal=1,
)


# ### Conclusion:
# La température influence la distribution des probabilités lors de l'échantillonnage. Une température faible favorise les caractères les plus probables, tandis qu'une température élevée augmente la diversité des choix. Il faut comparer les textes réellement obtenus pour évaluer leur cohérence.

# #### Answer :
# - Le masque causal empêche le modèle de regarder le futur.
# - La température contrôle le niveau de diversité du texte généré.
# - Le décalage des cibles permet l'apprentissage de la prédiction du caractère suivant.

from pathlib import Path

ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "mini_gpt"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

torch.save(
    {"model_state_dict": model.state_dict()},
    ARTIFACT_DIR / "best_model.pth"
)




