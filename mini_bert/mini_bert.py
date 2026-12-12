#!/usr/bin/env python
# coding: utf-8

# ### **Implémenter un mini-BERT pour retrouver des mots masqués**
# 
# Objectif : entraîner un Transformer bidirectionnel à reconstruire des mots masqués grâce au contexte situé à gauche et à droite.

# In[1]:


# Importation des library
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import TensorDataset, DataLoader
from copy import deepcopy
from pathlib import Path


ARTIFACT_DIR = (
    Path(__file__).resolve().parents[1]
    / "artifacts"
    / "mini_bert"
)
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

# #### 1. Construire le vocabulaire sur le corpus d’entraînement

# In[2]:


import torch
import random

# Petit corpus de phrases
phrases = [
    "le chat dort sur le canapé",
    "le chien joue dans le jardin",
    "la petite fille mange une pomme",
    "le soleil brille dans le ciel",
    "les étudiants apprennent le deep learning",
    "le professeur explique les transformers",
    "le modèle apprend à comprendre le texte",
    "les oiseaux chantent dans les arbres",
    "la voiture roule sur la route",
    "le garçon lit un livre intéressant"
]

# Séparation entraînement / validation
random.seed(42)
random.shuffle(phrases)

split = int(0.8 * len(phrases))
train_phrases = phrases[:split]
val_phrases = phrases[split:]

# Tokens spéciaux imposés
PAD, UNK, CLS, SEP, MASK = 0, 1, 2, 3, 4

special_tokens = {
    "[PAD]": PAD,
    "[UNK]": UNK,
    "[CLS]": CLS,
    "[SEP]": SEP,
    "[MASK]": MASK
}

# Construire le vocabulaire sur le corpus d'entraînement
vocab = special_tokens.copy()

for phrase in train_phrases:
    for mot in phrase.lower().split():
        if mot not in vocab:
            vocab[mot] = len(vocab)

# Dictionnaire inverse
id_to_word = {i: mot for mot, i in vocab.items()}

vocab_size = len(vocab)
block_size = 32

print("Taille du vocabulaire :", vocab_size)
print("Vocabulaire :", vocab)


# ##### **Encoder et compléter les phrases**

# In[3]:


def encode_phrase(phrase):
    mots = phrase.lower().split()

    # Ajouter CLS et SEP
    tokens = ["[CLS]"] + mots + ["[SEP]"]

    # Convertir les mots en identifiants
    ids = [
        vocab.get(mot, UNK)
        for mot in tokens
    ]

    # Tronquer si nécessaire
    ids = ids[:block_size]

    # Compléter avec PAD jusqu'à 32 tokens
    ids += [PAD] * (block_size - len(ids))

    return ids


# Encoder le corpus d'entraînement
train_encoded = torch.tensor(
    [encode_phrase(p) for p in train_phrases],
    dtype=torch.long
)

# Encoder le corpus de validation
val_encoded = torch.tensor(
    [encode_phrase(p) for p in val_phrases],
    dtype=torch.long
)

print("Dimensions entraînement :", train_encoded.shape)
print("Dimensions validation :", val_encoded.shape)

# Afficher une phrase encodée
print("\nPhrase :", train_phrases[0])
print("Tokens :", train_encoded[0].tolist())
print("Décodage :", [
    id_to_word.get(i, "[UNK]")
    for i in train_encoded[0].tolist()
])


# #### 2. Sélectionner aléatoirement 15 % des tokens ordinaires

# In[4]:


# Ici , nous allons créer une fonction pour masquer les tokens dans les phrases encodées. Cette fonction sélectionnera aléatoirement 15 % des tokens (en excluant les tokens spéciaux) et les remplacera par le token [MASK] dans 80 % des cas, par un token aléatoire dans 10 % des cas, et conservera le token original dans les 10 % restants. Les tokens originaux seront conservés comme cibles pour l'entraînement.
def mask_tokens(input_ids):
    input_ids = input_ids.clone()

    # Conserver les mots originaux comme cibles
    labels = torch.full_like(input_ids, -100)

    special_ids = [PAD, UNK, CLS, SEP, MASK]

    for i in range(input_ids.size(0)):
        for j in range(input_ids.size(1)):

            token = input_ids[i, j].item()

            # Exclure les tokens spéciaux
            if token not in special_ids:

                # Sélectionner 15 % des mots
                if random.random() < 0.15:

                    labels[i, j] = token

                    choix = random.random()

                    if choix < 0.80:
                        # 80 % : remplacer par MASK
                        input_ids[i, j] = MASK

                    elif choix < 0.90:
                        # 10 % : remplacer par un mot aléatoire
                        input_ids[i, j] = random.randint(
                            5, vocab_size - 1
                        )

                    # 10 % : conserver le mot original

    return input_ids, labels


# #### **Tester le masquage**

# In[5]:


# Appliquer le masquage au corpus d'entraînement
masked_train, train_labels = mask_tokens(train_encoded)

# Afficher une phrase avant et après masquage
i = 0

print("Phrase originale :")
print([id_to_word[t.item()] for t in train_encoded[i]])

print("\nPhrase masquée :")
print([id_to_word[t.item()] for t in masked_train[i]])

print("\nMots à prédire :")
print([
    id_to_word[t.item()] if t.item() != -100 else "-"
    for t in train_labels[i]
])

# Vérifier le nombre de positions sélectionnées
nb_masques = (train_labels != -100).sum().item()
print("\nNombre de tokens sélectionnés :", nb_masques)


# ### 3. Construction du modèle

# In[29]:


import torch
import torch.nn as nn

# Nous allons maintenant définir le modèle MiniBERT. Il s'agit d'un modèle Transformer Encoder bidirectionnel, similaire à BERT, mais plus petit et plus simple. Le modèle prend en entrée des phrases encodées et masquées, et prédit les mots manquants

class MiniBERT(nn.Module):
    # une fonction d'initialisation qui prend en entrée la taille du vocabulaire,
    # la dimension du modèle, le nombre de têtes d'attention,
    # le nombre de couches et la taille du bloc
    def __init__(self, vocab_size, d_model=64, nhead=4,
                 num_layers=2, block_size=32):
        super().__init__()

        self.block_size = block_size

        self.token_embedding = nn.Embedding(
            vocab_size, d_model, padding_idx=PAD
        )

        self.position_embedding = nn.Embedding(
            block_size, d_model
        )

        # On définit une couche d'encodeur Transformer avec les paramètres
        # spécifiés, puis on crée un encodeur Transformer en empilant
        # plusieurs de ces couches. Enfin, on ajoute une couche linéaire
        # pour projeter les sorties de l'encodeur vers le vocabulaire
        # afin d'obtenir les logits pour chaque token.
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=256,
            batch_first=True
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.lm_head = nn.Linear(d_model, vocab_size)

    # une fonction de forward qui prend en entrée les identifiants
    # des tokens et un masque de padding, et retourne les logits
    # pour chaque token
    def forward(self, input_ids, padding_mask=None):

        batch_size, seq_length = input_ids.shape

        token_emb = self.token_embedding(input_ids)

        positions = torch.arange(
            seq_length, device=input_ids.device
        )

        position_emb = self.position_embedding(positions)

        x = token_emb + position_emb

        if padding_mask is None:
            padding_mask = (input_ids == PAD)

        x = self.encoder(
            x,
            src_key_padding_mask=padding_mask
        )

        logits = self.lm_head(x)

        return logits


# Sauvegarder le modèle entraîné avec ses poids et son vocabulaire
# Cette sauvegarde doit être exécutée après la création et l'entraînement
# de model_bert, et après la restauration des meilleurs poids si applicable.



# ### **Vérification des dimensions**

# In[30]:


# On teste le modèle MiniBERT avec un batch masqué. On crée un batch de phrases encodées et masquées, puis on passe ce batch à travers le modèle pour obtenir les logits pour chaque token du vocabulaire. Enfin, on affiche les dimensions de l'entrée et de la sortie, ainsi que le nombre total de paramètres du modèle.
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
# On crée une instance du modèle MiniBERT avec les paramètres spécifiés, puis on la déplace vers le périphérique approprié (GPU ou CPU). Ensuite, on teste le modèle avec un batch masqué en passant les phrases encodées et masquées à travers le modèle pour obtenir les logits pour chaque token du vocabulaire. Enfin, on affiche les dimensions de l'entrée et de la sortie, ainsi que le nombre total de paramètres du modèle.
model_bert = MiniBERT(
    vocab_size=vocab_size,
    d_model=64,
    nhead=4,
    num_layers=2,
    block_size=32
).to(device)

# Tester avec un batch masqué
x_test = masked_train[:2].to(device)

logits = model_bert(x_test)

print("Entrée :", x_test.shape)
print("Sortie :", logits.shape)

print(
    "Nombre de paramètres :",
    sum(p.numel() for p in model_bert.parameters())
)


# ### 4. Calcule de la perte

# In[31]:


# on crée les entrées masquées et les cibles originales pour l'entraînement du modèle MiniBERT. 
# Les entrées masquées sont obtenues en appliquant la fonction de masquage aux phrases encodées, tandis que les cibles originales contiennent les identifiants des mots à prédire, avec -100 pour les positions non sélectionnées. Ensuite, on définit la fonction de perte (CrossEntropyLoss) en ignorant les positions avec -100, et on crée un optimiseur AdamW pour mettre à jour les paramètres du modèle pendant l'entraînement

# Entrées masquées
X_train = masked_train.to(device)

# Cibles originales (-100 pour les positions non sélectionnées)
Y_train = train_labels.to(device)

# Fonction de perte
criterion = nn.CrossEntropyLoss(ignore_index=-100)

# Optimiseur
optimizer = torch.optim.AdamW(
    model_bert.parameters(),
    lr=0.001
)


# ### **Vérifier le calcul**

# In[32]:


# Mettre le modèle en mode entraînement
model_bert.train()

# Réinitialiser les gradients
optimizer.zero_grad()

# Prédictions
logits = model_bert(X_train)

# Calcul de la perte uniquement sur les positions sélectionnées
loss = criterion(
    logits.reshape(-1, vocab_size),
    Y_train.reshape(-1)
)

# Rétropropagation
loss.backward()

# Mise à jour des paramètres
optimizer.step()

print("Loss MiniBERT :", loss.item())
# Sauvegarder le modèle après son entraînement
torch.save(
    {
        "model_state_dict": model_bert.state_dict(),
        "vocab": vocab,
        "id_to_word": id_to_word
    },
    ARTIFACT_DIR / "best_model.pth"
)

print("MiniBERT sauvegardé avec succès !")



# ### 5. Mesure de l’exactitude

# In[33]:


# ON prépare les données de validation pour évaluer le modèle après l'entraînement. On applique la fonction de masquage aux phrases encodées de validation pour obtenir les entrées masquées et les cibles originales. Ensuite, on déplace ces données vers le périphérique approprié (GPU ou CPU) pour l'évaluation du modèle.

# Appliquer le masquage au jeu de validation
masked_val, val_labels = mask_tokens(val_encoded)

# Envoyer les données sur le device
X_val = masked_val.to(device)
Y_val = val_labels.to(device)

print("Entrées validation :", X_val.shape)
print("Cibles validation :", Y_val.shape)

# Nombre de positions sélectionnées
nb_tokens = (Y_val != -100).sum().item()

print("Tokens sélectionnés :", nb_tokens)


# In[34]:


# Évaluation du modèle sur le jeu de validation. On met le modèle en mode évaluation, puis on désactive la rétropropagation des gradients pour économiser de la mémoire et accélérer les calculs. Ensuite, on passe les entrées masquées de validation à travers le modèle pour obtenir les logits, puis on prédit le mot le plus probable pour chaque position. Enfin, on calcule l'accuracy en comparant les prédictions avec les cibles originales uniquement sur les positions sélectionnées, et on affiche l'accuracy ainsi que le nombre de prédictions correctes et le nombre total de tokens évalués
model_bert.eval()

with torch.no_grad():

    logits = model_bert(X_val)

    # Prédiction du mot le plus probable
    predictions = logits.argmax(dim=-1)

    # Sélectionner uniquement les positions évaluables
    mask = Y_val != -100

    correct = (predictions[mask] == Y_val[mask]).sum().item()
    total = mask.sum().item()

    accuracy = correct / total if total > 0 else 0

print(f"Accuracy MiniBERT : {accuracy * 100:.2f}%")
print("Prédictions correctes :", correct)
print("Total des tokens évalués :", total)


# In[35]:


# ALors là, on met le modèle en mode évaluation, puis on désactive la rétropropagation des gradients pour économiser de la mémoire et accélérer les calculs. Ensuite, on passe les entrées masquées de validation à travers le modèle pour obtenir les logits, puis on transforme ces logits en probabilités à l'aide de la fonction softmax. Enfin, on parcourt chaque phrase de validation et chaque position sélectionnée pour afficher les trois propositions les plus probables pour chaque mot manquant, ainsi que le mot original correspondant
model_bert.eval()

with torch.no_grad():

    logits = model_bert(X_val)

    # Transformer les logits en probabilités
    probabilities = torch.softmax(logits, dim=-1)

    # Parcourir les phrases de validation
    for i in range(len(X_val)):

        positions = torch.where(Y_val[i] != -100)[0]

        for pos in positions:

            # Les trois propositions les plus probables
            top_probs, top_indices = torch.topk(
                probabilities[i, pos],
                k=min(3, vocab_size)
            )

            vrai_mot = id_to_word[Y_val[i, pos].item()]

            print("\nPosition :", pos.item())
            print("Mot original :", vrai_mot)
            print("Propositions :")

            for prob, indice in zip(top_probs, top_indices):
                mot = id_to_word[indice.item()]
                print(f"  {mot} : {prob.item() * 100:.2f}%")


# ### **Garantir au moins un token sélectionné par phrase**

# In[36]:


import inspect

print(inspect.signature(model_bert.forward))


# In[37]:


# Fonction pour appliquer le masquage aux tokens pour l'entraînement du modèle MiniBERT. Cette fonction sélectionne aléatoirement 15 % des tokens (en excluant les tokens spéciaux) et les remplace par le token [MASK] dans 80 % des cas, par un token aléatoire dans 10 % des cas, et conserve le token original dans les 10 % restants. Les tokens originaux sont conservés comme cibles pour l'entraînement.
def mask_tokens(input_ids):
    input_ids = input_ids.clone()
    labels = torch.full_like(input_ids, -100)

    special_ids = [PAD, UNK, CLS, SEP, MASK]

    for i in range(input_ids.size(0)):

        # Récupérer les positions des mots ordinaires
        positions = [
            j for j in range(input_ids.size(1))
            if input_ids[i, j].item() not in special_ids
        ]

        # Sélectionner 15 % des mots
        selected = [
            j for j in positions
            if random.random() < 0.15
        ]

        # Garantir au moins une sélection
        if positions and not selected:
            selected = [random.choice(positions)]

        # Appliquer le masquage 80/10/10
        for j in selected:

            token = input_ids[i, j].item()
            labels[i, j] = token

            choix = random.random()

            if choix < 0.80:
                input_ids[i, j] = MASK

            elif choix < 0.90:
                input_ids[i, j] = random.randint(
                    5, vocab_size - 1
                )

            # Les 10 % restants restent inchangés

    return input_ids, labels


# In[38]:


masked_train, train_labels = mask_tokens(train_encoded)

for i in range(len(train_encoded)):
    nombre = (train_labels[i] != -100).sum().item()

    print(f"Phrase {i+1} : {nombre} token(s) sélectionné(s)")


# In[39]:


# Ici , nous allons définir la fonction forward du modèle MiniBERT. Cette fonction prend en entrée un batch de phrases encodées (input_ids) et un masque de padding optionnel (padding_mask). Elle calcule les embeddings des tokens et des positions, les combine, puis passe le résultat à travers l'encodeur Transformer. Enfin, elle projette les sorties de l'encodeur vers le vocabulaire pour obtenir les logits pour chaque token
def forward(self, input_ids, padding_mask=None):

    batch_size, seq_length = input_ids.shape

    token_emb = self.token_embedding(input_ids)

    positions = torch.arange(
        seq_length, device=input_ids.device
    )

    position_emb = self.position_embedding(positions)

    x = token_emb + position_emb

    if padding_mask is None:
        padding_mask = (input_ids == PAD)

    x = self.encoder(
        x,
        src_key_padding_mask=padding_mask
    )

    logits = self.lm_head(x)

    return logits


# In[40]:


# Alors là, on met le modèle en mode évaluation, puis on désactive la rétropropagation des gradients pour économiser de la mémoire et accélérer les calculs. Ensuite, on passe les entrées masquées de validation à travers le modèle pour obtenir les logits, puis on transforme ces logits en probabilités à l'aide de la fonction softmax. Enfin, on parcourt chaque phrase de validation et chaque position sélectionnée pour afficher les trois propositions les plus probables pour chaque mot manquant, ainsi que le mot original correspondant
model_bert.eval()

with torch.no_grad():
    x = X_val.clone()
    pad_mask = (x == PAD)

    x_modified = x.clone()
    x_modified[pad_mask] = UNK

    logits_original = model_bert(x, padding_mask=pad_mask)
    logits_modified = model_bert(x_modified, padding_mask=pad_mask)

    positions_utiles = ~pad_mask

    difference = (
        logits_original[positions_utiles] -
        logits_modified[positions_utiles]
    ).abs().max().item()

    print("Différence maximale :", difference)
    print(
        "Test réussi :",
        torch.allclose(
            logits_original[positions_utiles],
            logits_modified[positions_utiles],
            atol=1e-5,
            rtol=1e-5
        )
    )


# 1. Pourquoi BERT peut-il utiliser le contexte à droite du mot masqué ?
# BERT utilise un mécanisme d'attention bidirectionnelle (Bidirectional Attention). Contrairement à GPT, il peut prendre en compte simultanément les mots situés à gauche et à droite du mot masqué pour comprendre son contexte et retrouver le mot manquant.
# 
# Exemple : « Le chat dort sur le [MASK]. »
# 
# BERT utilise les mots avant et après le mot masqué pour prédire le mot le plus probable.
# 2. Pourquoi calculer la perte uniquement sur les positions sélectionnées ?
# La perte est calculée uniquement sur les positions sélectionnées parce que l'objectif de BERT est de retrouver les mots masqués ou sélectionnés pendant la corruption des données.
# 
# Cela évite de pénaliser le modèle sur les mots qui étaient déjà visibles et lui permet de concentrer son apprentissage sur la reconstruction des mots originaux.
# 3. Pourquoi ce modèle ne génère-t-il pas directement du texte de la même manière que GPT ?
# BERT est conçu pour comprendre le contexte et reconstruire des mots manquants grâce à son attention bidirectionnelle. Il prédit les mots masqués sans suivre un ordre de génération particulier.
# 
# GPT, en revanche, utilise une attention causale et prédit le prochain token à partir des tokens précédents. Il peut donc générer du texte progressivement, mot après mot ou token après token.



