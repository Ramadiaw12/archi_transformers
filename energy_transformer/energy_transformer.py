#!/usr/bin/env python
# coding: utf-8

# ## Importation des library

# In[2]:


import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import TensorDataset, DataLoader
from copy import deepcopy


# In[3]:


# Alors là, nous allons charger les données de consommation électrique, les transformer en une série temporelle, puis découper cette série en ensembles d'entraînement, de validation et de test. 
# Nous allons également normaliser les données et préparer des séquences pour l'apprentissage.  

df = pd.read_csv(
    "household_power_consumption.txt",
    sep=";",
    na_values=["?"],
    low_memory=False,
)

# les dates et heures sont combinées en un seul objet datetime pour faciliter le traitement ultérieur
df["datetime"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    format="%d/%m/%Y %H:%M:%S",
)
# alors là , nous convertissons la colonne "Global_active_power" en valeurs numériques, en gérant les erreurs de conversion. Ensuite, nous définissons l'index de la série temporelle sur la colonne datetime pour faciliter le resampling et l'analyse temporelle
puissance = pd.to_numeric(df["Global_active_power"], errors="coerce")
puissance.index = pd.DatetimeIndex(df["datetime"])

# Puissance moyenne horaire : conserver les heures suffisamment renseignées.
horaire = puissance.resample("h").agg(["mean", "count"])
serie = horaire["mean"].where(horaire["count"] >= 45)

# Découpage chronologique : 70 % entraînement, 15 % validation, 15 % test.
n = len(serie)
fin_train = int(0.70 * n)
fin_val = int(0.85 * n)

# Normalisation calculée uniquement sur l'entraînement.
moyenne = serie.iloc[:fin_train].mean()
ecart_type = serie.iloc[:fin_train].std()
valeurs = ((serie - moyenne) / ecart_type).to_numpy()

# Une entrée contient 24 heures consécutives.
# Écarter les fenêtres comportant des valeurs manquantes.
fenetre = 24
X, y, dates_cibles = [], [], []

# Pour chaque position dans la série, nous extrayons une séquence de 24 heures et la valeur cible correspondante
for i in range(fenetre, n):
    sequence = valeurs[i - fenetre:i]
    cible = valeurs[i]
    # on conditionne l'ajout de la séquence et de la cible aux listes X et y uniquement si toutes les valeurs sont finies (non NaN ou infinies). Cela garantit que nous n'incluons pas de séquences avec des valeurs manquantes dans notre ensemble de données
    if np.isfinite(sequence).all() and np.isfinite(cible):
        X.append(sequence)
        y.append(cible)
        dates_cibles.append(i)
# Là, nous transformons les listes X et y en tenseurs PyTorch et nous ajoutons une dimension supplémentaire pour correspondre à la forme attendue par le modèle. 
# Ensuite, nous créons des masques pour séparer les données en ensembles d'entraînement, de validation et de test en fonction des indices de dates cibles. Enfin, nous utilisons ces masques pour créer des DataLoaders PyTorch pour chaque ensemble de données.
X = torch.tensor(np.array(X), dtype=torch.float32).unsqueeze(-1)
y = torch.tensor(np.array(y), dtype=torch.float32).unsqueeze(-1)
dates_cibles = np.array(dates_cibles)

# ici , nous créons des masques pour séparer les données en ensembles d'entraînement, de validation et de test en fonction des indices de dates cibles
train_mask = dates_cibles < fin_train
val_mask = (dates_cibles >= fin_train) & (dates_cibles < fin_val)
test_mask = dates_cibles >= fin_val

# data loaders pour entraînement, validation et test
train_loader = DataLoader(
    TensorDataset(X[train_mask], y[train_mask]),
    batch_size=64,
    shuffle=True,
)
# data loaders pour validation et test
val_loader = DataLoader(
    TensorDataset(X[val_mask], y[val_mask]),
    batch_size=64,
)
# et là , nous créons un DataLoader pour l'ensemble de test en utilisant les données correspondantes à partir des tenseurs X et y, en appliquant le masque de test pour sélectionner uniquement les échantillons de test. Le DataLoader est configuré avec une taille de lot de 64, ce qui signifie que les données seront traitées par lots de 64 échantillons lors de l'évaluation du modèle sur l'ensemble de test.
test_loader = DataLoader(
    TensorDataset(X[test_mask], y[test_mask]),
    batch_size=64,
)


# #### 0.1 Encodage positionnel

# In[4]:


# Alors là, nous définissons une classe PositionalEncoding qui hérite de nn.Module. Cette classe est utilisée pour ajouter un encodage positionnel aux entrées du modèle Transformer. 
# L'encodage positionnel permet au modèle de prendre en compte l'ordre des éléments dans la séquence d'entrée, ce qui est crucial pour les tâches de traitement de séquences comme la prévision de séries temporelles.
class PositionalEncoding(nn.Module):

    # fonction d'initialisation de la classe PositionalEncoding. Elle prend en entrée deux paramètres : d_model (la dimension des vecteurs d'entrée) et max_len (la longueur maximale des séquences)
    def __init__(self, d_model=32, max_len=24):
        super().__init__()

        pe = torch.zeros(max_len, d_model)

        position = torch.arange(
            max_len, dtype=torch.float32
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-np.log(10000.0) / d_model)
        )
        # ici, nous calculons les valeurs de l'encodage positionnel en utilisant des fonctions sinusoïdales et cosinus pour chaque dimension du vecteur d'entrée. Les valeurs sont ensuite stockées dans le tenseur pe, qui est enregistré comme un buffer du module pour être utilisé lors de la propagation avant.
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


# #### 0.2 Architecture EnergyTransformer

# In[5]:


# ici on definit la classe EnergyTransformer qui hérite de nn.Module. Cette classe représente un modèle Transformer pour la prévision de séries temporelles. Le modèle prend en entrée des séquences de consommation électrique et produit une prédiction pour la valeur cible correspondante.
class EnergyTransformer(nn.Module):

    def __init__(self):
        super().__init__()

        # Projection : 1 dimension vers 32
        self.projection = nn.Linear(1, 32)

        # Encodage positionnel
        self.positional_encoding = PositionalEncoding(
            d_model=32,
            max_len=24
        )

        # Définition d'une couche Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=32,
            nhead=4,
            dim_feedforward=128,
            dropout=0.1,
            batch_first=True
        )

        # Empilement de deux couches
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )

        # Couche de sortie
        self.fc = nn.Linear(32, 1)

    def forward(self, x):

        x = self.projection(x)

        x = self.positional_encoding(x)

        x = self.transformer(x)

        # Récupérer la représentation de la dernière heure
        x = x[:, -1, :]

        x = self.fc(x)

        return x


# #### 1. Entraîner avec Adam, un taux d’apprentissage de 0.001 et une perte MSE, pendant au maximum 20 époques

# In[6]:


# Définir le périphérique de calcul
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Initialiser le modèle
model = EnergyTransformer().to(device)

# Fonction de perte : MSE
criterion = nn.MSELoss()

# Optimiseur Adam
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# Nombre maximal d'époques
max_epochs = 20

print("Device :", device)
print("Modèle :", model)
print("Optimiseur : Adam")
print("Learning rate : 0.001")
print("Fonction de perte : MSE")
print("Nombre maximal d'époques :", max_epochs)


# #### 1.2. Entraînement pendant 20 époques maximum &

# ### 2. Conserver le modèle ayant la meilleure perte de validation

# In[7]:


import copy

best_val_loss = float("inf")
best_model_state = None
best_epoch = 0


# In[8]:


import copy
# Initialisation des variables pour le suivi des pertes et du meilleur modèle
best_val_loss = float("inf")
best_model_state = None

train_losses = []
val_losses = []

# Boucle d'entraînement pour un nombre maximal d'époques défini par max_epochs. À chaque époque, le modèle est entraîné sur l'ensemble d'entraînement, puis évalué sur l'ensemble de validation. Les pertes d'entraînement et de validation sont calculées et stockées pour le suivi. Si la perte de validation actuelle est meilleure que la meilleure perte de validation précédente, les poids du modèle sont sauvegardés. Enfin, les meilleurs poids sont restaurés après toutes les époques.
for epoch in range(max_epochs):

    #  Entraînement 
    model.train()
    perte_train = 0.0

    # alors là, nous itérons sur les lots de données d'entraînement en utilisant le DataLoader train_loader. Pour chaque lot, nous transférons les entrées et les cibles vers le périphérique de calcul (CPU ou GPU), puis nous effectuons une passe avant à travers le modèle pour obtenir les prédictions. Ensuite, nous calculons la perte entre les prédictions et les cibles réelles, effectuons une rétropropagation pour mettre à jour les poids du modèle, et accumulons la perte totale pour l'ensemble d'entraînement. 
    # Enfin, nous normalisons la perte totale par le nombre d'échantillons dans l'ensemble d'entraînement
    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        # Réinitialiser les gradients
        optimizer.zero_grad()

        predictions = model(X_batch)
        perte = criterion(predictions, y_batch)

        # Rétropropagation et mise à jour des poids
        perte.backward()
        optimizer.step()

        perte_train += perte.item() * X_batch.size(0)

    # on normalise la perte totale d'entraînement par le nombre d'échantillons dans l'ensemble d'entraînement pour obtenir la perte moyenne d'entraînement
    perte_train /= len(train_loader.dataset)

    # Validation
    model.eval()
    perte_val = 0.0

    # ici nous utilisons torch.no_grad() pour désactiver le calcul des gradients pendant l'évaluation du modèle sur l'ensemble de validation. Cela permet d'économiser de la mémoire et d'accélérer le processus d'évaluation, car nous n'avons pas besoin de calculer les gradients pour la rétropropagation lors de l'évaluation.
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            predictions = model(X_batch)
            perte = criterion(predictions, y_batch)

            perte_val += perte.item() * X_batch.size(0)
    # on normalise la perte totale de validation par le nombre d'échantillons dans l'ensemble de validation pour obtenir la perte moyenne de validation
    perte_val /= len(val_loader.dataset)

    #values.append(perte_val)
    train_losses.append(perte_train)
    val_losses.append(perte_val)

    # Conserver le modèle ayant la meilleure perte de validation
    if perte_val < best_val_loss:
        best_val_loss = perte_val
        best_model_state = copy.deepcopy(model.state_dict())
        best_epoch = epoch + 1
    # on affiche les pertes d'entraînement et de validation pour chaque époque, ainsi que l'indice de l'époque actuelle. Cela permet de suivre la progression de l'entraînement du modèle au fil des époques
    print(
        f"Époque [{epoch + 1}/20] "
        f"| Train Loss: {perte_train:.4f} "
        f"| Val Loss: {perte_val:.4f}"
    )
    print(f"Meilleure époque : {best_epoch}")
    print(f"Meilleure perte de validation : {best_val_loss:.4f}")

# Restaurer les meilleurs poids parmi les 20 époques
model.load_state_dict(best_model_state)


# #### 3. Revenir à l’échelle originale avec valeur * ecart_type + moyenne!

# In[9]:


# Ici nous allons évaluer le modèle sur l'ensemble de test. Nous mettons le modèle en mode évaluation avec model.eval(), puis nous désactivons le calcul des gradients avec torch.no_grad() pour économiser de la mémoire et accélérer le processus. Ensuite, nous itérons sur les lots de données de test, effectuons des prédictions avec le modèle, et stockons les prédictions et les observations réelles pour une analyse ultérieure
model.eval()

predictions = []
observations = []

# avec no grad, nous désactivons le calcul des gradients pour économiser de la mémoire et accélérer le processus d'évaluation. Ensuite, nous itérons sur les lots de données de test, effectuons des prédictions avec le modèle, et stockons les prédictions et les observations réelles pour une analyse ultérieure
with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch = X_batch.to(device)

        pred = model(X_batch)

        predictions.extend(pred.cpu().numpy())
        observations.extend(y_batch.numpy())


# In[11]:


# Convertir les listes en tableaux NumPy
predictions = np.array(predictions).reshape(-1)
observations = np.array(observations).reshape(-1)

# Revenir à l'échelle originale (kW)
predictions_kw = predictions * ecart_type + moyenne
observations_kw = observations * ecart_type + moyenne

print("Premières prédictions (kW) :", predictions_kw[:10])
print("Valeurs réelles (kW) :", observations_kw[:10])


# #### 4. Calculer la MAE et la RMSE en kW sur le test!

# In[12]:


from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# Calcul de la MAE
mae = mean_absolute_error(observations_kw, predictions_kw)

# Calcul de la RMSE
rmse = np.sqrt(mean_squared_error(observations_kw, predictions_kw))

print(f"MAE du Transformer : {mae:.4f} kW")
print(f"RMSE du Transformer : {rmse:.4f} kW")


# In[12]:


# Série de puissance en kW
power_column = "Global_active_power" 

serie_kw = df[power_column].astype("float32").to_numpy()

# Vérifier les données
print("Nombre de mesures :", len(serie_kw))
print("Valeurs manquantes :", np.isnan(serie_kw).sum())


# In[ ]:





# #### 5. Comparer avec deux références :

# ##### **1. Baseline 1 : Persistance**

# In[13]:


# Récupérer les données de test
X_test = X[test_mask]

# Baseline persistance : dernière valeur observée
pred_persistance = X_test[:, -1, 0].numpy()

# Dénormaliser
pred_persistance_kw = pred_persistance * ecart_type + moyenne

# Calculer les métriques
mae_persistance = mean_absolute_error(
    observations_kw, pred_persistance_kw
)

rmse_persistance = np.sqrt(
    mean_squared_error(observations_kw, pred_persistance_kw)
)


# ##### **Baseline 2 : Référence journalière**

# In[14]:


# Baseline journalière : valeur observée 24 heures auparavant
pred_journaliere = X_test[:, 0, 0].numpy()

# Dénormaliser
pred_journaliere_kw = pred_journaliere * ecart_type + moyenne

# Calculer les métriques
mae_journaliere = mean_absolute_error(
    observations_kw, pred_journaliere_kw
)

rmse_journaliere = np.sqrt(
    mean_squared_error(observations_kw, pred_journaliere_kw)
)


# ##### **Comparer les trois modèles**

# In[15]:


import pandas as pd

resultats = pd.DataFrame({
    "Modèle": [
        "Transformer",
        "Persistance",
        "Référence journalière"
    ],
    "MAE (kW)": [
        mae,
        mae_persistance,
        mae_journaliere
    ],
    "RMSE (kW)": [
        rmse,
        rmse_persistance,
        rmse_journaliere
    ]
})

print(resultats.to_string(index=False))


# ##### **Comment interpréter les résultats ?**
# - Si le Transformer possède les MAE et RMSE les plus faibles, il réalise de meilleures prédictions que les deux baselines.
# - Si la persistance est meilleure, cela signifie que la dernière consommation observée est déjà un excellent indicateur de la consommation suivante.
# - Si la référence journalière est meilleure, les habitudes quotidiennes apportent une information importante.

# #### 6. Visualisation

# In[16]:


# Nombre d'heures à afficher : 7 jours
n_heures = 7 * 24

# Récupérer les dates correspondant aux observations du test
test_dates = dates_cibles[test_mask]

# Sélectionner les 168 premières heures du test
dates_plot = serie.index[test_dates[:n_heures]]

# Sélectionner les observations réelles
observations_plot = observations_kw[:n_heures]

# Sélectionner les prédictions du Transformer
predictions_plot = predictions_kw[:n_heures]


# In[17]:


assert len(dates_plot) == 168, "Il manque des observations."
assert (dates_plot.to_series().diff().dropna() == pd.Timedelta(hours=1)).all(), \
    "Les observations sélectionnées ne sont pas consécutives."


# In[20]:


import numpy as np
import torch
import matplotlib.pyplot as plt

N_HEURES = 7 * 24  # 168 heures
WINDOW = 24        # 24 mesures précédentes

# Passer le modèle en mode évaluation
model.eval()

predictions_plot = []
observations_plot = []
dates_plot = []

# Récupérer les indices des cibles du test
test_indices = dates_cibles[test_mask]

# Vérifier qu'on dispose de suffisamment de données
assert len(test_indices) >= N_HEURES, "Pas assez de données pour 7 jours."

# Choisir un bloc de 168 heures consécutives
debut = next(
    i for i in range(len(test_indices) - N_HEURES + 1)
    if np.all(np.diff(test_indices[i:i + N_HEURES]) == 1)
)

indices_plot = test_indices[debut:debut + N_HEURES]

with torch.no_grad():
    for t in indices_plot:

        # Récupérer les 24 observations réellement précédentes
        x = valeurs[t - WINDOW:t]

        # Transformer en tenseur de forme (1, 24, 1)
        x = torch.tensor(
            x,
            dtype=torch.float32
        ).unsqueeze(0).unsqueeze(-1).to(device)

        # Prédiction normalisée
        y_pred = model(x).squeeze().cpu().item()

        # Dénormaliser la prédiction
        y_pred_kw = y_pred * ecart_type + moyenne

        # Récupérer l'observation réelle et la dénormaliser
        y_real_kw = valeurs[t] * ecart_type + moyenne

        predictions_plot.append(y_pred_kw)
        observations_plot.append(y_real_kw)

        # Récupérer la date et l'heure de la cible
        dates_plot.append(serie.index[t])


# In[21]:


import matplotlib.dates as mdates
import pandas as pd

dates = pd.to_datetime(dates_plot)
obs = np.array(observations_plot)
pred = np.array(predictions_plot)

mae = np.mean(np.abs(obs - pred))
rmse = np.sqrt(np.mean((obs - pred) ** 2))

fig, ax = plt.subplots(figsize=(16, 6))

ax.plot(dates, obs, label="Consommation réelle",
        color="#1f77b4", linewidth=2)
ax.plot(dates, pred, label="Prédictions Transformer",
        color="#e63946", linewidth=2, linestyle="--")
ax.fill_between(dates, obs, pred, color="#e63946", alpha=0.12, label="Écart")

# Axe en heures
ax.xaxis.set_major_locator(mdates.HourLocator(interval=12))
ax.xaxis.set_minor_locator(mdates.HourLocator(interval=1))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m\n%Hh"))

# Séparateurs de jours (minuit)
for d in pd.date_range(dates[0].normalize() + pd.Timedelta(days=1), dates[-1], freq="D"):
    ax.axvline(d, color="gray", linestyle=":", alpha=0.5)

ax.set_title(
    f"Prédictions heure par heure vs observations – 7 jours de test\n"
    f"MAE = {mae:.3f} kW  |  RMSE = {rmse:.3f} kW",
    fontsize=15, fontweight="bold", pad=15
)
ax.set_xlabel("Date et heure", fontsize=12)
ax.set_ylabel("Puissance active globale (kW)", fontsize=12)

ax.grid(which="major", alpha=0.4)
ax.grid(which="minor", alpha=0.12, linestyle=":")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=11, loc="upper right")
ax.margins(x=0.01)

plt.tight_layout()
plt.show()


# L'évaluation est réalisée selon une stratégie de prévision à un pas (one-step-ahead forecasting). Pour chaque heure cible, le modèle reçoit les 24 dernières mesures réellement observées afin de prédire la consommation de l'heure suivante. Les fenêtres d'entrée sont ensuite actualisées avec les nouvelles observations réelles, et non avec les prédictions précédentes. Les performances sont visualisées sur une période de sept jours consécutifs du jeu de test.

# # 4. Questions de réflexion
# 
# ## 4.1. Le Transformer améliore-t-il les deux références ?
# 
# Pour évaluer les performances du Transformer, nous comparons ses résultats à deux modèles de référence : la persistance et la référence journalière. Cette comparaison repose sur deux métriques : la MAE (Mean Absolute Error) et la RMSE (Root Mean Squared Error).
# 
# Une diminution de ces deux erreurs indique une amélioration des capacités prédictives du Transformer.
# 
# - Si le Transformer présente une MAE et une RMSE inférieures à celles des deux références, il offre de meilleures performances.
# - Si la persistance obtient de meilleurs résultats, cela signifie que la dernière consommation observée constitue déjà un bon indicateur de la consommation suivante.
# - Si la référence journalière est meilleure, cela suggère que les habitudes quotidiennes jouent un rôle important dans la consommation électrique.
# 
# La conclusion doit donc être établie à partir des résultats expérimentaux obtenus sur le jeu de test.
# 
# ## 4.2. Une fenêtre de 168 heures permet-elle de mieux capturer les habitudes hebdomadaires ?
# 
# L'utilisation actuelle d'une fenêtre de 24 heures permet au modèle d'observer une journée complète de consommation électrique. En revanche, une fenêtre de 168 heures correspond à sept jours consécutifs et permettrait d'exploiter un historique hebdomadaire complet.
# 
# Cette approche pourrait présenter plusieurs avantages :
# 
# - Identifier les différences de consommation entre les jours ouvrables et les week-ends.
# - Détecter les habitudes de consommation qui se répètent chaque semaine.
# - Mieux comprendre les variations liées aux activités hebdomadaires des occupants.
# 
# Cependant, une séquence plus longue augmente le coût computationnel du mécanisme d'attention du Transformer et nécessite davantage de ressources mémoire.
# 
# Ainsi, une fenêtre de 168 heures pourrait améliorer la qualité des prédictions en intégrant des dépendances temporelles hebdomadaires. Toutefois, son intérêt doit être vérifié expérimentalement en comparant ses performances à celles de la fenêtre de 24 heures.
# 
# ## 4.3. Quel serait l'intérêt d'ajouter l'heure de la journée et le jour de la semaine ?
# 
# Actuellement, le modèle utilise uniquement les valeurs historiques de consommation électrique. Il ne dispose pas explicitement d'informations sur le moment auquel chaque mesure a été enregistrée.
# 
# L'ajout de variables temporelles permettrait d'enrichir les informations fournies au Transformer :
# 
# - **L'heure de la journée :** permettrait d'identifier les habitudes de consommation selon les périodes de la journée, notamment le matin, l'après-midi et le soir.
# - **Le jour de la semaine :** permettrait de distinguer les comportements des jours ouvrables de ceux des week-ends.
# 
# Pour intégrer ces variables, un encodage cyclique utilisant les fonctions sinus et cosinus pourrait être employé.
# 
# Pour l'heure :
# 
# \[
# h_{sin}=\sin\left(\frac{2\pi h}{24}\right)
# \]
# 
# \[
# h_{cos}=\cos\left(\frac{2\pi h}{24}\right)
# \]
# 
# Pour le jour de la semaine :
# 
# \[
# j_{sin}=\sin\left(\frac{2\pi j}{7}\right)
# \]
# 
# \[
# j_{cos}=\cos\left(\frac{2\pi j}{7}\right)
# \]
# 
# Cet encodage permet de représenter le caractère cyclique du temps, notamment la continuité entre 23 h et 0 h, ainsi qu'entre dimanche et lundi.
# 
# L'intégration de ces variables pourrait donc améliorer la capacité du modèle à identifier les comportements périodiques et à anticiper les variations de consommation électrique.
# 
# ## 4.4. Pourquoi faut-il normaliser les données uniquement à partir de l'entraînement ?
# 
# La normalisation est une étape importante du prétraitement des données, car elle permet de ramener les valeurs dans une échelle adaptée à l'apprentissage du modèle.
# 
# Dans notre projet, la moyenne et l'écart-type sont calculés uniquement sur les données d'entraînement :
# 
# \[
# x_{normalisé}=\frac{x-\mu_{train}}{\sigma_{train}}
# \]
# 
# Cette méthode permet d'éviter le phénomène de fuite de données (*Data Leakage*).
# 
# En effet, utiliser les données de validation ou de test pour calculer les paramètres de normalisation introduirait indirectement des informations provenant de données que le modèle ne doit pas connaître pendant son apprentissage.
# 
# La bonne démarche consiste donc à :
# 
# 1. Calculer la moyenne et l'écart-type uniquement sur l'ensemble d'entraînement.
# 2. Normaliser les données d'entraînement avec ces paramètres.
# 3. Appliquer exactement les mêmes paramètres aux données de validation et de test.
# 
# Cette approche garantit une évaluation plus réaliste de la capacité de généralisation du modèle sur des données inconnues.
# 
# ## 4.5. La cible étant une puissance moyenne en kW, comment adapter la préparation pour prédire une énergie consommée en kWh ?
# 
# Dans notre projet, la variable `Global_active_power` représente la puissance active moyenne consommée, exprimée en kilowatts (kW).
# 
# Pour prédire une énergie consommée en kilowattheures (kWh), il faut tenir compte de la durée pendant laquelle cette puissance est consommée.
# 
# La relation physique utilisée est :
# 
# \[
# E=P\times\Delta t
# \]
# 
# Avec :
# 
# - \(E\) : énergie consommée en kWh.
# - \(P\) : puissance moyenne en kW.
# - \(\Delta t\) : durée en heures.
# 
# Par exemple, si la puissance moyenne consommée pendant une heure est de 2 kW, l'énergie consommée est :
# 
# \[
# E=2\times1=2\ kWh
# \]
# 
# Dans notre cas, les données sont agrégées par intervalles d'une heure. L'énergie consommée pendant chaque intervalle est donc numériquement égale à la puissance moyenne multipliée par une heure.
# 
# Pour des intervalles de 30 minutes, il faudrait en revanche multiplier la puissance moyenne par 0,5 heure.
# 
# Ainsi, pour adapter le projet à la prédiction d'énergie, il faudrait construire une variable cible représentant l'énergie consommée sur chaque intervalle, en intégrant la puissance moyenne sur la durée correspondante. Cette adaptation permettrait de conserver une interprétation physique correcte des prédictions en kWh.

# 
