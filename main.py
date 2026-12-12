"""
Transformers Lab : API FastAPI

Lancer (depuis le dossier backend/) :
    pip install fastapi uvicorn torch
    uvicorn main:app --reload --port 8000

Tant qu'un adaptateur n'est pas branché, son endpoint répond 501 et le
frontend retombe automatiquement en mode démo pour cette page.
"""
import sys
from functools import lru_cache
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent        # archi_transformers/

sys.path.insert(0, str(ROOT))                       # pour importer vos modules
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

app = FastAPI(title="Transformers Lab API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5500", "http://127.0.0.1:5500"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------
# Schémas des requêtes (doivent correspondre à app.js)
# --------------------------------------------------------------------------
class EnergyIn(BaseModel):
    series: list[float] = Field(min_length=2)
    horizon: int = Field(24, ge=1, le=168)


class GptIn(BaseModel):
    prompt: str
    max_tokens: int = Field(80, ge=1, le=500)
    temperature: float = Field(0.8, gt=0, le=2)


class BertIn(BaseModel):
    text: str
    top_k: int = Field(3, ge=1, le=10)


# --------------------------------------------------------------------------
# Chargement des modèles : À ADAPTER à votre code
# --------------------------------------------------------------------------
@lru_cache(maxsize=1)
def load_energy():
    # from energy_transformer.energy_transformer import EnergyTransformer
    # model = EnergyTransformer(...)                       # mêmes hyperparamètres qu'à l'entraînement
    # model.load_state_dict(torch.load(ROOT / "energy_transformer" / "weights.pt", map_location=DEVICE))
    # return model.to(DEVICE).eval()
    raise NotImplementedError


@lru_cache(maxsize=1)
def load_gpt():
    # from mini_gpt.mini_gpt import MiniGPT
    # + votre tokenizer (caractères ? BPE ?) construit depuis mini_gpt/corpus.txt
    raise NotImplementedError


@lru_cache(maxsize=1)
def load_bert():
    # from mini_bert.mini_bert import MiniBERT
    raise NotImplementedError


def get(loader, name):
    try:
        return loader()
    except NotImplementedError:
        raise HTTPException(501, f"{name} : adaptateur non branché dans main.py")
    except Exception as e:                                # poids manquants, import cassé...
        raise HTTPException(500, f"{name} : {e}")


# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------
@app.get("/health")
def health():
    return {"ok": True, "device": DEVICE}


@app.post("/predict/energy")
@torch.no_grad()
def predict_energy(body: EnergyIn):
    model = get(load_energy, "EnergyTransformer")
    x = torch.tensor(body.series, dtype=torch.float32)
    mu, sd = x.mean(), x.std() + 1e-8                     # normalisation sur la fenêtre reçue
    window = ((x - mu) / sd).view(1, -1, 1).to(DEVICE)    # (batch, temps, features)

    out = []
    while len(out) < body.horizon:                        # prévision récursive si besoin
        step = model(window).flatten()                    # ADAPTER si votre sortie diffère
        out += step.tolist()
        window = torch.cat([window, step.view(1, -1, 1)], dim=1)[:, -len(body.series):]
    forecast = (torch.tensor(out[: body.horizon]) * sd + mu).tolist()
    return {"forecast": forecast}


@app.post("/generate/gpt")
@torch.no_grad()
def generate_gpt(body: GptIn):
    model = get(load_gpt, "MiniGPT")
    # Exemple si votre classe expose generate() et un tokenizer encode/decode :
    # ids = tokenizer.encode(body.prompt)
    # out = model.generate(torch.tensor([ids], device=DEVICE),
    #                      max_new_tokens=body.max_tokens, temperature=body.temperature)
    # return {"text": tokenizer.decode(out[0].tolist())}
    raise HTTPException(501, "MiniGPT : generate() à brancher")


@app.post("/fill/bert")
@torch.no_grad()
def fill_bert(body: BertIn):
    model = get(load_bert, "MiniBERT")
    if "[MASK]" not in body.text:
        raise HTTPException(422, "Le texte doit contenir [MASK]")
    # ids = tokenizer.encode(body.text)                  # [MASK] -> id du token de masque
    # logits = model(torch.tensor([ids], device=DEVICE))[0, ids.index(mask_id)]
    # probs = torch.softmax(logits, dim=-1)
    # top = torch.topk(probs, body.top_k)
    # return {"predictions": [{"token": tokenizer.decode([i]), "score": p}
    #                         for p, i in zip(top.values.tolist(), top.indices.tolist())]}
    raise HTTPException(501, "MiniBERT : prédiction à brancher")