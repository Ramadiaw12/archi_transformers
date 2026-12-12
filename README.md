<div align="center">

<img src="banner.svg" alt="Transformers Lab – One Architecture. Three Learning Paradigms." width="100%"/>

<br/>

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white&labelColor=0b1030)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white&labelColor=0b1030)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Architecture-Transformer-a855f7?style=for-the-badge&labelColor=0b1030)](https://arxiv.org/abs/1706.03762)
[![Deep Learning](https://img.shields.io/badge/Deep%20Learning-Educational-22d3ee?style=for-the-badge&labelColor=0b1030)](#-introduction--motivation)
[![License](https://img.shields.io/badge/License-MIT-6366f1?style=for-the-badge&labelColor=0b1030)](#-license--credits)

**Three from-scratch Transformer implementations in PyTorch — time-series forecasting, autoregressive text generation, and masked language modeling.**

[Overview](#-introduction--motivation) · [Models](#-the-three-models) · [Quick Start](#-installation) · [Results](#-experimental-results--interpretation) · [Roadmap](#-future-improvements)

</div>

---

## 📑 Table of Contents

1. [Introduction & Motivation](#-introduction--motivation)
2. [Learning Objectives](#-learning-objectives)
3. [The Three Models](#-the-three-models)
4. [Comparative Overview](#-comparative-overview)
5. [Causal vs. Bidirectional Attention](#-causal-vs-bidirectional-attention)
6. [Technical Architecture](#-technical-architecture)
7. [General Pipeline](#-general-pipeline)
8. [Repository Structure](#-repository-structure)
9. [Installation](#-installation)
10. [Running the Experiments](#-running-the-experiments)
11. [Experimental Results & Interpretation](#-experimental-results--interpretation)
12. [Challenges & Lessons Learned](#-challenges--lessons-learned)
13. [Future Improvements](#-future-improvements)
14. [Technologies Used](#-technologies-used)
15. [License & Credits](#-license--credits)

---

## 🧭 Introduction & Motivation

The Transformer is often presented as a single monolithic idea. In practice, it is a **flexible building block**: the same ingredients — embeddings, positional information, self-attention, feed-forward layers, residual connections — can be rearranged and constrained to solve very different problems.

**Transformers Lab** is a hands-on study of that flexibility. Rather than relying on high-level libraries, each model is implemented in **Python and PyTorch** so that every design decision (the mask, the loss, the tokenization, the evaluation protocol) is visible and testable.

> **One Architecture. Three Learning Paradigms.**
>
> - 🔮 **Learn from the past to predict the future** → time-series forecasting
> - ✍️ **Learn from previous tokens to generate the next one** → autoregressive language modeling
> - 🧩 **Learn from both directions to reconstruct missing information** → masked language modeling

> [!NOTE]
> These are **educational, small-scale models**. They are not reproductions of GPT or BERT at industrial scale, and they are not intended to compete with production systems. Their value is in making the mechanics understandable and reproducible.

---

## 🎯 Learning Objectives

### Pedagogical
- Understand how **self-attention** works and how a **mask** changes what a model is allowed to see.
- See why **positional information** is required, and how it is injected for numeric sequences and for text.
- Distinguish three training paradigms: **forecasting**, **autoregressive generation**, and **masked language modeling**.
- Learn how the **loss function and data preparation** define the task as much as the architecture does.

### Technical
- Implement Transformer blocks in PyTorch (multi-head attention, feed-forward, residual connections, normalization).
- Build task-specific data pipelines: sliding windows, character tokenization, word tokenization with special tokens.
- Apply sound evaluation practices: **baselines** for forecasting, **sampling temperature** for generation, **selective loss and Top-k accuracy** for MLM.
- Run a **sanity check on padding invariance** to verify that the model does not leak information through padded positions.

---

## 🧠 The Three Models

### ⚡ 1. EnergyTransformer — Time Series Forecasting

Predicts future **electricity consumption** from a window of past observations.

- Exploits **temporal dependencies** across the input window.
- Uses **positional encoding** so the model knows the order of time steps.
- **Transformer Encoder** with **multi-head self-attention**.
- Evaluated with **MAE** and **RMSE**.
- Compared against two reference methods: a **persistence baseline** and a **daily baseline**.

*Why it matters:* a forecasting model is only meaningful relative to simple baselines. Beating (or failing to beat) persistence is the first honest test.

### ✍️ 2. MiniGPT — Autoregressive Text Generation

Generates text **one character at a time**.

- **Character-level tokenization**.
- **Token embeddings + position embeddings**.
- **Causal (masked) self-attention**: each position only sees itself and earlier positions.
- **2 Transformer blocks**, **4 attention heads**.
- Trained with **`CrossEntropyLoss`** to predict the next character.
- Text sampled at several **temperatures (0.5, 1.0, 1.5)** to illustrate the trade-off between coherence and diversity.

### 🧩 3. MiniBERT — Masked Language Modeling

Reconstructs **masked words** using context from both sides.

- **Word-level tokenization** with special tokens: `PAD`, `UNK`, `CLS`, `SEP`, `MASK`.
- **15 %** of tokens are selected for prediction. Of those:
  - **80 %** are replaced by `MASK`
  - **10 %** are replaced by a random token
  - **10 %** are left unchanged
- **Bidirectional self-attention**.
- **2 Transformer Encoder layers**, **4 attention heads**.
- Loss computed **only on the selected positions**.
- Evaluated with **accuracy** and **Top-3 accuracy**.
- Includes a **padding-invariance check**: predictions must not change when the values stored at `PAD` positions change.

---

## 📊 Comparative Overview

| Model | Task type | Prediction target | Attention type | Loss function | Evaluation metrics |
|---|---|---|---|---|---|
| **EnergyTransformer** | Time-series forecasting (regression) | Future electricity consumption value(s) | Bidirectional self-attention over the *observed* input window (Transformer Encoder) | Regression loss `[to be confirmed from the code, e.g. MSE / L1]` | MAE, RMSE — compared with persistence and daily baselines |
| **MiniGPT** | Autoregressive text generation | Next character | **Causal** (masked) self-attention | `CrossEntropyLoss` | Training/validation loss, qualitative samples at T = 0.5 / 1.0 / 1.5 |
| **MiniBERT** | Masked language modeling | Original token at masked positions | **Bidirectional** self-attention | Cross-entropy on selected positions only | Accuracy, Top-3 accuracy, padding-invariance check |

> [!IMPORTANT]
> These three models do **not** solve the same problem. They share a core architecture, but differ in input representation, masking, objective, and evaluation. Metrics are **not comparable across models**.

---

## 🔍 Causal vs. Bidirectional Attention

The difference is the **attention mask** — everything else in the block can stay the same.

```
Causal (MiniGPT)                 Bidirectional (MiniBERT / EnergyTransformer encoder)

     t1 t2 t3 t4                      t1 t2 t3 t4
t1 [  ■  ·  ·  · ]              t1 [  ■  ■  ■  ■ ]
t2 [  ■  ■  ·  · ]              t2 [  ■  ■  ■  ■ ]
t3 [  ■  ■  ■  · ]              t3 [  ■  ■  ■  ■ ]
t4 [  ■  ■  ■  ■ ]              t4 [  ■  ■  ■  ■ ]

■ = allowed to attend   · = masked
```

| | Causal attention | Bidirectional attention |
|---|---|---|
| Visible context | Past and current positions only | Entire sequence |
| Why | Prevents the model from "seeing the answer" when predicting the next token | Missing information can be inferred from left *and* right context |
| Used for | Generation | Understanding / reconstruction |
| In this repo | MiniGPT | MiniBERT (and the encoder in EnergyTransformer) |

**Three paradigms, clearly separated:**

| Paradigm | Question the model answers | Where the "hidden" information comes from |
|---|---|---|
| **Time-series forecasting** | "Given the last *N* steps, what comes next?" | The future is outside the input window |
| **Autoregressive generation** | "Given the previous characters, what is the next one?" | The future is hidden by the causal mask |
| **Masked language modeling** | "Given the surrounding words, what was hidden?" | Tokens are hidden by corruption (`MASK`, random, unchanged) |

---

## 🏗️ Technical Architecture

### EnergyTransformer

```mermaid
flowchart LR
    A[Window of past<br/>consumption values] --> B[Linear projection<br/>to d_model]
    B --> C[+ Positional<br/>encoding]
    C --> D[Transformer Encoder<br/>multi-head attention]
    D --> E[Pooling / last step]
    E --> F[Linear head]
    F --> G[Forecast]
```

### MiniGPT

```mermaid
flowchart LR
    A[Character IDs] --> B[Token embedding]
    A --> C[Position embedding]
    B --> D((+))
    C --> D
    D --> E[Transformer block × 2<br/>4 heads · causal mask]
    E --> F[LayerNorm]
    F --> G[Linear → vocab logits]
    G --> H[Next-character<br/>distribution]
    H -->|temperature sampling| A
```

### MiniBERT

```mermaid
flowchart LR
    A["[CLS] w1 [MASK] w3 … [SEP] [PAD]"] --> B[Token + position<br/>embeddings]
    B --> C[Transformer Encoder × 2<br/>4 heads · bidirectional<br/>padding mask]
    C --> D[Linear → vocab logits]
    D --> E[Loss on selected<br/>positions only]
```

> [!NOTE]
> Hidden size, feed-forward size, dropout, sequence length, and other hyperparameters are **not listed here on purpose**: fill them in from your configuration (see the placeholder table below) so the README always matches the code.

| Hyperparameter | EnergyTransformer | MiniGPT | MiniBERT |
|---|---|---|---|
| `d_model` | `TODO` | `TODO` | `TODO` |
| Layers | `TODO` | 2 | 2 |
| Attention heads | `TODO` | 4 | 4 |
| Sequence / window length | `TODO` | `TODO` | `TODO` |
| Optimizer / learning rate | `TODO` | `TODO` | `TODO` |
| Epochs / batch size | `TODO` | `TODO` | `TODO` |

---

## 🔄 General Pipeline

All three experiments follow the same skeleton, with task-specific details at each stage.

```mermaid
flowchart LR
    A[Raw data] --> B[Preprocessing<br/>& tokenization]
    B --> C[Dataset &<br/>DataLoader]
    C --> D[Model]
    D --> E[Task-specific loss]
    E --> F[Training loop]
    F --> G[Evaluation]
    G --> H[Analysis &<br/>interpretation]
```

| Stage | EnergyTransformer | MiniGPT | MiniBERT |
|---|---|---|---|
| **Data** | Electricity consumption series | Raw text corpus | Text corpus (sentences) |
| **Preparation** | Normalization, sliding windows | Character vocabulary, next-character targets | Word vocabulary, special tokens, 15 % masking with 80/10/10 corruption |
| **Training signal** | Predict future value(s) | Predict next character | Recover original tokens at selected positions |
| **Evaluation** | MAE, RMSE vs. baselines | Loss + samples at 3 temperatures | Accuracy, Top-3, padding invariance |

---

## 🗂️ Repository Structure

> [!WARNING]
> The tree below is a **recommended layout**. Rename entries to match the files that actually exist in your repository, and update the commands in [Running the Experiments](#-running-the-experiments) accordingly.

```text
archi_transformers/
├── banner.svg
├── energy_transformer/
│   ├── energy_transformer.py                 
├── mini_gpt/
│   ├── corpus.txt                 # training text
│   ├── mini_gpt.py
├── mini_bert/
│   ├── data/
│   ├── mini_bert.py           
├── notebooks/                 
├── pyproject.toml
├── LICENSE
└── README.md
```

---

### Installation

**1. Clone the repository**

```bash
git clone https://github.com/Ramadiaw12/archi_transformers.git
cd archi_transformers
```

**2. Install uv**

If uv is not already installed, follow the [official installation guide](https://docs.astral.sh/uv/getting-started/installation/).

**3. Install project dependencies**

```bash
uv sync
```

This command creates or synchronizes the virtual environment and installs the dependencies declared in `pyproject.toml`.

**4. Run an experiment**

```bash
uv run python mini_gpt/model.py
```

Alternatively, activate the virtual environment:

```bash
source .venv/bin/activate
```

> Install PyTorch with the command matching your hardware (CPU / CUDA) from the [official selector](https://pytorch.org/get-started/locally/).

Quick sanity check:

```bash
python -c "import torch; print(torch.__version__, '| CUDA:', torch.cuda.is_available())"
```

---

## ▶️ Running the Experiments

> [!WARNING]
> Script names and CLI arguments below are **placeholders**. Replace them with the real entry points of your repository (or notebooks, if that is how the experiments are run).

### ⚡ EnergyTransformer

```bash
python energy_transformer/train.py
python energy_transformer/evaluate.py    # MAE, RMSE, baseline comparison
```

### ✍️ MiniGPT

```bash
python mini_gpt/train.py
python mini_gpt/generate.py --temperature 0.5
python mini_gpt/generate.py --temperature 1.0
python mini_gpt/generate.py --temperature 1.5
```

### 🧩 MiniBERT

```bash
python mini_bert/train.py
python mini_bert/evaluate.py             # accuracy, Top-3, padding-invariance check
```

---

## 📈 Experimental Results & Interpretation

> [!IMPORTANT]
> No results are reported until they have been produced by running the code. Replace every `TBD` with your measured values, and state the dataset split and random seed used.

### ⚡ EnergyTransformer — Forecasting

| Method | MAE ↓ | RMSE ↓ |
|---|---|---|
| Persistence baseline | `TBD` | `TBD` |
| Daily baseline | `TBD` | `TBD` |
| **EnergyTransformer** | `TBD` | `TBD` |

**How to read it:** the Transformer is only useful if it improves on the simple baselines. Persistence is strong for smooth series; the daily baseline captures repeating daily patterns. *(Add your interpretation once the numbers are available.)*

### ✍️ MiniGPT — Generation

| Temperature | Expected behavior | Sample output |
|---|---|---|
| 0.5 | More conservative, repetitive, higher coherence | `TBD` |
| 1.0 | Balanced sampling from the learned distribution | `TBD` |
| 1.5 | More diverse, noisier, more errors | `TBD` |

Final training / validation loss: `TBD`

*(Describe what you actually observe: spelling quality, local structure, repetition, failure modes.)*

### 🧩 MiniBERT — Masked Language Modeling

| Metric | Value |
|---|---|
| Masked-token accuracy | `TBD` |
| Top-3 accuracy | `TBD` |
| Padding-invariance check | `TBD` (pass / fail, and the tolerance used) |

*(Add a few example sentences with the masked word, the Top-3 predictions, and their probabilities.)*

---

## 🧪 Challenges & Lessons Learned

> Edit this section with your own experience. The points below are **typical themes** to confirm or replace.

- **Masks are everything.** A single mask separates a generator (causal) from a reconstruction model (bidirectional). Getting shapes and broadcasting right is a common source of silent bugs.
- **Loss placement matters.** In MiniBERT, computing the loss only on selected positions prevents the model from being rewarded for copying unmasked tokens.
- **The 80/10/10 rule has a purpose.** Mixing `MASK`, random, and unchanged tokens reduces the mismatch between training (where `MASK` appears) and inference (where it does not).
- **Padding must be inert.** The padding-invariance check turns a vague expectation ("padding shouldn't matter") into a testable property.
- **Baselines keep forecasting honest.** Simple references prevent over-claiming on a model that merely looks sophisticated.
- **Temperature is a behavior knob.** The same trained MiniGPT can be conservative or chaotic depending only on sampling.

---

## 🚀 Future Improvements

- [ ] Add configuration files (YAML) and a unified CLI for all three experiments
- [ ] Log training curves (TensorBoard or Weights & Biases)
- [ ] Add **top-k / nucleus (top-p) sampling** to MiniGPT
- [ ] Move MiniGPT to **subword tokenization (BPE)**
- [ ] Add **Next Sentence Prediction** or other pre-training objectives to MiniBERT
- [ ] Extend EnergyTransformer to **multivariate** inputs (weather, calendar features) and **multi-step** forecasting
- [ ] Add unit tests (mask correctness, shape checks, padding invariance)
- [ ] Add ablations: number of heads, layers, positional encoding variants
- [ ] Visualize **attention maps** for each model

---

## 🛠️ Technologies Used

| Category | Tools |
|---|---|
| Language | Python |
| Deep learning | PyTorch |
| Data handling | NumPy, Pandas `[confirm]` |
| Visualization | Matplotlib `[confirm]` |
| Architecture | Transformer (self-attention, encoder blocks, causal masking) |
| Documentation | Markdown, Mermaid, shields.io |

---


**Foundational references**
- Vaswani et al., *Attention Is All You Need* (2017) — the Transformer architecture
- Radford et al., *Improving Language Understanding by Generative Pre-Training* — the GPT approach
- Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers* (2018) — masked language modeling

**Data sources:** `[add the origin and license of your electricity dataset and text corpora]`

---

<div align="center">

### Conclusion

Transformers are not three different tools — they are **one idea, reshaped by the problem**.

By building each model from its core components, this lab makes the fundamentals concrete: how attention is masked, how positions are encoded, how a loss defines a task, and how evaluation keeps results honest.

The point is not scale. It is **understanding the mechanisms**, **experimenting with PyTorch**, and **adapting one architecture to very different AI problems**.


</div>

## 👩🏾‍💻 Author

<div align="center">

# Ramatoulaye Diawane

### *AI Engineer · AI Infrastructure*

*Turning attention into intelligence, one Transformer at a time.*

[![GitHub](https://img.shields.io/badge/GitHub-@Ramadiaw12-181717?style=for-the-badge&logo=github)](https://github.com/Ramadiaw12)


</div>

---

### 🔭 Areas of Interest

| Domain | Focus |
|--------|-------|
| 🧠 **Transformer Architectures** | Attention mechanisms, encoder-decoder design |
| 🤖 **Machine Learning** | Deep learning fundamentals and training pipelines |
| 💬 **NLP** | Language modeling and text understanding |
| ⚙️ **AI Systems Engineering** | Scalable, production-minded AI infrastructure |

---

<div align="center">

*This project was built as a hands-on learning journey into Transformer architectures with PyTorch.*

⭐ If you find it useful, feel free to star the repository!

</div>