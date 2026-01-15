# Agential BDH

**Denoising the Platonic Morphospace Through Synergistic Agential Dynamics and Differential Attention**

> **tl;dr**: **Agential BDH** is a novel variant of Pathway AI's **Dragon Hatchling (BDH)** architecture. We enhance the base "Axiomatic AI" framework by integrating **Agential Dynamics** to drive neurons towards a structural ideal and **Differential Attention** for noise cancellation.

---

## 🔬 Introduction: The Missing Link

Modern AI faces a "foreseeability crisis": purely tensor-based models like Transformers are powerful but structurally alien to the distributed, scale-free nature of biological brains, limiting our ability to understand their reasoning.

**Agential BDH** offers a solution by building upon **Pathway AI's** foundational BDH work. We extend their consistent micro-foundations—locally interacting "neuron particles"—with two key innovations:

### The Synergistic Core
This architecture combines three breakthroughs:
1.  **Agential Dynamics (The "Ratchet")**: Inspired by cellular **morphogenesis**, neurons act as agents navigating a high-dimensional anatomical space. They actively minimize "Stress" (deviation from a Platonic ideal), behaving like a ratchet that locks in structural coherence.
2.  **Differential Attention (The "Filter")**: A novel signal processing technique that subtracts common-mode noise. It acts like noise-canceling headphones, purifying the signal so the Agential Dynamics can operate with precision.
3.  **Input-Conditioned Goals**: The "Platonic ideal" is computed directly from the input embeddings, creating context-dependent objectives. Different inputs → different goals, enabling the model to learn what each input *should become*.

**Result**: A system where **emergent modularity** and **monosemanticity** arise naturally, not through engineering, but as a consequence of the system's fundamental laws.

---

## 🧠 Architecture: BDH-GPU

We implement the theoretical BDH framework as **BDH-GPU**, a practical variant optimizing graph dynamics for modern hardware.

### 1. The ReLU-Lowrank Block
Instead of effectively modeling massive $n \times n$ synapse graphs, we use low-rank factorizations ($E \in \mathbb{R}^{d \times n}$, $D_x, D_y \in \mathbb{R}^{n \times d}$) coupled with ReLU non-linearities.
$$ z \rightarrow (D E z)^+ $$
This naturally promotes **community structure**, allowing neurons to self-organize into modular, scale-free networks (power-law degree distribution) during training.

### 2. Differential Attention
We use a noise-canceling attention mechanism that subtracts common-mode interference:
$$ \text{DiffAttn}(Q, K, V) = (\text{Softmax}(Q K_1^T) - \lambda \cdot \text{Softmax}(Q K_2^T)) V $$
This differential mechanism ensures the "Stress" signal—the error metric guiding the agents—is clean and potent.

### 3. Input-Conditioned Goals
The goal network transforms input embeddings into a target representation:
```
input_embeddings → goal_network → goal
stress = 1 - cosine_similarity(hidden, goal)
```
This creates a true external objective: "Given THIS input, the hidden state should look like THIS."

### 4. Biological Grounding
Every component has a biological analogue:
*   **Weights**: Graph topology & synaptic strengths.
*   **Inference**: Modus Ponens reasoning ($X_i, \sigma_{ij} \rightarrow A_j$).
*   **Learning**: Hebbian plasticity ($Y_i, X_j \rightarrow \text{strengthen } \sigma_{ij}$).
*   **State**: Sparse, positive activation vectors (~5% sparsity), dramatically reducing energy/compute cost.

---

## 🚀 Getting Started

Managed with `uv`.

### Installation
```bash
uv sync
```

### Tokenizer Training (Optional)
To train a custom BPE tokenizer on the dataset (vocab size 16k):
```bash
uv run python train_tokenizer.py
```
This saves the tokenizer to `custom_tokenizer/`. To use it, set `TOKENIZER_MODE = "custom"` or use `--tokenizer custom` for inference.

### Training

**Standard Model** (single static setpoint):
```bash
uv run python main.py
```

**Input-Conditioned Model** (goals computed from input):
```bash
uv run python train_input_conditioned.py
```

*   **Tokenizer**: configured via `TOKENIZER_MODE` ("gpt2", "byte", or "custom").
*   **Logging**: TensorBoard logs saved to `runs/`.

### Inference
Generate text from a trained checkpoint:
```bash
# Standard model
uv run python inference.py --checkpoint checkpoint_step_50000.pt --tokenizer custom --prompt "The future of AI"

# Input-Conditioned model
uv run python inference.py --checkpoint checkpoint_inputcond_step_10000.pt --tokenizer custom --inputcond --prompt "The future of AI"
```
Options:
*   `--tokenizer`: "gpt2", "byte", or "custom". Must match training config.
*   `--context_length`: Limit context window (default: 128).
*   `--length`: Number of tokens to generate.
*   `--inputcond`: Use input-conditioned goal model.
*   `--goal_hidden_dim`: Goal network hidden dimension (default: 512).

---

## 📚 References
*   [**White Paper**](docs/WHITEPAPER.md): Detailed theoretical underpinnings.
*   [**Briefing**](docs/BDH_BRIEFING.md): Executive summary and biological connections.

## 📄 License
[MIT](LICENSE)
