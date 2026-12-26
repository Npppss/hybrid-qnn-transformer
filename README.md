# Hybrid QNN-Transformer

[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Paper](https://img.shields.io/badge/arXiv-2611.15250-b31b1b.svg)](https://arxiv.org/abs/2611.15250)
[![Medium Part 1](https://img.shields.io/badge/Medium-Part%201%3A%20Architecture-000000?logo=medium&logoColor=white)](https://medium.com/@novandrae7980/replacing-an-llm-transformer-block-with-8-qubit-quantum-circuits-on-a-6gb-laptop-gpu-30d8a83738df)
[![Medium Part 2](https://img.shields.io/badge/Medium-Part%202%3A%20Quantum%20Physics-000000?logo=medium&logoColor=white)](https://medium.com/@novandrae7980/does-an-llm-actually-use-quantum-entanglement-opening-the-black-box-of-a-hybrid-qnn-transformer-dd74fdcdea63)
![Hardware](https://img.shields.io/badge/GPU-RTX%204050%206GB-76B900?logo=nvidia&logoColor=white)

A lightweight PyTorch CUDA replication of **Multi-head Quantum Neural Networks (QNN)**—inspired by *"Multi-head Quantum Neural Networks: Replacing Transformer Blocks with NISQ Modules inside a 30-Billion-Parameter LLM"* ([arXiv:2611.15250](https://arxiv.org/abs/2611.15250)).

This repository demonstrates how to replace standard Transformer decoder blocks inside a quantized LLM (**Qwen3-0.6B**, 4-bit NF4) with parallel, NISQ-compatible 8-qubit quantum circuits, fully vectorized in pure PyTorch CUDA to run on consumer **6GB VRAM** GPUs.

> **Medium Technical Series:**
> - **Part 1 (Architecture, Debugging & Benchmark):** [**Replacing an LLM Transformer Block with 8-Qubit Quantum Circuits on a 6GB Laptop GPU**](https://medium.com/@novandrae7980/replacing-an-llm-transformer-block-with-8-qubit-quantum-circuits-on-a-6gb-laptop-gpu-30d8a83738df)
> - **Part 2 (Causal Knockouts & Entanglement Tomography):** [**Does an LLM Actually Use Quantum Entanglement? Opening the Black Box of a Hybrid QNN-Transformer**](https://medium.com/@novandrae7980/does-an-llm-actually-use-quantum-entanglement-opening-the-black-box-of-a-hybrid-qnn-transformer-dd74fdcdea63)

---

## Architecture Overview

To overcome the qubit-count and circuit-depth bottlenecks of encoding high-dimensional LLM hidden states ($D$) into quantum registers, the hidden space is partitioned into $k$ disjoint heads processed in parallel:

$$y = x + \alpha \, M_2 \left( f_{\text{QNNs}} \left( \tanh(M_1 x) \right) \right)$$

### Core Components (`multihead_qnn.py`)

1. **`ConstrainedMixer` ($M_1, M_2$):**
   - Implements $M = \Lambda_2 H \Lambda_1$, where $H$ is a fixed normalized Sylvester-Hadamard matrix (`make_hadamard`) and $\Lambda_1, \Lambda_2$ are trainable diagonal matrices.
   - Couples information across independent quantum heads with $\mathcal{O}(D)$ trainable parameters instead of dense $\mathcal{O}(D^2)$ projections.

2. **`QuantumHeadBank` (Vectorized CUDA Statevector Simulator):**
   - Runs $k$ independent 8-qubit, 4-layer quantum circuits in parallel using PyTorch `complex64` tensors (no CPU bottleneck from external quantum frameworks).
   - **Dense Angle Encoding (DAE) & Layerwise Upload:** Each head ingests $d_h = 2 n_q L = 64$ features via trainable affine rotations $R_y(a_i x_i + b_i)$ and $R_z(a_j x_j + b_j)$.
   - **Ansatz:** Variational $R_x(\theta)$ rotations followed by a hardware-friendly open-chain $R_{zz}(\gamma)$ nearest-neighbor entangler.
   - **Measurement & Learned Readout:** Computes 32 Pauli expectation values per head ($8\,X$, $8\,Y$, $8\,Z$, $7\,ZZ$, and $1\,I$) over all $2^8 = 256$ basis states, then projects them back to $d_h = 64$ features per head using a trainable linear readout (`torch.einsum`).

3. **`ClassicalMLPBlock` (Matched-Parameter Classical Control):**
   - Classical bottleneck residual MLP (`RMSNorm` → `Linear(1024, 19)` → `SiLU` → `Linear(19, 1024)` + gated residual $\alpha$) with **39,937** trainable parameters (matching `MultiHeadQNNBlock`'s **39,873** parameters within 0.16%), trained under the exact same Stage 1 & Stage 2 schedule.

---

## Hardware & Scaling Setup (6GB VRAM)

| Configuration | Original Paper (H200) | This Repo (RTX 4050 6GB) |
| :--- | :--- | :--- |
| **Base Model** | Qwen3-30B-A3B ($D = 2048$) | Qwen3-0.6B ($D = 1024$) |
| **Base Precision** | BF16 / FP16 | 4-bit NF4 (`bitsandbytes`) |
| **QNN Heads** | $k = 32$ ($n_q = 8, L = 4$) | $k = 16$ ($n_q = 8, L = 4$) |
| **Simulation** | PyTorch Statevector | Pure PyTorch CUDA (`complex64`) |
| **Peak Training VRAM** | — | ~2.51 GB reserved (`seq_len=256`, grad checkpointing) |

---

## Quick Start

### 1. Installation
Ensure you have PyTorch with CUDA enabled, then install the required dependencies:

```bash
pip install transformers accelerate bitsandbytes datasets python-dotenv matplotlib tqdm
```

*(Optional)* Create a `.env` file in the project root with `HF_TOKEN=your_token_here` to avoid Hugging Face Hub unauthenticated rate-limit warnings.

### 2. Run Two-Stage Training & Control Benchmark
The training pipeline freezes all base LLM weights and trains both the parameter-matched **`ClassicalMLPBlock`** control and **`MultiHeadQNNBlock`** replacement on Layer 12 in two stages:

- **Stage 1 (Local Reconstruction):** Records input/output activations $(x, y)$ of the target layer and trains each replacement block using $\mathcal{L} = \text{MSE}(y, \tilde{y}) - 0.1 \cos(y, \tilde{y})$.
- **Stage 2 (End-to-End Fine-Tuning):** Fine-tunes each block inside the full LLM using standard causal language modeling loss.

```bash
python train_qnn_llm.py

# Or skip re-training QNN if qnn_layer12_stage1.pt & qnn_layer12_stage2.pt already exist:
python train_qnn_llm.py --reuse-qnn
```

### 3. Interactive Side-by-Side Inference & Speed Benchmark
After training completes, compare text generation quality, learned residual gate $\alpha$, and throughput (`tok/s`) side-by-side across the unmodified **Baseline**, **Classical MLP**, and **Multi-head QNN**:

```bash
python test_inference.py
```

### 4. Quantum Physics & Causal Knockout Diagnostics
Dissect the trained Stage 1 & Stage 2 quantum checkpoints via zero-shot WikiText-2 PPL knockouts, half-chain von Neumann entanglement entropy ($S_{\text{vN}}$), Meyer-Wallach global entanglement ($Q_{\text{MW}}$), and 32-observable Pauli readout decomposition:

```bash
python analyze_qnn_physics.py

# Or run lightweight statevector & weight tomography without loading the 4-bit LLM:
python analyze_qnn_physics.py --weights-only
```

---

## Benchmark Results (WikiText-2)

![Benchmark Comparison](assets/benchmark_comparison.jpeg)

*Target: Single-block replacement on Layer 12 of `Qwen/Qwen3-0.6B` (4-bit NF4), `seq_len=256`, 200 train chunks (51,200 tokens), 64 validation chunks (16,384 tokens), `SEED=42`.*

| Model Variant | Layer 12 Params | Trainable Params | Validation Perplexity ↓ | Avg Throughput | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Baseline (Unmodified)** | `15,730,944` | `0` | **`27.99`** | `10.39 tok/s` | Original zero-shot 4-bit NF4 Qwen3-0.6B |
| **Identity-Skip** | `0` | `0` | **`29.79`** | — | Target layer bypassed ($y = x$) |
| **Classical MLP (Stage 1)** | `39,937` | `39,937` | **`29.12`** | — | Matched-param bottleneck MLP (`CosSim = 0.9715`) |
| **Multi-head QNN (Stage 1)** | `39,873` | `39,873` | **`29.24`** | — | 16-head 8-qubit QNN local reconstruction (`CosSim = 0.9682`) |
| **Classical MLP (Stage 2)** | `39,937` | `39,937` | **`23.43`** | `12.43 tok/s` | End-to-end fine-tuning ($\alpha = 0.9395$, **394×** smaller L12) |
| **Multi-head QNN (Stage 2)** | `39,873` | `39,873` | **`25.78`** | `8.66 tok/s` | End-to-end fine-tuning ($\alpha = 0.5443$, **395×** smaller L12) |

### Key Findings
- **Ablation Impact:** Bypassing Layer 12 (`Identity-Skip`) degrades perplexity from **27.99** to **29.79** (+1.80 PPL), confirming that Layer 12 contributes non-trivially to downstream predictions.
- **Stage 1 Parity:** On local activation reconstruction, the NISQ-compatible 8-qubit `MultiHeadQNNBlock` (**29.24** PPL) tracks the unconstrained dense `ClassicalMLPBlock` (**29.12** PPL) within **0.12 PPL**, despite partitioning the 1,024-dim space into 16 independent quantum heads coupled only via $\mathcal{O}(D)$ Hadamard-diagonal mixers.
- **Stage 2 Adaptation:** End-to-end causal-LM fine-tuning brings `MultiHeadQNNBlock` down to **25.78** PPL (recovering **4.01 PPL** over `Identity-Skip` and improving upon the zero-shot unmodified baseline on WikiText-2 using just ~0.0067% trainable parameters), while the matched-parameter dense `ClassicalMLPBlock` (**23.43** PPL) remains a stronger classical control at this parameter budget.
- **Compute & Memory Trade-off:** Pure PyTorch CUDA statevector simulation fits comfortably on a 6GB GPU (**~2.51 GB** peak reserved VRAM during backward pass at `seq_len=256` with gradient checkpointing), but sequential 4-layer circuit execution introduces an inference latency overhead of ~30% compared to the classical bottleneck (`8.66` vs `12.43 tok/s`).

---

## Quantum Physics & Ablation Diagnostics

![Quantum Physics Diagnostics](assets/qnn_physics_diagnostics.png)

*Causal zero-shot knockout ablations on WikiText-2 validation perplexity (16,384 tokens) and quantum statevector tomography across 4,096 real Layer 12 `Qwen3-0.6B` activations (`analyze_qnn_physics.py`). Full deep dive in [Medium Part 2](https://medium.com/@novandrae7980/does-an-llm-actually-use-quantum-entanglement-opening-the-black-box-of-a-hybrid-qnn-transformer-dd74fdcdea63).*

| Zero-Shot Causal Intervention | Validation Perplexity ↓ | $\Delta$ vs. Full QNN | Physical Interpretation |
| :--- | :---: | :---: | :--- |
| **Full QNN (Stage 2)** | **`25.78`** | `0.00` | Intact 4-layer, 16-head, 8-qubit circuit (32 Pauli observables) |
| **No Final $R_{zz}$ (Layer 4 $\gamma = 0$)** | `25.81` | `+0.02` | Removes final-layer nearest-neighbor phase entangler |
| **No Entanglement (All $\gamma_{R_{zz}} = 0$)** | `25.81` | `+0.03` | Collapses all 8 qubits into separable single-qubit product states |
| **Mask Pauli $Z$ & $ZZ$ Readout** | `26.52` | `+0.73` | Mutes computational-basis populations & 2-qubit $ZZ$ correlators |
| **Mask Pauli $X$ & $Y$ Readout** | **`27.64`** | **`+1.86`** | Mutes off-diagonal quantum phase coherence (loses **46.4%** of QNN gain) |
| **Identity-Skip (Bypass Layer 12)** | `29.79` | `+4.00` | Complete Layer 12 removal ceiling ($y = x$) |

### Physics Takeaways
- **Off-Diagonal Phase Coherence Dominates (`+1.86` PPL knockout):** Zeroing out the **Pauli $X$ & $Y$** readout columns degrades perplexity **2.54× more severely** than zeroing out **Pauli $Z$ & $ZZ$** (`+1.86` vs. `+0.73` PPL). On real Layer 12 tokens, $X + Y$ coherence drives **58.3%** of the state-dependent dynamic readout signal (`51.1%` of readout weight energy).
- **Ultra-Low Entanglement / 3D Bloch Fourier Regime:** Across 4,096 real LLM activations, the trained Stage 2 circuit operates at a mean half-chain von Neumann entropy of **$S_{\text{vN}} = 0.045$ / $4.0$ bits** (peaking at Head `H13` with $0.103$ bits; mean Meyer-Wallach $Q_{\text{MW}} = 0.041$). Completely disabling multi-qubit $R_{zz}$ entanglement shifts perplexity by only **`+0.03` PPL**—showing that once paired with global $\mathcal{O}(D)$ Sylvester-Hadamard mixers ($M_1, M_2$), the 4-layer data-reuploading ansatz primarily acts as a **per-qubit 3D Bloch-sphere quantum Fourier approximator** rather than relying on deep multi-qubit entanglement (an advantageous regime for noisy 2-qubit gates on real NISQ hardware).

---

## Reference

If you find this implementation useful, please refer to the original paper:

```bibtex
@article{amoussou2026multihead,
  title={Multi-head Quantum Neural Networks: Replacing Transformer Blocks with NISQ Modules inside a 30-Billion-Parameter LLM},
  author={Amoussou, Maforikan and Aizpurua, Borja and Singh, Sukhbinder and Or{\'u}s, Rom{\'a}n and Jacobsen, Hans-Arno},
  journal={arXiv preprint arXiv:2611.15250},
  year={2026}
}
```