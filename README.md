# Hybrid QNN-Transformer

[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Paper](https://img.shields.io/badge/arXiv-2611.15250-b31b1b.svg)](https://arxiv.org/abs/2611.15250)
[![Hardware](https://img.shields.io/badge/GPU-RTX%204050%206GB-76B900?logo=nvidia&logoColor=white)]()

A lightweight PyTorch CUDA replication of **Multi-head Quantum Neural Networks (QNN)**—inspired by *"Multi-head Quantum Neural Networks: Replacing Transformer Blocks with NISQ Modules inside a 30-Billion-Parameter LLM"* ([arXiv:2611.15250](https://arxiv.org/abs/2611.15250)).

This repository demonstrates how to replace standard Transformer decoder blocks inside a quantized LLM (**Qwen3-0.6B**, 4-bit NF4) with parallel, NISQ-compatible 8-qubit quantum circuits, fully vectorized in pure PyTorch CUDA to run on consumer **6GB VRAM** GPUs.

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

---

## Hardware & Scaling Setup (6GB VRAM)

| Configuration | Original Paper (H200) | This Repo (RTX 4050 6GB) |
| :--- | :--- | :--- |
| **Base Model** | Qwen3-30B-A3B ($D = 2048$) | Qwen3-0.6B ($D = 1024$) |
| **Base Precision** | BF16 / FP16 | 4-bit NF4 (`bitsandbytes`) |
| **QNN Heads** | $k = 32$ ($n_q = 8, L = 4$) | $k = 16$ ($n_q = 8, L = 4$) |
| **Simulation** | PyTorch Statevector | Pure PyTorch CUDA (`complex64`) |

---

## Quick Start

### 1. Installation
Ensure you have PyTorch with CUDA enabled, then install the required dependencies:

```bash
pip install transformers accelerate bitsandbytes datasets tqdm
```

### 2. Run Two-Stage Training
The training pipeline freezes all base LLM weights and trains only the injected Multi-head QNN block in two stages:
- **Stage 1 (Local Reconstruction):** Records input/output activations $(x, y)$ of the target layer and trains the QNN using $\mathcal{L} = \text{MSE}(y, \tilde{y}) - 0.1 \cos(y, \tilde{y})$.
- **Stage 2 (End-to-End Fine-Tuning):** Fine-tunes the QNN block inside the full LLM using standard causal language modeling loss.

```bash
python train_qnn_llm.py
```

---

## Benchmark Results (WikiText-2)

*Target: Single-block replacement on Layer 12 of `Qwen/Qwen3-0.6B` (4-bit NF4).*

| Model Variant | Validation Perplexity (Lower is better) | Notes |
| :--- | :---: | :--- |
| **Baseline (Unmodified)** | `TBD` | Original 4-bit Qwen3-0.6B |
| **Identity-Skip** | `TBD` | Target layer bypassed ($y = x$) |
| **Multi-head QNN (Stage 1)** | `TBD` | Local activation reconstruction |
| **Multi-head QNN (Stage 2)** | `TBD` | End-to-end causal-LM fine-tuning |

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