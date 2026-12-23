import argaparse
import copy
import faulthandler
import json
import math
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from dotenv import load_dotenv
from multihead_qnn import MultiHeadQNNBlock
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

faulthandler.enable()
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
load_dotenv()
_raw_token = (os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_API_KEY") or "").strip()
HF_TOKEN = _raw_token if _raw_token else None

SEED = 42
MODEL_ID = "Qwen/Qwen3-0.6B"
TARGET_LAYER = 12
SEQ_LEN = 256
MAX_VAL_CHUNKS = 64
PROBE_CHUNKS = 16

S1_CKPT_DEFAULT = f"qnn_layer{TARGET_LAYER}_stage1.pt"
S2_CKPT_DEFAULT = f"qnn_layer{TARGET_LAYER}_stage2.pt"
OUT_FIG_DEFAULT = os.path.join("assets", "qnn_physics_diagnostics.png")
OUT_JSON_DEFAULT = os.path.join("assets", "qnn_physics_summary.json")

OBS_GROUPS = [
    ("Pauli X (8)", slice(0, 8), "#2563EB"),
    ("Pauli Y (8)", slice(8, 16), "#7C3AED"),
    ("Pauli Z (8)", slice(16, 24), "#059669"),
    ("Pauli ZZ (7)", slice(24, 31), "#D97706"),
    ("Identity I (1)", slice(31, 32), "#64748B"),
]

class IndentityBlock(nn.Module):
    def __init__(self, attention_type: str = "full_attention"):
        super().__init__()
        self.attention_type = attention_type

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        return hidden_states


def load_qnn_checkpoint(ckpt_path: str, device: str, hidden_dim: int = 1024, attention_type: str = "full_attention"):
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint '{ckpt_path}' tidak ditemukan.")
    block = MultiHeadQNNBlock(hidden_dim=hidden_dim, attention_type=attention_type).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    block.load_state_dict(state)
    block.eval()
    return block

def load_wikitext_val_chunks(tokenizer, seq_len: int = SEQ_LEN, max_chunks: int = MAX_VAL_CHUNKS) -> torch.Tensor:
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    text = "\n\n".join(t for t in dataset["text"] if t.strip())
    tokens = tokenizer(text, return_tensors="pt", add_special_tokens=False, verbose=False)["input_ids"][0]
    n_chunks = min(len(tokens) // seq_len, max_chunks)
    chunks = tokens[: n_chunks * seq_len].reshape(n_chunks, seq_len).clone()
    del datasets, text, tokens
    gc.collect()
    return chunks

@torch.no_grad()
def evaluate_ppl(model, val_chunks: torch.Tensor, device: str) -> float:
    was_training = model.training
    prev_cache = model.config.use_cache
    model.eval()
    model.config.use_cache = False

    total_nll = 0.0
    n_chunks = len(val_chunks)

    try:
        for chunk in val_chunks:
            batch = val_chunks[i : i + 1].to(device)
            outputs = model(input_ids=batch, labels=batch)
            total_nll += outputs.loss.float().item()
    finally:
        model.config.use_cache = prev_cache
        if was_training:
            model.train()

    avg_nll = total_nll / max(n_chunks, 1)
    return math.exp(min(avg_nll, 100.0))

@torch.no_grad()
def collect_layer_inputs(model, layer_idx: int, chunks: torch.Tensor, device: str) -> torch.Tensor:
    """Recording the actual hidden states that enter the target layer on the WikiText-2 validation data."""
    model.eval()
    prev_cache = model.config.use_cache
    model.config.use_cache = False
    inputs_list = []

    def pre_hook(module, args, kwargs):
        raw_x = args[0] if len(args) > 0 else kwargs["hidden_states"]
        inputs_list.append(raw_x.detach().to("cpu", dtype=torch.float32))

    backbone = getattr(model, "model", model)
    handle = backbone.layers[layer_idx].register_forward_pre_hook(pre_hook, with_kwargs=True)
    try:
        for i in range(len(chunks)):
            batch = chunks[i : i + 1].to(device)
            backbone(input_ids=batch)
    finally:
        handle.remove()
        model.config.use_cache = prev_cache

    return torch.cat(inputs_list, dim=0)  # [N_chunks, seq_len, D]

@torch.no_grad()
def analyze_static_weights(block: MultiHeadQNNBlock) -> dict:
    """Analyzing the distribution of quantum parameters and readout weights for each family of Pauli observables."""
    readout = block.qnn.readout.detach().float().cpu()      # [16, 64, 32]
    gamma_rzz = block.qnn.gamma_rzz.detach().float().cpu()  # [16, 4, 7]
    theta_rx = block.qnn.theta_rx.detach().float().cpu()    # [16, 4, 8]

    total_energy = readout.pow(2).sum().item()
    non_id_energy = readout[:, :, :31].pow(2).sum().item()

    group_stats = {}
    for name, sl, _ in OBS_GROUPS:
        w_sub = readout[:, :, sl]
        e_share_all = (w_sub.pow(2).sum().item() / max(total_energy, 1e-12)) * 100.0
        e_share_non_id = (
            (w_sub.pow(2).sum().item() / max(non_id_energy, 1e-12)) * 100.0
            if sl.start < 31
            else 0.0
        )
        mean_col_l2 = w_sub.norm(dim=1).mean().item()
        group_stats[name] = {
            "energy_pct_all": e_share_all,
            "energy_pct_state_dep": e_share_non_id,
            "mean_col_l2": mean_col_l2,
        }

    # Heatmap L2 norm per (head, observable): [16, 32]
    head_obs_l2 = readout.norm(dim=1).numpy()
    rzz_layer_abs_mean = gamma_rzz.abs().mean(dim=(0, 2)).tolist()
    rx_layer_abs_mean = theta_rx.abs().mean(dim=(0, 2)).tolist()

    return {
        "alpha": block.alpha.item(),
        "group_stats": group_stats,
        "head_obs_l2": head_obs_l2,
        "rzz_layer_abs_mean": rzz_layer_abs_mean,
        "rx_layer_abs_mean": rx_layer_abs_mean,
    }

@torch.no_grad()
def compute_quantum_tomography(block: MultiHeadQNNBlock, hidden_inputs: torch.Tensor, device: str, batch_chunks: int = 4) -> dict:
    """
    Calculating quantum physics metrics for the statevector |psi> given activation inputs:
    1. Half-chain bipartite von Neumann entanglement entropy S_vN (q0..q3 | q4..q7), in units of bits [0, 4].
    2. Meyer-Wallach global multipartite entanglement Q_MW [0, 1], derived from the purity of the 1-qubit Bloch vector.
    3. Contribution of the dynamic signal || W_group * <P_group>(x) ||_2 to the output per head.
    """
    block.eval()
    k_heads = block.qnn.k
    nq = block.qnn.nq
    half_dim = 1 << (nq // 2)  # 16 for 8 qubit

    svn_sum = torch.zeros(k_heads, dtype=torch.float64)
    qmw_sum = torch.zeros(k_heads, dtype=torch.float64)
    dyn_group_l2_sum = {name: 0.0 for name, _, _ in OBS_GROUPS}
    total_tokens = 0

    readout = block.qnn.readout.detach().to(device)  # [k, 64, 32]

    for start in range(0, len(hidden_inputs), batch_chunks):
        bx = hidden_inputs[start : start + batch_chunks].to(device, dtype=torch.float32)
        mixed = torch.tanh(block.m1(bx))
        _, psi, phi = block.qnn(mixed, return_state=True)
        # psi: [N, k, 256] complex64, phi: [N, k, 32] float32
        n_tok = psi.shape[0]
        total_tokens += n_tok

        # 1. Half-chain von Neumann Entropy: potong (q0..q3) vs (q4..q7) -> matriks 16 x 16
        psi_bip = psi.reshape(n_tok, k_heads, half_dim, half_dim)
        svals = torch.linalg.svdvals(psi_bip).double()  # [N, k, 16]
        probs_schmidt = svals.pow(2)
        probs_schmidt = probs_schmidt / probs_schmidt.sum(dim=-1, keepdim=True).clamp_min(1e-15)
        svn = -(probs_schmidt * torch.log2(probs_schmidt.clamp_min(1e-15))).sum(dim=-1)  # [N, k]
        svn_sum += svn.sum(dim=0).cpu()

        # 2. Meyer-Wallach Global Entanglement Q_MW = 1 - (1/nq) * sum_q (<X_q>^2 + <Y_q>^2 + <Z_q>^2)
        exp_x = phi[:, :, 0:8].double()
        exp_y = phi[:, :, 8:16].double()
        exp_z = phi[:, :, 16:24].double()
        bloch_sq = (exp_x.pow(2) + exp_y.pow(2) + exp_z.pow(2)).mean(dim=-1)  # [N, k]
        qmw = (1.0 - bloch_sq).clamp(0.0, 1.0)
        qmw_sum += qmw.sum(dim=0).cpu()

        # 3. Contribution of the dynamic signal vector for each observable group: [N, k, 64]
        for name, sl, _ in OBS_GROUPS:
            contrib = torch.einsum("nkm,kdm->nkd", phi[:, :, sl], readout[:, :, sl])
            dyn_group_l2_sum[name] += contrib.norm(dim=-1).mean(dim=-1).sum().item()

    svn_per_head = (svn_sum / max(total_tokens, 1)).tolist()
    qmw_per_head = (qmw_sum / max(total_tokens, 1)).tolist()
    dyn_group_l2 = {name: val / max(total_tokens, 1) for name, val in dyn_group_l2_sum.items()}

    return {
        "svn_per_head": svn_per_head,
        "svn_mean": float(np.mean(svn_per_head)),
        "svn_max_head": int(np.argmax(svn_per_head)),
        "qmw_per_head": qmw_per_head,
        "qmw_mean": float(np.mean(qmw_per_head)),
        "dyn_group_l2": dyn_group_l2,
        "n_tokens_probed": total_tokens,
    }

def make_ablated_qnn(base_block: MultiHeadQNNBlock, mode: str) -> MultiHeadQNNBlock:
    "Create a copy of MultiHeadQNNBlock with a specific physics-based intervention (zero-shot knockout)."
    blk = copy.deepcopy(base_block)
    blk.eval()
    with torch.no_grad():
        if mode == "full":
            pass
        elif mode == "no_entanglement_all":
            blk.qnn.gamma_rzz.zero_()
        elif mode == "no_last_layer_rzz":
            blk.qnn.gamma_rzz[:, -1, :].zero_()
        elif mode == "no_pauli_xy":
            blk.qnn.readout[:, :, 0:16].zero_()
        elif mode == "no_pauli_z_zz":
            blk.qnn.readout[:, :, 16:31].zero_()
        else:
            raise ValueError(f"Ablation mode unknown: {mode}")
    return blk

def render_diagnostics_figure(
    out_path: str,
    s1_weights: dict | None,
    s2_weights: dict,
    s1_tomo: dict | None,
    s2_tomo: dict,
    ablations: list[dict] | None,
    input_source_label: str,
):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.rcParams.update({
        "font.sans-serif": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
    })
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=200)
    fig.patch.set_facecolor("#F8FAFC")
    fig.suptitle(
        "Quantum Physics & Observable Diagnostics Inside Qwen3-0.6B (Layer 12 Multi-Head QNN)",
        fontsize=15.5,
        fontweight="bold",
        color="#0F172A",
        y=0.975,
    )
    
    fig.text(
        0.5,
        0.943,
        f"16 Heads × 8 Qubits × 4 Layers | 32 Pauli Observables (8X, 8Y, 8Z, 7ZZ, 1I) | Probe: {input_source_label}",
        ha="center",
        fontsize=10.5,
        color="#475569",
    )  