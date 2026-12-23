import argparse
import copy
import faulthandler
import gc
import json
import math
import os

# Enable native C++/CUDA stack traces and stabilize Windows multithreaded weight loading / OpenMP
faulthandler.enable()
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from dotenv import load_dotenv

from multihead_qnn import MultiHeadQNNBlock

load_dotenv()
_raw_token = (os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_API_KEY") or "").strip()
HF_TOKEN = _raw_token if _raw_token else None

SEED = 42
MODEL_ID = "Qwen/Qwen3-0.6B"
TARGET_LAYER = 12
SEQ_LEN = 256
MAX_VAL_CHUNKS = 64       # 16,384 tokens for PPL evaluation (consistent with train_qnn_llm.py)
PROBE_CHUNKS = 16         # 4,096 real tokens for statevector & entanglement tomography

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


class IdentityBlock(nn.Module):
    """Pass-through decoder block used to measure the Identity-Skip ablation baseline."""

    def __init__(self, attention_type: str = "full_attention"):
        super().__init__()
        self.attention_type = attention_type

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        return hidden_states


def load_qnn_checkpoint(
    ckpt_path: str,
    device: str,
    hidden_dim: int = 1024,
    attention_type: str = "full_attention",
) -> MultiHeadQNNBlock:
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint '{ckpt_path}' not found.")
    block = MultiHeadQNNBlock(hidden_dim=hidden_dim, attention_type=attention_type).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    block.load_state_dict(state)
    block.eval()
    return block


def load_wikitext_val_chunks(
    tokenizer,
    seq_len: int = SEQ_LEN,
    max_chunks: int = MAX_VAL_CHUNKS,
) -> torch.Tensor:
    # Lazy-import datasets (pyarrow) after 4-bit CUDA model loading to avoid Windows DLL / commit collisions
    from datasets import load_dataset

    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    text = "\n\n".join(t for t in dataset["text"] if t.strip())
    tokens = tokenizer(text, return_tensors="pt", add_special_tokens=False, verbose=False)["input_ids"][0]
    n_chunks = min(len(tokens) // seq_len, max_chunks)
    if n_chunks == 0:
        raise ValueError(f"Validation split does not contain enough tokens for seq_len={seq_len}.")
    chunks = tokens[: n_chunks * seq_len].reshape(n_chunks, seq_len).clone()
    del dataset, text, tokens
    gc.collect()
    return chunks


@torch.no_grad()
def evaluate_ppl(model, val_chunks: torch.Tensor, device: str) -> float:
    """Compute validation perplexity (PPL) across fixed-length token chunks."""
    was_training = model.training
    prev_cache = model.config.use_cache
    model.eval()
    model.config.use_cache = False

    total_nll = 0.0
    n_chunks = len(val_chunks)
    try:
        for i in range(n_chunks):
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
    """Record actual hidden states entering the target decoder layer on WikiText-2 validation chunks."""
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
    """Analyze learned quantum gate parameters and readout weight energy across Pauli observable families."""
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

    # L2 norm heatmap per (head, observable): [16, 32]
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
def compute_quantum_tomography(
    block: MultiHeadQNNBlock,
    hidden_inputs: torch.Tensor,
    device: str,
    batch_chunks: int = 4,
) -> dict:
    """
    Compute quantum information metrics on the evolved 8-qubit statevectors |psi>:
    1. Half-chain bipartite von Neumann entanglement entropy S_vN (q0..q3 | q4..q7) in bits [0, 4].
    2. Meyer-Wallach global multipartite entanglement Q_MW [0, 1] derived from 1-qubit Bloch vector purity.
    3. Dynamic output signal magnitude || W_group * <P_group>(x) ||_2 per observable family.
    """
    block.eval()
    k_heads = block.qnn.k
    nq = block.qnn.nq
    half_dim = 1 << (nq // 2)  # 16 for an 8-qubit register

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

        # 1. Half-chain von Neumann entropy: partition (q0..q3) vs (q4..q7) -> 16 x 16 matrix
        psi_bip = psi.reshape(n_tok, k_heads, half_dim, half_dim)
        svals = torch.linalg.svdvals(psi_bip).double()  # [N, k, 16]
        probs_schmidt = svals.pow(2)
        probs_schmidt = probs_schmidt / probs_schmidt.sum(dim=-1, keepdim=True).clamp_min(1e-15)
        svn = -(probs_schmidt * torch.log2(probs_schmidt.clamp_min(1e-15))).sum(dim=-1)  # [N, k]
        svn_sum += svn.sum(dim=0).cpu()

        # 2. Meyer-Wallach global entanglement: Q_MW = 1 - (1/nq) * sum_q (<X_q>^2 + <Y_q>^2 + <Z_q>^2)
        exp_x = phi[:, :, 0:8].double()
        exp_y = phi[:, :, 8:16].double()
        exp_z = phi[:, :, 16:24].double()
        bloch_sq = (exp_x.pow(2) + exp_y.pow(2) + exp_z.pow(2)).mean(dim=-1)  # [N, k]
        qmw = (1.0 - bloch_sq).clamp(0.0, 1.0)
        qmw_sum += qmw.sum(dim=0).cpu()

        # 3. Dynamic output signal vector norm for each observable group: [N, k, 64]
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
    """Create a deep copy of MultiHeadQNNBlock with a targeted zero-shot physics knockout."""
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
            raise ValueError(f"Unknown ablation mode: {mode}")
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

    # =========================================================================
    # Panel A (Top-Left): Causal PPL Ablations (or Rzz Layer Profile in --weights-only mode)
    # =========================================================================
    ax_a = axes[0, 0]
    ax_a.set_facecolor("#FFFFFF")
    if ablations:
        labels = [a["label"] for a in ablations]
        ppls = [a["ppl"] for a in ablations]
        colors = [a["color"] for a in ablations]
        base_qnn_ppl = ablations[0]["ppl"]

        y_pos = np.arange(len(labels))
        bars = ax_a.barh(y_pos, ppls, color=colors, height=0.60, edgecolor="none", zorder=3)
        ax_a.invert_yaxis()
        ax_a.set_yticks(y_pos)
        ax_a.set_yticklabels(labels, fontsize=9.5, fontweight="medium", color="#1E293B")
        ax_a.set_xlabel("WikiText-2 Validation Perplexity (Lower is Better)", fontsize=10, color="#334155")
        ax_a.set_title("A. Causal Quantum Knockout Ablations (Zero-Shot PPL)", fontsize=12, fontweight="bold", color="#0F172A", pad=10)
        ax_a.grid(axis="x", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
        ax_a.axvline(base_qnn_ppl, color="#7C3AED", linestyle=":", linewidth=1.3, zorder=2)

        min_p, max_p = min(ppls), max(ppls)
        span = max(max_p - min_p, 2.0)
        ax_a.set_xlim(max(0.0, min_p - 0.35 * span), max_p + 0.38 * span)

        for bar, ppl in zip(bars, ppls):
            delta = ppl - base_qnn_ppl
            tag = f"{ppl:.2f}" if abs(delta) < 1e-4 else f"{ppl:.2f} ({delta:+.2f})"
            ax_a.text(
                bar.get_width() + 0.03 * span,
                bar.get_y() + bar.get_height() / 2,
                tag,
                va="center",
                ha="left",
                fontsize=9,
                fontweight="bold",
                color="#0F172A",
            )
    else:
        layers_idx = np.arange(1, 5)
        w_bar = 0.34
        s2_rzz = s2_weights["rzz_layer_abs_mean"]
        init_expected = 0.1 * math.sqrt(2.0 / math.pi)  # E[|N(0, 0.1^2)|] = 0.0798
        if s1_weights is not None:
            ax_a.bar(layers_idx - w_bar / 2, s1_weights["rzz_layer_abs_mean"], width=w_bar, label="Stage 1 |γ_Rzz|", color="#93C5FD", zorder=3)
            ax_a.bar(layers_idx + w_bar / 2, s2_rzz, width=w_bar, label="Stage 2 |γ_Rzz|", color="#4F46E5", zorder=3)
        else:
            ax_a.bar(layers_idx, s2_rzz, width=0.45, label="Stage 2 |γ_Rzz|", color="#4F46E5", zorder=3)
        ax_a.axhline(init_expected, color="#DC2626", linestyle="--", linewidth=1.2, label=f"Init E[|γ|] ≈ {init_expected:.3f}")
        ax_a.set_xticks(layers_idx)
        ax_a.set_xticklabels([f"Layer {i}" + (" (Final)" if i == 4 else "") for i in layers_idx], fontsize=9.5)
        ax_a.set_ylabel("Mean |γ_Rzz| (radians)", fontsize=10)
        ax_a.set_title("A. Learned Entangler Strength |γ_Rzz| Across Circuit Depth", fontsize=12, fontweight="bold", color="#0F172A", pad=10)
        ax_a.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
        ax_a.legend(frameon=True, fontsize=9)

    # =========================================================================
    # Panel B (Top-Right): Per-Head Quantum Entanglement Profile (S_vN & Q_MW)
    # =========================================================================
    ax_b = axes[0, 1]
    ax_b.set_facecolor("#FFFFFF")
    heads = np.arange(len(s2_tomo["svn_per_head"]))
    w_h = 0.38

    if s1_tomo is not None:
        ax_b.bar(heads - w_h / 2, s1_tomo["svn_per_head"], width=w_h, color="#C4B5FD", label=f"Stage 1 S_vN (mean={s1_tomo['svn_mean']:.3f} bits)", zorder=3)
        ax_b.bar(heads + w_h / 2, s2_tomo["svn_per_head"], width=w_h, color="#6D28D9", label=f"Stage 2 S_vN (mean={s2_tomo['svn_mean']:.3f} bits)", zorder=3)
    else:
        ax_b.bar(heads, s2_tomo["svn_per_head"], width=0.55, color="#6D28D9", label=f"Stage 2 S_vN (mean={s2_tomo['svn_mean']:.3f} bits)", zorder=3)

    ax_b2 = ax_b.twinx()
    ax_b2.plot(
        heads,
        s2_tomo["qmw_per_head"],
        color="#EA580C",
        marker="o",
        markersize=5,
        linewidth=1.8,
        label=f"Stage 2 Meyer-Wallach Q_MW (mean={s2_tomo['qmw_mean']:.3f})",
        zorder=4,
    )
    ax_b.set_xticks(heads)
    ax_b.set_xticklabels([f"H{i}" for i in heads], fontsize=8.5)
    ax_b.set_ylabel("Half-Chain von Neumann Entropy S_vN (bits)", fontsize=9.8, color="#5B21B6")
    ax_b2.set_ylabel("Meyer-Wallach Global Entanglement Q_MW [0–1]", fontsize=9.8, color="#C2410C")
    ax_b.set_title("B. Quantum Entanglement Profile Across 16 Parallel Heads", fontsize=12, fontweight="bold", color="#0F172A", pad=10)
    ax_b.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)

    max_svn = max(s2_tomo["svn_per_head"] + (s1_tomo["svn_per_head"] if s1_tomo else [0.1]))
    ax_b.set_ylim(0, max(0.35, max_svn * 1.32))
    max_qmw = max(s2_tomo["qmw_per_head"] + [0.1])
    ax_b2.set_ylim(0, min(1.05, max(0.35, max_qmw * 1.32)))

    lines1, labels1 = ax_b.get_legend_handles_labels()
    lines2, labels2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.3, frameon=True)

    # =========================================================================
    # Panel C (Bottom-Left): Observable Family Share (Weight Energy vs Dynamic Signal)
    # =========================================================================
    ax_c = axes[1, 0]
    ax_c.set_facecolor("#FFFFFF")
    state_dep_groups = [g for g in OBS_GROUPS if g[1].start < 31]  # X, Y, Z, ZZ
    g_names = [g[0].replace("Pauli ", "") for g in state_dep_groups]

    w_shares = [s2_weights["group_stats"][g[0]]["energy_pct_state_dep"] for g in state_dep_groups]
    dyn_vals = [s2_tomo["dyn_group_l2"][g[0]] for g in state_dep_groups]
    dyn_total = max(sum(dyn_vals), 1e-12)
    dyn_shares = [(v / dyn_total) * 100.0 for v in dyn_vals]

    x_g = np.arange(len(g_names))
    w_c = 0.35
    b_w = ax_c.bar(x_g - w_c / 2, w_shares, width=w_c, color="#3B82F6", label="Readout Weight Energy ||W||² (%)", zorder=3)
    b_d = ax_c.bar(x_g + w_c / 2, dyn_shares, width=w_c, color="#10B981", label="Dynamic Output Signal ||W·⟨P⟩||₂ (%)", zorder=3)

    ax_c.set_xticks(x_g)
    ax_c.set_xticklabels(g_names, fontsize=9.8, fontweight="medium")
    ax_c.set_ylabel("Share of State-Dependent Readout (%)", fontsize=10, color="#334155")
    xy_w_pct = w_shares[0] + w_shares[1]
    xy_d_pct = dyn_shares[0] + dyn_shares[1]
    ax_c.set_title(
        f"C. Pauli Basis Utilization (X+Y Coherence = {xy_w_pct:.1f}% Weight / {xy_d_pct:.1f}% Signal)",
        fontsize=11.3,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax_c.set_ylim(0, max(w_shares + dyn_shares) * 1.25)
    ax_c.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax_c.legend(fontsize=8.8, frameon=True)

    for bars_grp in (b_w, b_d):
        for bar in bars_grp:
            h = bar.get_height()
            ax_c.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.7,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#1E293B",
            )

    # =========================================================================
    # Panel D (Bottom-Right): 16-Head × 31 State-Dependent Observable Heatmap
    # =========================================================================
    ax_d = axes[1, 1]
    mat = s2_weights["head_obs_l2"][:, :31]  # [16, 31] (exclude constant Identity bias column 31)
    im = ax_d.imshow(mat, aspect="auto", cmap="viridis", interpolation="nearest")

    for sep in (7.5, 15.5, 23.5):
        ax_d.axvline(sep, color="#FFFFFF", linestyle="--", linewidth=1.3)

    ax_d.set_xticks([3.5, 11.5, 19.5, 27.0])
    ax_d.set_xticklabels(["Pauli X\n(q0–q7)", "Pauli Y\n(q0–q7)", "Pauli Z\n(q0–q7)", "Nearest ZZ\n(q0q1–q6q7)"], fontsize=9)
    ax_d.set_yticks(np.arange(16))
    ax_d.set_yticklabels([f"H{i}" for i in range(16)], fontsize=8)
    ax_d.set_ylabel("Quantum Head Index", fontsize=10, color="#334155")
    ax_d.set_title("D. Stage 2 Readout Weight Norm ||W_{k,:,m}||₂ Heatmap", fontsize=12, fontweight="bold", color="#0F172A", pad=10)

    cbar = fig.colorbar(im, ax=ax_d, fraction=0.046, pad=0.03)
    cbar.set_label("L2 Norm", fontsize=9)

    plt.tight_layout(rect=[0.0, 0.01, 1.0, 0.925])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Quantum Physics Analysis & Visualization of MultiHeadQNNBlock in Qwen3-0.6B"
    )
    parser.add_argument("--s1-ckpt", default=S1_CKPT_DEFAULT, help="Path to QNN Stage 1 checkpoint")
    parser.add_argument("--s2-ckpt", default=S2_CKPT_DEFAULT, help="Path to QNN Stage 2 checkpoint")
    parser.add_argument("--out-fig", default=OUT_FIG_DEFAULT, help="Output path for the 4-panel PNG figure")
    parser.add_argument("--out-json", default=OUT_JSON_DEFAULT, help="Output path for the JSON metrics summary")
    parser.add_argument(
        "--probe-chunks",
        type=int,
        default=PROBE_CHUNKS,
        help="Number of chunks used for statevector tomography (default: 16)",
    )
    parser.add_argument(
        "--weights-only",
        action="store_true",
        help="Run statevector tomography & weight analysis without loading 4-bit Qwen3-0.6B (uses standardized Gaussian inputs).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(SEED)
    device = "cuda" if (torch.cuda.is_available() and not args.weights_only) else ("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 78)
    print("DISSECTING QUANTUM PHYSICS: ENTANGLEMENT & PAULI OBSERVABLES IN MULTI-HEAD QNN")
    print("=" * 78)

    qnn_s2 = load_qnn_checkpoint(args.s2_ckpt, device=device)
    qnn_s1 = load_qnn_checkpoint(args.s1_ckpt, device=device) if os.path.exists(args.s1_ckpt) else None

    s2_weights = analyze_static_weights(qnn_s2)
    s1_weights = analyze_static_weights(qnn_s1) if qnn_s1 is not None else None

    # Sanity check: when gamma_rzz = 0, bipartite and multipartite entanglement must be strictly zero
    qnn_zero_ent = make_ablated_qnn(qnn_s2, "no_entanglement_all")
    sanity_x = torch.randn(1, 8, 1024)
    sanity_tomo = compute_quantum_tomography(qnn_zero_ent, sanity_x, device=device)
    assert sanity_tomo["svn_mean"] < 1e-6 and sanity_tomo["qmw_mean"] < 1e-6, (
        "Product-state sanity check failed: expected zero entanglement when gamma_rzz = 0!"
    )
    del qnn_zero_ent

    n_probe = max(1, args.probe_chunks)
    ablations = None
    if args.weights_only:
        print(f"[Mode --weights-only] Using standardized Gaussian inputs on device={device}...")
        probe_inputs = torch.randn(n_probe, SEQ_LEN, 1024)
        input_source_label = f"Standard Gaussian Probe ({n_probe * SEQ_LEN:,} vectors)"
    else:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Full LLM ablation mode requires PyTorch CUDA to load 4-bit NF4 Qwen3-0.6B (use --weights-only on CPU)."
            )
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        print(f"Loading {MODEL_ID} (4-bit NF4) onto {device}...", flush=True)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOKEN)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            quantization_config=bnb_config,
            device_map=device,
            token=HF_TOKEN,
        )
        model.eval()
        for p in model.parameters():
            p.requires_grad = False

        print(f"Loading WikiText-2 validation split ({MAX_VAL_CHUNKS} chunks = {MAX_VAL_CHUNKS * SEQ_LEN:,} tokens)...")
        val_chunks = load_wikitext_val_chunks(tokenizer, SEQ_LEN, MAX_VAL_CHUNKS)

        n_probe = min(n_probe, len(val_chunks))
        print(f"Recording actual hidden states entering Layer {TARGET_LAYER} ({n_probe} chunks = {n_probe * SEQ_LEN:,} tokens)...")
        probe_inputs = collect_layer_inputs(model, TARGET_LAYER, val_chunks[:n_probe], device=device)
        input_source_label = f"Qwen3-0.6B Layer {TARGET_LAYER} Real WikiText-2 Activations ({n_probe * SEQ_LEN:,} tokens)"

        orig_attn_type = getattr(model.model.layers[TARGET_LAYER], "attention_type", "full_attention")
        qnn_s2.attention_type = orig_attn_type
        if qnn_s1 is not None:
            qnn_s1.attention_type = orig_attn_type

        # Free original Layer 12 weights to conserve VRAM during ablation evaluations
        model.model.layers[TARGET_LAYER] = IdentityBlock(attention_type=orig_attn_type)
        torch.cuda.empty_cache()

        print("\n--- Running 6 Causal Quantum Knockout Experiments (Zero-Shot PPL Ablation) ---")
        ablation_specs = [
            ("Full QNN (Stage 2)", make_ablated_qnn(qnn_s2, "full"), "#7C3AED"),
            ("No Final Rzz (Layer 4 γ=0)", make_ablated_qnn(qnn_s2, "no_last_layer_rzz"), "#3B82F6"),
            ("No Entanglement (All γ_Rzz=0)", make_ablated_qnn(qnn_s2, "no_entanglement_all"), "#EA580C"),
            ("Mask Pauli X & Y Readout", make_ablated_qnn(qnn_s2, "no_pauli_xy"), "#DC2626"),
            ("Mask Pauli Z & ZZ Readout", make_ablated_qnn(qnn_s2, "no_pauli_z_zz"), "#D97706"),
            ("Identity-Skip (Bypass L12)", IdentityBlock(attention_type=orig_attn_type), "#64748B"),
        ]

        ablations = []
        base_ppl_val = None
        for idx, (label, mod, color) in enumerate(ablation_specs, start=1):
            model.model.layers[TARGET_LAYER] = mod
            ppl = evaluate_ppl(model, val_chunks, device=device)
            if base_ppl_val is None:
                base_ppl_val = ppl
            delta = ppl - base_ppl_val
            print(f"  [{idx}/6] {label:<30s} | PPL: {ppl:6.2f} | Δ vs Full QNN: {delta:+6.2f}")
            ablations.append({
                "label": label,
                "ppl": round(ppl, 4),
                "delta_vs_full_qnn": round(delta, 4),
                "color": color,
            })

    print("\nComputing statevector tomography (von Neumann entropy & Meyer-Wallach entanglement)...")
    s2_tomo = compute_quantum_tomography(qnn_s2, probe_inputs, device=device)
    s1_tomo = compute_quantum_tomography(qnn_s1, probe_inputs, device=device) if qnn_s1 is not None else None

    # Print scientific summary to terminal
    print("\n" + "=" * 78)
    print("1. QUANTUM ENTANGLEMENT SUMMARY (16 HEADS × 8 QUBITS)")
    print("=" * 78)
    if s1_tomo is not None:
        print(
            f"  Stage 1 | Mean Half-Chain S_vN : {s1_tomo['svn_mean']:.4f} / 4.0000 bits | "
            f"Mean Meyer-Wallach Q_MW : {s1_tomo['qmw_mean']:.4f}"
        )
    print(
        f"  Stage 2 | Mean Half-Chain S_vN : {s2_tomo['svn_mean']:.4f} / 4.0000 bits | "
        f"Mean Meyer-Wallach Q_MW : {s2_tomo['qmw_mean']:.4f}"
    )
    print(
        f"  Most Entangled Head (Stage 2)  : Head H{s2_tomo['svn_max_head']} "
        f"(S_vN = {s2_tomo['svn_per_head'][s2_tomo['svn_max_head']]:.4f} bits, "
        f"Q_MW = {s2_tomo['qmw_per_head'][s2_tomo['svn_max_head']]:.4f})"
    )
    print(f"  Mean |γ_Rzz| per Layer (L1..L4): {[round(v, 4) for v in s2_weights['rzz_layer_abs_mean']]}")

    print("\n" + "=" * 78)
    print("2. STAGE 2 PAULI OBSERVABLE FAMILY CONTRIBUTIONS")
    print("=" * 78)
    dyn_non_id_total = sum(v for k, v in s2_tomo["dyn_group_l2"].items() if "Identity" not in k)
    print(f"{'Observable Family':<18} | {'Weight Energy (All)':>19} | {'Weight (State-Dep)':>18} | {'Dynamic Signal':>15}")
    print("-" * 78)
    for name, sl, _ in OBS_GROUPS:
        gs = s2_weights["group_stats"][name]
        dyn_val = s2_tomo["dyn_group_l2"][name]
        dyn_pct = f"{(dyn_val / max(dyn_non_id_total, 1e-12)) * 100.0:6.2f}%" if sl.start < 31 else "  (bias)"
        st_pct = f"{gs['energy_pct_state_dep']:6.2f}%" if sl.start < 31 else "  (bias)"
        print(f"{name:<18} | {gs['energy_pct_all']:18.2f}% | {st_pct:>18} | {dyn_pct:>15}")

    render_diagnostics_figure(
        out_path=args.out_fig,
        s1_weights=s1_weights,
        s2_weights=s2_weights,
        s1_tomo=s1_tomo,
        s2_tomo=s2_tomo,
        ablations=ablations,
        input_source_label=input_source_label,
    )

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    summary = {
        "input_source": input_source_label,
        "alpha_stage1": s1_weights["alpha"] if s1_weights else None,
        "alpha_stage2": s2_weights["alpha"],
        "rzz_layer_abs_mean_stage2": s2_weights["rzz_layer_abs_mean"],
        "entanglement_stage1": {
            "svn_mean_bits": s1_tomo["svn_mean"],
            "qmw_mean": s1_tomo["qmw_mean"],
            "svn_per_head": s1_tomo["svn_per_head"],
            "qmw_per_head": s1_tomo["qmw_per_head"],
        } if s1_tomo else None,
        "entanglement_stage2": {
            "svn_mean_bits": s2_tomo["svn_mean"],
            "qmw_mean": s2_tomo["qmw_mean"],
            "svn_per_head": s2_tomo["svn_per_head"],
            "qmw_per_head": s2_tomo["qmw_per_head"],
        },
        "observable_groups_stage2": s2_weights["group_stats"],
        "dynamic_signal_l2_stage2": s2_tomo["dyn_group_l2"],
        "causal_ppl_ablations": ablations,
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 78)
    print(f"4-panel visualization saved to : {args.out_fig}")
    print(f"JSON metrics summary saved to  : {args.out_json}")
    print("=" * 78)


if __name__ == "__main__":
    main()
