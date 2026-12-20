import argparse
import faulthandler
import gc
import math
import os

# Tampilkan C++/CUDA stack trace jika terjadi crash native (segfault/access violation) di Windows
faulthandler.enable()

# Cegah race-condition multi-thread loader Transformers v5 + bitsandbytes & konflik OpenMP di Conda Windows
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from multihead_qnn import ClassicalMLPBlock, MultiHeadQNNBlock

# Konfigurasi Eksperimen (RTX 4050 6GB)
load_dotenv()
_raw_token = os.getenv("HF_TOKEN", "").strip()
HF_TOKEN = _raw_token if _raw_token else None

SEED = 42
MODEL_ID = "Qwen/Qwen3-0.6B"
TARGET_LAYER = 12  # Layer yang akan diganti dengan Classical MLP / QNN
SEQ_LEN = 256

# Jumlah chunk (1 chunk = 256 token). Naikkan jika ingin training lebih lama.
MAX_TRAIN_CHUNKS = 200   # ~51.200 token
MAX_VAL_CHUNKS = 64      # ~16.384 token

# Hyperparameter Stage 1 (Local Reconstruction)
S1_EPOCHS = 15
S1_BATCH_SIZE = 4
S1_LR = 3e-3

# Hyperparameter Stage 2 (End-to-End Fine-Tuning)
S2_EPOCHS = 2
S2_GRAD_ACCUM = 8
S2_LR = 1e-3

DEVICE = "cuda"


def set_seed(seed: int = SEED):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class IdentityBlock(nn.Module):
    """Pengganti sementara untuk mengukur Identity-Skip Baseline PPL."""
    def __init__(self, attention_type: str = "full_attention"):
        super().__init__()
        self.attention_type = attention_type

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        return hidden_states


def load_wikitext_chunks(tokenizer, split: str, seq_len: int, max_chunks: int) -> torch.Tensor:
    # Lazy import datasets (pyarrow) setelah model selesai dimuat ke CUDA agar tidak
    # memicu konflik DLL / lonjakan Windows virtual memory commit saat kuantisasi 4-bit.
    from datasets import load_dataset

    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n\n".join(t for t in dataset["text"] if t.strip())
    tokens = tokenizer(text, return_tensors="pt", add_special_tokens=False, verbose=False)["input_ids"][0]
    n_chunks = min(len(tokens) // seq_len, max_chunks)
    if n_chunks == 0:
        raise ValueError(f"Split '{split}' tidak memiliki cukup token untuk seq_len={seq_len}.")
    chunks = tokens[: n_chunks * seq_len].reshape(n_chunks, seq_len).clone()
    del dataset, text, tokens
    gc.collect()
    return chunks


@torch.no_grad()
def evaluate_ppl(model, val_chunks: torch.Tensor) -> float:
    """Menghitung Validation Perplexity (PPL) pada chunk berukuran tetap."""
    was_training = model.training
    prev_cache = model.config.use_cache
    model.eval()
    model.config.use_cache = False

    total_nll = 0.0
    n_chunks = len(val_chunks)
    try:
        for i in range(n_chunks):
            batch = val_chunks[i : i + 1].to(DEVICE)
            outputs = model(input_ids=batch, labels=batch)
            total_nll += outputs.loss.float().item()
    finally:
        model.config.use_cache = prev_cache
        if was_training:
            model.train()

    avg_nll = total_nll / max(n_chunks, 1)
    return math.exp(min(avg_nll, 100.0))


@torch.no_grad()
def record_layer_activations(model, layer_idx: int, train_chunks: torch.Tensor):
    """Merekam pasangan (input, output) asli Layer target ke CPU (bfloat16) agar hemat VRAM & bebas overflow."""
    model.eval()
    prev_cache = model.config.use_cache
    model.config.use_cache = False
    inputs_list, outputs_list = [], []

    def hook_fn(module, args, kwargs, output):
        raw_x = args[0] if len(args) > 0 else kwargs["hidden_states"]
        raw_y = output[0] if isinstance(output, tuple) else output
        inputs_list.append(raw_x.detach().to("cpu", dtype=torch.bfloat16))
        outputs_list.append(raw_y.detach().to("cpu", dtype=torch.bfloat16))

    backbone = getattr(model, "model", model)
    handle = backbone.layers[layer_idx].register_forward_hook(hook_fn, with_kwargs=True)
    try:
        for i in range(len(train_chunks)):
            batch = train_chunks[i : i + 1].to(DEVICE)
            backbone(input_ids=batch)
    finally:
        handle.remove()
        model.config.use_cache = prev_cache

    return torch.cat(inputs_list, dim=0), torch.cat(outputs_list, dim=0)


def train_stage1(block: nn.Module, x_cpu: torch.Tensor, y_cpu: torch.Tensor, label: str = "QNN"):
    """Stage 1: Melatih blok pengganti secara lokal meniru output asli Layer target."""
    print(f"\n--- [{label}] Stage 1: Local Activation Reconstruction ({S1_EPOCHS} epochs) ---")
    dataset = TensorDataset(x_cpu, y_cpu)
    loader = DataLoader(dataset, batch_size=S1_BATCH_SIZE, shuffle=True)

    optimizer = torch.optim.AdamW(block.parameters(), lr=S1_LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=S1_EPOCHS * len(loader))
    block.train()

    for epoch in range(1, S1_EPOCHS + 1):
        epoch_loss, epoch_mse, epoch_cos = 0.0, 0.0, 0.0
        for bx, by in loader:
            bx = bx.to(DEVICE, dtype=torch.float32)
            by = by.to(DEVICE, dtype=torch.float32)

            optimizer.zero_grad()
            pred = block(bx)

            mse = F.mse_loss(pred, by)
            cos = F.cosine_similarity(pred, by, dim=-1).mean()
            loss = mse - 0.1 * cos

            loss.backward()
            torch.nn.utils.clip_grad_norm_(block.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()
            epoch_mse += mse.item()
            epoch_cos += cos.item()

        if epoch == 1 or epoch % 5 == 0 or epoch == S1_EPOCHS:
            n_batches = len(loader)
            print(
                f"Epoch {epoch:02d}/{S1_EPOCHS} | "
                f"Loss: {epoch_loss / n_batches:.5f} | "
                f"MSE: {epoch_mse / n_batches:.5f} | "
                f"CosSim: {epoch_cos / n_batches:.4f}"
            )


def train_stage2(model, block: nn.Module, train_chunks: torch.Tensor, label: str = "QNN"):
    """Stage 2: Fine-tuning end-to-end pada tugas Causal LM (hanya Layer target yang aktif)."""
    print(f"\n--- [{label}] Stage 2: End-to-End Causal LM Fine-Tuning ({S2_EPOCHS} epochs) ---")
    prev_cache = model.config.use_cache
    model.config.use_cache = False
    # use_reentrant=False memungkinkan gradien mengalir mulai dari Layer 12 ke atas
    # tanpa membuang komputasi/VRAM untuk backprop di Layer 0..11 yang sepenuhnya frozen.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    for param in model.parameters():
        param.requires_grad = False
    for param in block.parameters():
        param.requires_grad = True

    n_chunks = len(train_chunks)
    optimizer = torch.optim.AdamW(block.parameters(), lr=S2_LR)
    total_steps = math.ceil(n_chunks / S2_GRAD_ACCUM) * S2_EPOCHS
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    model.train()
    try:
        for epoch in range(1, S2_EPOCHS + 1):
            perm = torch.randperm(n_chunks)
            optimizer.zero_grad()
            running_loss = 0.0

            for step, idx in enumerate(perm, start=1):
                window_start = ((step - 1) // S2_GRAD_ACCUM) * S2_GRAD_ACCUM
                accum_steps = min(S2_GRAD_ACCUM, n_chunks - window_start)

                batch = train_chunks[idx : idx + 1].to(DEVICE)
                outputs = model(input_ids=batch, labels=batch)
                loss = outputs.loss / accum_steps
                loss.backward()
                running_loss += outputs.loss.float().item()

                if step % S2_GRAD_ACCUM == 0 or step == n_chunks:
                    torch.nn.utils.clip_grad_norm_(block.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

            avg_loss = running_loss / n_chunks
            print(
                f"Epoch {epoch:02d}/{S2_EPOCHS} | "
                f"Train LM Loss: {avg_loss:.4f} | "
                f"Train PPL: {math.exp(min(avg_loss, 100.0)):.2f}"
            )
    finally:
        model.gradient_checkpointing_disable()
        model.config.use_cache = prev_cache
        model.eval()


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark Hybrid QNN vs Classical MLP pada Qwen3-0.6B")
    parser.add_argument(
        "--reuse-qnn",
        action="store_true",
        help="Gunakan checkpoint qnn_layer12_stage1.pt & qnn_layer12_stage2.pt jika sudah ada tanpa melatih ulang QNN.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if DEVICE == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA tidak terdeteksi! Pastikan menjalankan skrip ini di environment Python yang memiliki PyTorch CUDA."
        )

    set_seed(SEED)

    print(f"Memuat {MODEL_ID} (4-bit NF4) ke {DEVICE}...", flush=True)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOKEN)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map=DEVICE,
        token=HF_TOKEN,
    )
    print("Model berhasil dimuat ke GPU!", flush=True)

    for param in model.parameters():
        param.requires_grad = False

    print(f"Menyiapkan dataset WikiText-2 (seq_len={SEQ_LEN})...")
    train_chunks = load_wikitext_chunks(tokenizer, "train", SEQ_LEN, MAX_TRAIN_CHUNKS)
    val_chunks = load_wikitext_chunks(tokenizer, "validation", SEQ_LEN, MAX_VAL_CHUNKS)
    print(
        f"  Train: {len(train_chunks)} chunks ({train_chunks.numel():,} tokens) | "
        f"Val: {len(val_chunks)} chunks ({val_chunks.numel():,} tokens)"
    )

    # 1. Baseline PPL (Model asli utuh)
    baseline_ppl = evaluate_ppl(model, val_chunks)
    print(f"[1/6] Baseline Qwen3-0.6B PPL           : {baseline_ppl:.2f}")

    # 2. Rekam aktivasi Layer target sebelum diganti
    print(f"Merekam aktivasi asli Layer {TARGET_LAYER} ({len(train_chunks)} chunks)...")
    x_cpu, y_cpu = record_layer_activations(model, TARGET_LAYER, train_chunks)

    # 3. Identity-Skip Baseline PPL (Layer target di-bypass) dan langsung bebaskan VRAM layer asli
    orig_attn_type = getattr(model.model.layers[TARGET_LAYER], "attention_type", "full_attention")
    model.model.layers[TARGET_LAYER] = IdentityBlock(attention_type=orig_attn_type)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    identity_ppl = evaluate_ppl(model, val_chunks)
    print(f"[2/6] Identity-Skip (No L{TARGET_LAYER}) PPL        : {identity_ppl:.2f}")

    # Hitung target parameter QNN sebagai acuan Classical Matched-Parameter Baseline
    qnn_ref = MultiHeadQNNBlock(hidden_dim=model.config.hidden_size, attention_type=orig_attn_type)
    qnn_param_count = sum(p.numel() for p in qnn_ref.parameters() if p.requires_grad)
    del qnn_ref

    # =========================================================================
    # 4. Classical Matched-Parameter MLP Baseline (Stage 1 & Stage 2)
    # =========================================================================
    set_seed(SEED)
    mlp_block = ClassicalMLPBlock(
        hidden_dim=model.config.hidden_size,
        target_params=qnn_param_count,
        attention_type=orig_attn_type,
    ).to(DEVICE)
    mlp_params = sum(p.numel() for p in mlp_block.parameters() if p.requires_grad)
    print(
        f"\nParameter trainable ClassicalMLPBlock   : {mlp_params:,} "
        f"(bottleneck r={mlp_block.bottleneck_dim}, target QNN={qnn_param_count:,})"
    )

    train_stage1(mlp_block, x_cpu, y_cpu, label="Classical MLP")

    model.model.layers[TARGET_LAYER] = mlp_block
    mlp_s1_ckpt = f"mlp_layer{TARGET_LAYER}_stage1.pt"
    torch.save(mlp_block.state_dict(), mlp_s1_ckpt)

    mlp_stage1_ppl = evaluate_ppl(model, val_chunks)
    print(f"[3/6] Classical MLP Stage 1 (Local) PPL : {mlp_stage1_ppl:.2f}")

    train_stage2(model, mlp_block, train_chunks, label="Classical MLP")
    mlp_stage2_ppl = evaluate_ppl(model, val_chunks)
    print(f"[4/6] Classical MLP Stage 2 (E2E) PPL   : {mlp_stage2_ppl:.2f}")

    mlp_s2_ckpt = f"mlp_layer{TARGET_LAYER}_stage2.pt"
    torch.save(mlp_block.state_dict(), mlp_s2_ckpt)

    # Lepas ClassicalMLPBlock dari GPU sebelum menjalankan QNN
    model.model.layers[TARGET_LAYER] = IdentityBlock(attention_type=orig_attn_type)
    del mlp_block
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # =========================================================================
    # 5. Multi-head QNN Block (Stage 1 & Stage 2, atau muat checkpoint)
    # =========================================================================
    set_seed(SEED)
    qnn_block = MultiHeadQNNBlock(
        hidden_dim=model.config.hidden_size,
        attention_type=orig_attn_type,
    ).to(DEVICE)
    qnn_params = sum(p.numel() for p in qnn_block.parameters() if p.requires_grad)
    print(f"\nParameter trainable MultiHeadQNNBlock   : {qnn_params:,}")

    qnn_s1_ckpt = f"qnn_layer{TARGET_LAYER}_stage1.pt"
    qnn_s2_ckpt = f"qnn_layer{TARGET_LAYER}_stage2.pt"

    if args.reuse_qnn and os.path.exists(qnn_s1_ckpt) and os.path.exists(qnn_s2_ckpt):
        print(f"--reuse-qnn aktif: Memuat checkpoint {qnn_s1_ckpt} & {qnn_s2_ckpt}...")
        del x_cpu, y_cpu

        qnn_block.load_state_dict(torch.load(qnn_s1_ckpt, map_location=DEVICE, weights_only=True))
        model.model.layers[TARGET_LAYER] = qnn_block
        qnn_stage1_ppl = evaluate_ppl(model, val_chunks)
        print(f"[5/6] Multi-head QNN Stage 1 (Local) PPL: {qnn_stage1_ppl:.2f}")

        qnn_block.load_state_dict(torch.load(qnn_s2_ckpt, map_location=DEVICE, weights_only=True))
        qnn_stage2_ppl = evaluate_ppl(model, val_chunks)
        print(f"[6/6] Multi-head QNN Stage 2 (E2E) PPL  : {qnn_stage2_ppl:.2f}")
    else:
        train_stage1(qnn_block, x_cpu, y_cpu, label="Multi-head QNN")

        del x_cpu, y_cpu
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        model.model.layers[TARGET_LAYER] = qnn_block
        torch.save(qnn_block.state_dict(), qnn_s1_ckpt)

        qnn_stage1_ppl = evaluate_ppl(model, val_chunks)
        print(f"[5/6] Multi-head QNN Stage 1 (Local) PPL: {qnn_stage1_ppl:.2f}")

        train_stage2(model, qnn_block, train_chunks, label="Multi-head QNN")
        qnn_stage2_ppl = evaluate_ppl(model, val_chunks)
        print(f"[6/6] Multi-head QNN Stage 2 (E2E) PPL  : {qnn_stage2_ppl:.2f}")

        torch.save(qnn_block.state_dict(), qnn_s2_ckpt)

    print(
        f"\nSelesai! Checkpoint tersimpan:\n"
        f"  - Classical MLP : {mlp_s1_ckpt}, {mlp_s2_ckpt}\n"
        f"  - Multi-head QNN: {qnn_s1_ckpt}, {qnn_s2_ckpt}"
    )

    print(f"\n=== Ringkasan Validation Perplexity (WikiText-2, seq_len={SEQ_LEN}) ===")
    print(f"Baseline Qwen3-0.6B            : {baseline_ppl:.2f}")
    print(f"Identity-Skip (No L{TARGET_LAYER})         : {identity_ppl:.2f}")
    print(f"Classical MLP Stage 1 ({mlp_params:,}p) : {mlp_stage1_ppl:.2f}")
    print(f"Classical MLP Stage 2 ({mlp_params:,}p) : {mlp_stage2_ppl:.2f}")
    print(f"Multi-head QNN Stage 1 ({qnn_params:,}p): {qnn_stage1_ppl:.2f}")
    print(f"Multi-head QNN Stage 2 ({qnn_params:,}p): {qnn_stage2_ppl:.2f}")


if __name__ == "__main__":
    main()
