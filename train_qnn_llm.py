import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from datasets import load_dataset
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from multihead_qnn import MultiHeadQNNBlock

# Konfigurasi Eksperimen (RTX 4050 6GB)
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

MODEL_ID = "Qwen/Qwen3-0.6B"
TARGET_LAYER = 12  # Layer yang akan diganti dengan QNN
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

class IdentityBlock(nn.Module):
    """Pengganti sementara untuk mengukur Identity-Skip Baseline PPL."""
    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        return hidden_states

def load_wikitext_chunks(tokenizer, split: str, seq_len: int, max_chunks: int) -> torch.Tensor:
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n\n".join(t for t in dataset["text"] if t.strip())
    tokens = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    n_chunks = min(len(tokens) // seq_len, max_chunks)
    return tokens[: n_chunks * seq_len].view(n_chunks, seq_len)

@torch.no_grad()
def record_layer_activations(model, layer_idx: int, train_chunks: torch.Tensor):
    """Merekam pasangan (input, output) asli Layer 12 ke CPU (float16) agar hemat VRAM."""
    model.eval()
    inputs_list, outputs_list = [], []

    def hook_fn(module, inputs, output):
        x = inputs[0].detach().to("cpu", dtype=torch.float16)
        y = (output[0] if isinstance(output, tuple) else output).detach().to("cpu", dtype=torch.float16)
        inputs_list.append(x)
        outputs_list.append(y)

    handle = model.model.layers[layer_idx].register_forward_hook(hook_fn)
    for i in range(len(train_chunks)):
        batch = train_chunks[i : i + 1].to(DEVICE)
        model(input_ids=batch)
    handle.remove()

    return torch.cat(inputs_list, dim=0), torch.cat(outputs_list, dim=0)

def train_stage1(qnn_block: MultiHeadQNNBlock, x_cpu: torch.Tensor, y_cpu: torch.Tensor):
    """Stage 1: Melatih MultiHeadQNNBlock secara lokal meniru output asli Layer 12."""
    print(f"\n--- Stage 1: Local Activation Reconstruction ({S1_EPOCHS} epochs) ---")
    dataset = TensorDataset(x_cpu, y_cpu)
    loader = DataLoader(dataset, batch_size=S1_BATCH_SIZE, shuffle=True)

    optimizer = torch.optim.AdamW(qnn_block.parameters(), lr=S1_LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=S1_EPOCHS * len(loader))
    qnn_block.train()

    for epoch in range(1, S1_EPOCHS + 1):
        epoch_loss = 0.0
        for bx, by in loader:
            bx, by = bx.to(DEVICE, dtype=torch.float32), by.to(DEVICE, dtype=torch.float32)

            optimizer.zero_grad()
            pred = qnn_block(bx)

            mse = F.mse_loss(pred, by)
            cos = F.cosine_similarity(pred, by, dim=-1).mean()
            loss = mse - 0.1 * cos

            loss.backward()
            torch.nn.utils.clip_grad_norm_(qnn_block.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()

        if epoch == 1 or epoch % 5 == 0 or epoch == S1_EPOCHS:
            print(f"Epoch {epoch:02d}/{S1_EPOCHS} | Loss (MSE - 0.1*Cos): {epoch_loss / len(loader):.5f}")

def train_stage2(model, qnn_block: MultiHeadQNNBlock, train_chunks: torch.Tensor):
    """Stage 2: Fine-tuning end-to-end pada tugas Causal LM (hanya Layer 12 yang aktif)."""
    print(f"\n--- Stage 2: End-to-End Causal LM Fine-Tuning ({S2_EPOCHS} epochs) ---")
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    for param in model.parameters():
        param.requires_grad = False
    for param in qnn_block.parameters():
        param.requires_grad = True

    optimizer = torch.optim.AdamW(qnn_block.parameters(), lr=S2_LR)
    total_steps = math.ceil(len(train_chunks) / S2_GRAD_ACCUM) * S2_EPOCHS
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    model.train()
    for epoch in range(1, S2_EPOCHS + 1):
        perm = torch.randperm(len(train_chunks))
        optimizer.zero_grad()
        running_loss = 0.0

        for step, idx in enumerate(perm, start=1):
            batch = train_chunks[idx : idx + 1].to(DEVICE)
            outputs = model(input_ids=batch, labels=batch)
            loss = outputs.loss / S2_GRAD_ACCUM
            loss.backward()
            running_loss += outputs.loss.item()

            if step % S2_GRAD_ACCUM == 0 or step == len(train_chunks):
                torch.nn.utils.clip_grad_norm_(qnn_block.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        print(f"Epoch {epoch:02d}/{S2_EPOCHS} | Train LM Loss: {running_loss / len(train_chunks):.4f}")

    model.gradient_checkpointing_disable()

def main():
    print(f"Memuat {MODEL_ID} (4-bit NF4) ke {DEVICE}...")
    bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOKEN)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=bnb_config, device_map=DEVICE, token=HF_TOKEN
    )

    print("Menyiapkan dataset WikiText-2 (seq_len=256)...")
    train_chunks = load_wikitext_chunks(tokenizer, "train", SEQ_LEN, MAX_TRAIN_CHUNKS)
    val_chunks = load_wikitext_chunks(tokenizer, "validation", SEQ_LEN, MAX_VAL_CHUNKS)

    # 1. Baseline PPL (Model asli utuh)
    baseline_ppl = evaluate_ppl(model, val_chunks)
    print(f"[1/4] Baseline Qwen3-0.6B PPL      : {baseline_ppl:.2f}")

    # 2. Rekam aktivasi Layer 12 sebelum diganti
    print(f"Merekam aktivasi asli Layer {TARGET_LAYER} ({len(train_chunks)} chunks)...")
    x_cpu, y_cpu = record_layer_activations(model, TARGET_LAYER, train_chunks)

    # 3. Identity-Skip Baseline PPL (Layer 12 dihapus)
    orig_layer = model.model.layers[TARGET_LAYER]
    model.model.layers[TARGET_LAYER] = IdentityBlock()
    identity_ppl = evaluate_ppl(model, val_chunks)
    print(f"[2/4] Identity-Skip (No L12) PPL   : {identity_ppl:.2f}")