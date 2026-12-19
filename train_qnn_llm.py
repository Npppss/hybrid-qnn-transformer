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