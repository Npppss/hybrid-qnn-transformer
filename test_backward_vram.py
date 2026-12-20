import os
import torch
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from multihead_qnn import MultiHeadQNNBlock


load_dotenv()
hf_token = os.getenv("HF_TOKEN")

model_id = "Qwen/Qwen3-0.6B"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="cuda",
)
model.config.use_cache = False # Wajib False saat training / backward pass

for param in model.parameters():
    param.requires_grad = False

qnn_block = MultiHeadQNNBlock(hidden_dim=model.config.hidden_size).to("cuda")
model.model.layers[12] = qnn_block

# Aktifkan gradient checkpointing untuk menghemat VRAM di Layer 13-27
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

optimizer = torch.optim.AdamW(qnn_block.parameters(), lr=1e-4)

def run_vram_test(seq_len: int):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # Dummy batch: [batch_size=1, seq_len]
    input_ids = torch.randint(0, model.config.vocab_size, (1, seq_len), device="cuda")

    optimizer.zero_grad()
    outputs = model(input_ids=input_ids, labels=input_ids)
    loss = outputs.loss
    loss.backward()

    # Cek validitas gradien (tidak None dan tidak NaN/Inf)
    grad_ok = True
    for name, p in qnn_block.named_parameters():
        if p.grad is None or torch.isnan(p.grad).any() or torch.isinf(p.grad).any():
            print(f"  [PERINGATAN] Gradien bermasalah di: {name}")
            grad_ok = False

    optimizer.step()

    peak_alloc = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_reserved = torch.cuda.max_memory_reserved() / (1024 ** 2)

    print(f"seq_len={seq_len:3d} | Loss: {loss.item():.4f} | Grad OK: {grad_ok} | "
          f"Peak Allocated: {peak_alloc:.1f} MB | Peak Reserved: {peak_reserved:.1f} MB")

if __name__ == "__main__":
    print("=== Uji Backward Pass & Puncak VRAM (RTX 4050 - 6141 MB) ===")
    for length in [64, 128, 256]:
        try:
            run_vram_test(length)
        except torch.cuda.OutOfMemoryError:
            print(f"seq_len={length:3d} | [OOM] Melebihi batas 6GB VRAM!")
            torch.cuda.empty_cache()
            break